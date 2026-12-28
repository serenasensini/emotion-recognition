import threading
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from .core.classifier import Classifier, DeepFaceClassifier, Prediction
from .core.smoothing import EmotionSmoother
from .schemas import AnalyzeResponse, CommandMap
from .settings import Settings

PERSON_PREFIX = "person:"


def create_app(settings: Settings | None = None, classifier: Classifier | None = None) -> FastAPI:
    """App factory. Tests inject a fake classifier so TensorFlow is never loaded."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.classifier = classifier or DeepFaceClassifier(
            settings.detector_backend,
            faces_dir=settings.faces_dir,
            faces_excluded=settings.faces_excluded,
            face_model=settings.face_model,
        )
        yield

    app = FastAPI(title="Emotion recognition", lifespan=lifespan)
    app.state.classifier = classifier
    smoothers: dict[str, EmotionSmoother] = {}
    # Shared with every smoother: grows with the labels of the people seen so far.
    enabled = set(settings.commands)
    lock = threading.Lock()

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key is not None and x_api_key != settings.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    def smoother_for(device_id: str) -> EmotionSmoother:
        if device_id not in smoothers:
            smoothers[device_id] = EmotionSmoother(
                enabled=enabled,
                min_confidence=settings.min_confidence,
                window=settings.window,
                min_votes=settings.min_votes,
                cooldown_seconds=settings.cooldown_seconds,
            )
        return smoothers[device_id]

    def command_for(label: str | None) -> str | None:
        if label is not None and label.startswith(PERSON_PREFIX):
            return settings.person_command.format(name=label.removeprefix(PERSON_PREFIX))
        return settings.commands.get(label)

    def analyze_frame(image: np.ndarray, device_id: str) -> AnalyzeResponse:
        prediction = app.state.classifier.classify(image)
        with lock:
            # A recognised person takes precedence over the emotion: it is smoothed as its own label.
            if prediction is not None and prediction.identity:
                label = PERSON_PREFIX + prediction.identity
                enabled.add(label)
                result = smoother_for(device_id).update(Prediction(label, 1.0))
            else:
                result = smoother_for(device_id).update(prediction)

        if prediction is None:
            return AnalyzeResponse(face=False)
        return AnalyzeResponse(
            face=True,
            emotion=prediction.emotion,
            confidence=round(prediction.confidence, 3),
            person=prediction.identity,
            command=command_for(result.emotion) if result.emit else None,
            stable=result.stable,
        )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/commands", response_model=CommandMap, dependencies=[Depends(require_api_key)])
    def commands() -> CommandMap:
        return CommandMap(commands=settings.commands)

    @app.post("/v1/analyze", response_model=AnalyzeResponse, dependencies=[Depends(require_api_key)])
    async def analyze(request: Request, x_device_id: str = Header(default="default")) -> AnalyzeResponse:
        body = await request.body()
        if len(body) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="Image too large")

        image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Body is not a valid image")

        # Inference is CPU-bound: keep it off the event loop.
        return await run_in_threadpool(analyze_frame, image, x_device_id)

    return app
