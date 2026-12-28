from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .faces import FaceEmbedder, FaceGallery, load_gallery


@dataclass(frozen=True)
class Prediction:
    emotion: str
    confidence: float  # 0-1, probability of `emotion` among all the model's classes
    identity: str | None = None  # known person in the frame, if recognised


class Classifier(Protocol):
    def classify(self, image: np.ndarray) -> Prediction | None:
        """Return the dominant emotion of the largest face in a BGR image, or None if no face."""
        ...


class DeepFaceClassifier:
    def __init__(
        self,
        detector_backend: str = "opencv",
        faces_dir: Path | None = None,
        faces_excluded: set[str] | None = None,
        face_model: str = "Facenet",
    ) -> None:
        # Imported lazily: TensorFlow is slow to load and unnecessary in tests.
        from deepface import DeepFace

        self._deepface = DeepFace
        self._detector_backend = detector_backend
        # Load the emotion model now so the first request isn't slow.
        DeepFace.build_model(model_name="Emotion", task="facial_attribute")

        self._embedder: FaceEmbedder | None = None
        self._gallery: FaceGallery | None = None
        if faces_dir is not None and faces_dir.is_dir():
            self._embedder = FaceEmbedder(face_model, detector_backend)
            self._gallery = load_gallery(faces_dir, faces_excluded or set(), self._embedder)

    @property
    def known_people(self) -> list[str]:
        return self._gallery.names if self._gallery else []

    def classify(self, image: np.ndarray) -> Prediction | None:
        try:
            faces = self._deepface.analyze(
                image,
                actions=["emotion"],
                detector_backend=self._detector_backend,
                enforce_detection=True,
                silent=True,
            )
        except ValueError:
            # DeepFace raises ValueError when no face is detected.
            return None

        if not faces:
            return None

        face = max(faces, key=lambda f: f["region"]["w"] * f["region"]["h"])
        emotion = face["dominant_emotion"]
        # DeepFace reports percentages.
        return Prediction(
            emotion=emotion,
            confidence=float(face["emotion"][emotion]) / 100,
            identity=self._identify(image),
        )

    def _identify(self, image: np.ndarray) -> str | None:
        if self._embedder is None or self._gallery is None:
            return None
        embedding = self._embedder.embed(image)
        match = self._gallery.identify(embedding) if embedding is not None else None
        return match.name if match else None
