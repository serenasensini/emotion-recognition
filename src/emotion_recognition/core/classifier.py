from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Prediction:
    emotion: str
    confidence: float  # 0-1, probability of `emotion` among all the model's classes


class Classifier(Protocol):
    def classify(self, image: np.ndarray) -> Prediction | None:
        """Return the dominant emotion of the largest face in a BGR image, or None if no face."""
        ...


class DeepFaceClassifier:
    def __init__(self, detector_backend: str = "opencv") -> None:
        # Imported lazily: TensorFlow is slow to load and unnecessary in tests.
        from deepface import DeepFace

        self._deepface = DeepFace
        self._detector_backend = detector_backend
        # Load the emotion model now so the first request isn't slow.
        DeepFace.build_model(model_name="Emotion", task="facial_attribute")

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
        return Prediction(emotion=emotion, confidence=float(face["emotion"][emotion]) / 100)
