import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Match:
    name: str
    distance: float  # cosine distance to the closest reference photo, lower is closer


class FaceGallery:
    """Reference embeddings of known people. One folder of photos per person, the folder name is the person."""

    def __init__(self, people: dict[str, list[np.ndarray]], threshold: float) -> None:
        self._people = {name: np.stack(embeddings) for name, embeddings in people.items() if embeddings}
        self._threshold = threshold

    @property
    def names(self) -> list[str]:
        return sorted(self._people)

    def identify(self, embedding: np.ndarray) -> Match | None:
        """Closest known person, or None when nobody is within the threshold."""
        best: Match | None = None
        for name, references in self._people.items():
            distance = float(np.min(_cosine_distance(references, embedding)))
            if best is None or distance < best.distance:
                best = Match(name=name, distance=distance)
        return best if best is not None and best.distance <= self._threshold else None


def _cosine_distance(references: np.ndarray, embedding: np.ndarray) -> np.ndarray:
    references = references / np.linalg.norm(references, axis=1, keepdims=True)
    embedding = embedding / np.linalg.norm(embedding)
    return 1.0 - references @ embedding


def display_name(folder: Path) -> str:
    return folder.name.replace("_", " ").replace("-", " ").title()


class FaceEmbedder:
    def __init__(self, model_name: str, detector_backend: str) -> None:
        # Imported lazily: TensorFlow is slow to load and unnecessary in tests.
        from deepface import DeepFace
        from deepface.modules import verification

        self._deepface = DeepFace
        self._model_name = model_name
        self._detector_backend = detector_backend
        self.threshold = verification.find_threshold(model_name, "cosine")
        DeepFace.build_model(model_name=model_name, task="facial_recognition")

    def embed(self, image: np.ndarray) -> np.ndarray | None:
        """Embedding of the largest face in a BGR image, or None if no face."""
        try:
            faces = self._deepface.represent(
                image,
                model_name=self._model_name,
                detector_backend=self._detector_backend,
                enforce_detection=True,
                align=True,
            )
        except ValueError:
            return None
        if not faces:
            return None
        face = max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
        return np.asarray(face["embedding"], dtype=np.float32)


def load_gallery(faces_dir: Path, excluded: set[str], embedder: FaceEmbedder) -> FaceGallery:
    import cv2

    people: dict[str, list[np.ndarray]] = {}
    for folder in sorted(p for p in faces_dir.iterdir() if p.is_dir() and p.name not in excluded):
        embeddings = []
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            image = cv2.imread(str(path))
            embedding = embedder.embed(image) if image is not None else None
            if embedding is None:
                logger.warning("No usable face in %s, skipped", path)
                continue
            embeddings.append(embedding)
        if embeddings:
            logger.info("Enrolled %s with %d photos", display_name(folder), len(embeddings))
            people[display_name(folder)] = embeddings
    return FaceGallery(people, threshold=embedder.threshold)
