from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration, overridable via EMOTION_* environment variables or a .env file."""

    model_config = SettingsConfigDict(env_prefix="EMOTION_", env_file=".env", extra="ignore")

    # When unset, authentication is disabled (fine for a LAN demo).
    api_key: str | None = None

    max_image_bytes: int = 5 * 1024 * 1024

    # Fear and disgust are left out on purpose: public models are unreliable on them.
    commands: dict[str, str] = Field(
        default={
            "happy": "LED:GREEN",
            "sad": "LED:BLUE",
            "angry": "LED:RED",
            "neutral": "LED:WHITE",
            "surprise": "LED:YELLOW",
        }
    )

    # Minimum confidence (0-1) for a frame to count towards an emotion.
    min_confidence: float = 0.55
    # Smoothing: the emotion must win at least `min_votes` of the last `window` frames.
    window: int = 5
    min_votes: int = 3
    # Seconds before the same command can be sent again to the same device.
    cooldown_seconds: float = 3.0

    detector_backend: str = "opencv"

    # Known people: one sub-folder of photos per person, the folder name is the person.
    # Set to an empty value to disable face recognition.
    faces_dir: Path | None = Path("samples")
    faces_excluded: set[str] = {"emotions"}
    face_model: str = "Facenet"
    # Sent instead of the emotion command when a known person is recognised.
    person_command: str = "LED:{name}"
