import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass

from .classifier import Prediction


@dataclass(frozen=True)
class SmoothedResult:
    emotion: str | None  # winning emotion in the window, if any
    stable: bool
    emit: bool  # True when a command should be sent now


class EmotionSmoother:
    """Per-device filter: an emotion must win enough recent frames, and repeats respect a cooldown."""

    def __init__(
        self,
        enabled: set[str],
        min_confidence: float,
        window: int,
        min_votes: int,
        cooldown_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._enabled = enabled
        self._min_confidence = min_confidence
        self._min_votes = min_votes
        self._cooldown = cooldown_seconds
        self._clock = clock
        self._frames: deque[str | None] = deque(maxlen=window)
        self._last_emitted: tuple[str, float] | None = None

    def update(self, prediction: Prediction | None) -> SmoothedResult:
        # Frames with no face, a low confidence or an emotion we don't act on count as "nothing".
        usable = (
            prediction is not None
            and prediction.emotion in self._enabled
            and prediction.confidence >= self._min_confidence
        )
        self._frames.append(prediction.emotion if usable else None)

        votes = Counter(e for e in self._frames if e is not None)
        if not votes:
            return SmoothedResult(emotion=None, stable=False, emit=False)

        emotion, count = votes.most_common(1)[0]
        if count < self._min_votes:
            return SmoothedResult(emotion=emotion, stable=False, emit=False)

        now = self._clock()
        if self._last_emitted is not None:
            last_emotion, last_time = self._last_emitted
            if last_emotion == emotion and now - last_time < self._cooldown:
                return SmoothedResult(emotion=emotion, stable=True, emit=False)

        self._last_emitted = (emotion, now)
        return SmoothedResult(emotion=emotion, stable=True, emit=True)
