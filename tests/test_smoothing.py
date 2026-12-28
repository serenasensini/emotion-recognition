from emotion_recognition.core.classifier import Prediction
from emotion_recognition.core.smoothing import EmotionSmoother


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make_smoother(clock: FakeClock) -> EmotionSmoother:
    return EmotionSmoother(
        enabled={"happy", "sad", "angry", "neutral", "surprise"},
        min_confidence=0.5,
        window=5,
        min_votes=3,
        cooldown_seconds=3.0,
        clock=clock,
    )


def happy(confidence: float = 0.9) -> Prediction:
    return Prediction("happy", confidence)


def test_emits_only_after_enough_votes():
    smoother = make_smoother(FakeClock())
    assert not smoother.update(happy()).emit
    assert not smoother.update(happy()).emit
    result = smoother.update(happy())
    assert result.emit and result.stable and result.emotion == "happy"


def test_low_confidence_frames_do_not_count():
    smoother = make_smoother(FakeClock())
    for _ in range(5):
        result = smoother.update(happy(0.2))
    assert result.emotion is None and not result.emit


def test_disabled_emotions_never_emit():
    smoother = make_smoother(FakeClock())
    for _ in range(5):
        result = smoother.update(Prediction("fear", 0.99))
    assert not result.emit and result.emotion is None


def test_no_face_frames_break_a_streak():
    smoother = make_smoother(FakeClock())
    smoother.update(happy())
    smoother.update(None)
    smoother.update(None)
    smoother.update(None)
    assert not smoother.update(happy()).emit


def test_cooldown_blocks_repeats_then_allows_them():
    clock = FakeClock()
    smoother = make_smoother(clock)
    for _ in range(3):
        smoother.update(happy())

    clock.now = 1.0
    blocked = smoother.update(happy())
    assert blocked.stable and not blocked.emit

    clock.now = 3.5
    assert smoother.update(happy()).emit


def test_a_different_emotion_ignores_the_cooldown():
    clock = FakeClock()
    smoother = make_smoother(clock)
    for _ in range(3):
        smoother.update(happy())

    clock.now = 0.5
    for _ in range(2):
        smoother.update(Prediction("sad", 0.9))
    assert smoother.update(Prediction("sad", 0.9)).emit
