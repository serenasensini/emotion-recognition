import numpy as np

from emotion_recognition.core.faces import FaceGallery


def gallery() -> FaceGallery:
    return FaceGallery(
        {"Savino": [np.array([1.0, 0.0]), np.array([0.9, 0.1])], "Anna": [np.array([0.0, 1.0])]},
        threshold=0.4,
    )


def test_identifies_the_closest_person():
    match = gallery().identify(np.array([0.95, 0.05]))
    assert match is not None and match.name == "Savino"


def test_unknown_face_is_not_matched():
    assert gallery().identify(np.array([-1.0, -1.0])) is None


def test_names_are_sorted():
    assert gallery().names == ["Anna", "Savino"]
