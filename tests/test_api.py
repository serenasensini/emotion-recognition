import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from emotion_recognition.app import create_app
from emotion_recognition.core.classifier import Prediction
from emotion_recognition.settings import Settings


class FakeClassifier:
    def __init__(self, prediction: Prediction | None) -> None:
        self.prediction = prediction

    def classify(self, image: np.ndarray) -> Prediction | None:
        return self.prediction


@pytest.fixture
def jpeg() -> bytes:
    ok, buffer = cv2.imencode(".jpg", np.zeros((48, 48, 3), dtype=np.uint8))
    assert ok
    return buffer.tobytes()


def make_client(prediction: Prediction | None, **overrides) -> TestClient:
    settings = Settings(window=3, min_votes=2, _env_file=None, **overrides)
    return TestClient(create_app(settings, FakeClassifier(prediction)))


def test_healthz():
    assert make_client(None).get("/healthz").json() == {"status": "ok"}


def test_no_face(jpeg):
    response = make_client(None).post("/v1/analyze", content=jpeg)
    assert response.status_code == 200
    assert response.json()["face"] is False
    assert response.json()["command"] is None


def test_command_is_returned_once_stable(jpeg):
    client = make_client(Prediction("happy", 0.95))
    first = client.post("/v1/analyze", content=jpeg).json()
    second = client.post("/v1/analyze", content=jpeg).json()

    assert first["command"] is None and not first["stable"]
    assert second["command"] == "LED:GREEN" and second["stable"]


def test_devices_are_independent(jpeg):
    client = make_client(Prediction("happy", 0.95))
    client.post("/v1/analyze", content=jpeg, headers={"X-Device-Id": "a"})
    other = client.post("/v1/analyze", content=jpeg, headers={"X-Device-Id": "b"}).json()
    assert other["command"] is None


def test_invalid_image_is_rejected():
    assert make_client(None).post("/v1/analyze", content=b"not an image").status_code == 400


def test_oversized_body_is_rejected(jpeg):
    client = make_client(None, max_image_bytes=10)
    assert client.post("/v1/analyze", content=jpeg).status_code == 413


def test_api_key_is_enforced(jpeg):
    client = make_client(None, api_key="secret")
    assert client.post("/v1/analyze", content=jpeg).status_code == 401
    assert client.post("/v1/analyze", content=jpeg, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/healthz").status_code == 200


@pytest.mark.parametrize(
    ("emotion", "command"),
    [
        ("happy", "LED:GREEN"),
        ("sad", "LED:BLUE"),
        ("angry", "LED:RED"),
        ("neutral", "LED:WHITE"),
        ("surprise", "LED:YELLOW"),
    ],
)
def test_every_enabled_emotion_maps_to_its_command(jpeg, emotion, command):
    client = make_client(Prediction(emotion, 0.9))
    client.post("/v1/analyze", content=jpeg)
    assert client.post("/v1/analyze", content=jpeg).json()["command"] == command


@pytest.mark.parametrize("emotion", ["fear", "disgust"])
def test_excluded_emotions_never_produce_a_command(jpeg, emotion):
    client = make_client(Prediction(emotion, 0.99))
    for _ in range(4):
        body = client.post("/v1/analyze", content=jpeg).json()
    assert body["command"] is None and not body["stable"]


def test_known_person_gets_their_own_command(jpeg):
    client = make_client(Prediction("happy", 0.95, identity="Savino"))
    client.post("/v1/analyze", content=jpeg)
    body = client.post("/v1/analyze", content=jpeg).json()

    assert body["person"] == "Savino"
    assert body["emotion"] == "happy"
    assert body["command"] == "LED:Savino"


def test_person_command_template_is_configurable(jpeg):
    client = make_client(Prediction("sad", 0.9, identity="Savino"), person_command="HELLO:{name}")
    client.post("/v1/analyze", content=jpeg)
    assert client.post("/v1/analyze", content=jpeg).json()["command"] == "HELLO:Savino"
