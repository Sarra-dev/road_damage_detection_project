import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import create_app
from detector import Detection
from feedback import FeedbackStore


class FakeDetector:
    def predict(self, image, conf=0.25):
        return [Detection(3, "pothole", 0.9, (0.0, 0.0, 10.0, 10.0)),
                Detection(0, "longitudinal_crack", 0.4, (5.0, 5.0, 20.0, 20.0))]


def png():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), "gray").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def client():
    with TestClient(create_app(lambda: (FakeDetector(), {"source": "test", "version": "2"}))) as c:
        yield c


def predict(client):
    return client.post("/predict", files={"file": ("road.png", png(), "image/png")}).json()["prediction_id"]


def test_store_computes_precision_and_per_class_counts(tmp_path):
    store = FeedbackStore(tmp_path / "f.db")
    store.add("p1", "correct", "pothole", 0.9, "2")
    store.add("p1", "correct", "pothole", 0.8, "2")
    store.add("p1", "wrong", "longitudinal_crack", 0.3, "2")
    store.add("p1", "missed", "transverse_crack", None, "2")
    s = store.summary()
    assert s["total"] == 4 and s["counts"] == {"correct": 2, "wrong": 1, "missed": 1}
    assert abs(s["precision"] - 2 / 3) < 1e-9
    assert s["per_class"]["transverse_crack"]["missed"] == 1


def test_store_rejects_an_unknown_verdict(tmp_path):
    with pytest.raises(ValueError):
        FeedbackStore(tmp_path / "f.db").add("p1", "maybe", "pothole", 0.9, "2")


def test_feedback_on_a_detection_and_on_a_missed_damage(client):
    pid = predict(client)
    assert client.post("/feedback", json={"prediction_id": pid, "verdict": "correct", "detection_index": 0}).status_code == 201
    assert client.post("/feedback", json={"prediction_id": pid, "verdict": "wrong", "detection_index": 1}).status_code == 201
    r = client.post("/feedback", json={"prediction_id": pid, "verdict": "missed", "class_name": "transverse_crack"})
    assert r.status_code == 201
    s = client.get("/feedback/summary").json()
    assert s["counts"] == {"correct": 1, "wrong": 1, "missed": 1} and s["precision"] == 0.5
    assert s["per_class"]["pothole"]["correct"] == 1 and s["per_class"]["longitudinal_crack"]["wrong"] == 1
    text = client.get("/metrics").text
    assert 'rdd_feedback_total{verdict="correct"} 1' in text and "rdd_feedback_precision 0.5000" in text


def test_feedback_is_validated(client):
    pid = predict(client)
    assert client.post("/feedback", json={"prediction_id": "nope", "verdict": "correct", "detection_index": 0}).status_code == 404
    assert client.post("/feedback", json={"prediction_id": pid, "verdict": "correct", "detection_index": 5}).status_code == 422
    assert client.post("/feedback", json={"prediction_id": pid, "verdict": "missed", "class_name": "car"}).status_code == 422
    assert client.post("/feedback", json={"prediction_id": pid, "verdict": "maybe", "detection_index": 0}).status_code == 422
