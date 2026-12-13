import io

from fastapi.testclient import TestClient
from PIL import Image

import drift as drift_module
from api import create_app
from detector import Detection
from drift import DriftMonitor, check_image, image_stats

REFERENCE = {"features": {
    "brightness": {"mean": 120.0, "std": 20.0, "p05": 90.0, "p95": 150.0},
    "contrast": {"mean": 50.0, "std": 10.0, "p05": 0.0, "p95": 100.0},
    "sharpness": {"mean": 20.0, "std": 5.0, "p05": 0.0, "p95": 100.0},
}}


def stats(brightness):
    return {"brightness": brightness, "contrast": 50.0, "sharpness": 20.0}


def test_image_stats_of_a_plain_grey_image():
    s = image_stats(Image.new("RGB", (64, 48), (128, 128, 128)))
    assert abs(s["brightness"] - 128) < 1 and s["contrast"] < 1 and s["sharpness"] < 1


def test_no_drift_when_images_look_like_the_training_set():
    m = DriftMonitor(REFERENCE, window=50)
    for _ in range(50):
        m.update(stats(120.0), [0.8])
    s = m.summary()
    assert not s["drift_detected"] and s["features"]["brightness"]["share_outside_reference"] == 0
    assert abs(s["mean_confidence"] - 0.8) < 1e-9 and s["share_no_detection"] == 0


def test_drift_when_images_are_much_darker():
    m = DriftMonitor(REFERENCE, window=50)
    for _ in range(50):
        m.update(stats(30.0), [])  # night images, nothing detected
    s = m.summary()
    assert s["drift_detected"] and s["features"]["brightness"]["drift"]
    assert not s["features"]["contrast"]["drift"]
    assert s["share_no_detection"] == 1 and s["mean_confidence"] is None


def test_no_verdict_before_20_images():
    m = DriftMonitor(REFERENCE, window=50)
    for _ in range(5):
        m.update(stats(30.0), [])
    assert not m.summary()["drift_detected"]


def test_works_without_reference():
    m = DriftMonitor(None)
    m.update(stats(30.0), [0.5])
    s = m.summary()
    assert not s["reference_loaded"] and not s["drift_detected"]


class FakeDetector:
    def predict(self, image, conf=0.25):
        return [Detection(3, "pothole", 0.9, (0.0, 0.0, 10.0, 10.0))]


def test_api_exposes_drift_and_system_metrics(monkeypatch):
    monkeypatch.setattr(drift_module, "load_reference", lambda path=None: REFERENCE)
    monkeypatch.setattr("api.load_reference", lambda path=None: REFERENCE)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (10, 10, 10)).save(buffer, format="PNG")  # very dark image
    with TestClient(create_app(lambda: (FakeDetector(), {"source": "test"}))) as c:
        for _ in range(25):
            assert c.post("/predict", files={"file": ("a.png", buffer.getvalue(), "image/png")}).status_code == 200
        body = c.get("/drift").json()
        assert body["images_in_window"] == 25 and body["drift_detected"]
        assert abs(body["mean_confidence"] - 0.9) < 1e-9
        text = c.get("/metrics").text
        assert "rdd_drift_detected 1" in text
        assert 'rdd_drift_share_outside{feature="brightness"} 1.0000' in text
        assert "rdd_prediction_mean_confidence 0.9000" in text
        assert "rdd_process_memory_bytes" in text and "rdd_uptime_seconds" in text


def test_check_image_flags_each_feature():
    check = check_image({"brightness": 30.0, "contrast": 50.0, "sharpness": 150.0}, REFERENCE)
    assert check["features"]["brightness"]["status"] == "low"
    assert check["features"]["contrast"]["status"] == "ok"
    assert check["features"]["sharpness"]["status"] == "high"
    assert check["out_of_range"] == 2 and check["unusual"]


def test_check_image_one_feature_out_is_not_unusual():
    check = check_image(stats(30.0), REFERENCE)
    assert check["out_of_range"] == 1 and not check["unusual"]


def test_check_image_without_reference():
    assert check_image(stats(120.0), None) == {"reference_loaded": False, "out_of_range": 0, "unusual": False,
                                                "features": {}}


def test_predict_returns_the_image_check(monkeypatch):
    monkeypatch.setattr("api.load_reference", lambda path=None: REFERENCE)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (10, 10, 10)).save(buffer, format="PNG")
    with TestClient(create_app(lambda: (FakeDetector(), {"source": "test"}))) as c:
        body = c.post("/predict", files={"file": ("a.png", buffer.getvalue(), "image/png")}).json()
        check = body["image_check"]
        assert check["reference_loaded"] and check["features"]["brightness"]["status"] == "low"
