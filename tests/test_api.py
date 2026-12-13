import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import create_app
from detector import Detection


class FakeDetector:
    def __init__(self):
        self.last_conf = None

    def predict(self, image, conf=0.25):
        self.last_conf = conf
        return [Detection(3, "pothole", 0.91, (10.0, 20.0, 110.0, 120.0)),
                Detection(0, "longitudinal_crack", 0.55, (5.0, 5.0, 50.0, 60.0)),
                Detection(3, "pothole", 0.40, (200.0, 200.0, 260.0, 250.0))]


def png_bytes(width=64, height=48):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "gray").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def client(detector):
    app = create_app(lambda: (detector, {"source": "test", "version": "1"}))
    with TestClient(app) as c:  # the context manager runs the start-up (model loading)
        yield c


def test_health_when_model_is_loaded(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] and body["model"]["version"] == "1"
    assert client.get("/ready").status_code == 200


def test_api_stays_up_when_the_model_cannot_be_loaded():
    def broken():
        raise FileNotFoundError("best.pt not found")

    with TestClient(create_app(broken)) as c:
        body = c.get("/health").json()
        assert body["status"] == "degraded" and not body["model_loaded"] and "best.pt" in body["error"]
        assert c.get("/ready").status_code == 503
        assert c.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 503


def test_predict_returns_detections_counts_and_image_size(client):
    r = client.post("/predict", files={"file": ("road.png", png_bytes(64, 48), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["image"] == {"width": 64, "height": 48}
    assert [d["class_name"] for d in body["detections"]] == ["pothole", "longitudinal_crack", "pothole"]
    assert body["detections"][0]["box"] == {"x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 120.0}
    assert body["counts"] == {"pothole": 2, "longitudinal_crack": 1}
    assert body["model"]["source"] == "test"


def test_conf_parameter_reaches_the_detector(client, detector):
    client.post("/predict?conf=0.6", files={"file": ("road.png", png_bytes(), "image/png")})
    assert detector.last_conf == 0.6


def test_conf_out_of_range_is_rejected(client):
    r = client.post("/predict?conf=1.5", files={"file": ("road.png", png_bytes(), "image/png")})
    assert r.status_code == 422


def test_non_image_is_rejected(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"this is not an image", "text/plain")})
    assert r.status_code == 400


def test_empty_file_is_rejected(client):
    assert client.post("/predict", files={"file": ("empty.png", b"", "image/png")}).status_code == 400


def test_too_large_upload_is_rejected(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.0001")  # about 100 bytes
    r = client.post("/predict", files={"file": ("road.png", png_bytes(200, 200), "image/png")})
    assert r.status_code == 413


def test_exif_rotation_is_applied(client):
    # a landscape 64x48 JPEG with the EXIF flag "rotate 90 degrees" is displayed as 48x64 by browsers
    image = Image.new("RGB", (64, 48), "gray")
    exif = image.getexif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    r = client.post("/predict", files={"file": ("phone.jpg", buffer.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["image"] == {"width": 48, "height": 64}


def test_metrics_endpoint_counts_requests_detections_and_inference_time(client):
    client.post("/predict", files={"file": ("road.png", png_bytes(), "image/png")})
    client.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert "rdd_model_loaded 1" in text
    assert 'rdd_predict_requests_total{outcome="ok"} 1' in text
    assert 'rdd_predict_requests_total{outcome="invalid_image"} 1' in text
    assert 'rdd_detections_total{class_name="pothole"} 2' in text
    assert 'rdd_detections_total{class_name="longitudinal_crack"} 1' in text
    assert 'rdd_inference_seconds_bucket{le="+Inf"} 1' in text
    assert "rdd_inference_seconds_count 1" in text


def test_metrics_when_the_model_cannot_be_loaded():
    def broken():
        raise FileNotFoundError("best.pt not found")

    with TestClient(create_app(broken)) as c:
        c.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
        text = c.get("/metrics").text
        assert "rdd_model_loaded 0" in text
        assert 'rdd_predict_requests_total{outcome="model_unavailable"} 1' in text
