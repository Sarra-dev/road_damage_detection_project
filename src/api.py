"""FastAPI backend: upload a road image, get the detected damages as JSON.

Run locally (from the project root):
  MODEL_PATH=kaggle_runs/exp6_yolo26s/best.pt PYTHONPATH=src uvicorn api:app --port 8000
  # or, with a model registered in MLflow (alias champion):  PYTHONPATH=src uvicorn api:app --port 8000
Then open http://localhost:8000/docs
"""
import io
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from detector import load_detector
from drift import DriftMonitor, check_image, image_stats, load_reference
from metrics import Metrics


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    box: Box


class ImageInfo(BaseModel):
    width: int
    height: int


class PredictResponse(BaseModel):
    image: ImageInfo
    detections: list[DetectionOut]
    counts: dict[str, int]
    inference_ms: float
    model: dict
    image_check: dict | None = None  # this image vs the training range (brightness, contrast, sharpness)


def max_upload_bytes() -> int:
    return int(float(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024)


def create_app(loader=None) -> FastAPI:
    """loader() -> (detector, model_info). Injectable so the API can be tested without a real model."""
    loader = loader or load_detector

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.detector, app.state.model_info, app.state.error = None, {}, None
        app.state.lock = threading.Lock()  # one prediction at a time (the model is not thread-safe)
        app.state.metrics = Metrics()
        app.state.drift = DriftMonitor(load_reference(), window=int(os.environ.get("DRIFT_WINDOW", "100")),
                                       threshold=float(os.environ.get("DRIFT_THRESHOLD", "0.30")))
        try:
            app.state.detector, app.state.model_info = loader()
        except Exception as exc:  # the API stays up and reports the problem on /health
            app.state.error = f"{type(exc).__name__}: {exc}"
        yield

    app = FastAPI(title="Road Damage Detection API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        loaded = app.state.detector is not None
        return {"status": "ok" if loaded else "degraded", "model_loaded": loaded,
                "error": app.state.error, "model": app.state.model_info}

    @app.get("/ready")
    def ready():
        if app.state.detector is None:
            raise HTTPException(503, f"Model not loaded: {app.state.error}")
        return {"status": "ready"}

    @app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
    def metrics():
        """Prometheus text format: request outcomes, detections per class, inference time."""
        return PlainTextResponse(app.state.metrics.render(app.state.detector is not None,
                                                          app.state.drift.summary()),
                                 media_type="text/plain; version=0.0.4")

    @app.get("/drift")
    def drift():
        """Data drift (image statistics vs the training set) and prediction quality over the last images."""
        return app.state.drift.summary()

    @app.post("/predict", response_model=PredictResponse)
    def predict(file: UploadFile = File(..., description="A road image (JPEG, PNG or WebP)"),
                conf: float = Query(0.25, ge=0.0, le=1.0, description="Minimum confidence of a detection")):
        if app.state.detector is None:
            app.state.metrics.record_request("model_unavailable")
            raise HTTPException(503, f"Model not loaded: {app.state.error}")
        limit = max_upload_bytes()
        data = file.file.read(limit + 1)
        if len(data) > limit:
            app.state.metrics.record_request("too_large")
            raise HTTPException(413, f"Image larger than {limit // (1024 * 1024)} MB.")
        if not data:
            app.state.metrics.record_request("invalid_image")
            raise HTTPException(400, "Empty file.")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
            image = ImageOps.exif_transpose(image).convert("RGB")  # phone photos: apply the rotation flag, like browsers do
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            app.state.metrics.record_request("invalid_image")
            raise HTTPException(400, "The file is not a valid image (JPEG, PNG or WebP).") from None

        start = time.perf_counter()
        with app.state.lock:
            detections = app.state.detector.predict(image, conf=conf)
        elapsed_ms = (time.perf_counter() - start) * 1000

        counts: dict[str, int] = {}
        for d in detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        app.state.metrics.record_request("ok")
        app.state.metrics.record_inference(elapsed_ms / 1000, counts)
        image_check = None
        try:  # monitoring must never break a prediction
            stats = image_stats(image)
            image_check = check_image(stats, app.state.drift.reference)
            app.state.drift.update(stats, [d.confidence for d in detections])
        except Exception:  # noqa: BLE001
            pass
        return PredictResponse(
            image=ImageInfo(width=image.width, height=image.height),
            detections=[DetectionOut(class_id=d.class_id, class_name=d.class_name, confidence=round(d.confidence, 4),
                                     box=Box(x1=d.box[0], y1=d.box[1], x2=d.box[2], y2=d.box[3])) for d in detections],
            counts=counts, inference_ms=round(elapsed_ms, 1), model=app.state.model_info, image_check=image_check)

    return app


app = create_app()
