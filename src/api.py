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
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from detector import load_detector
from drift import DriftMonitor, check_image, image_stats, load_reference
from feedback import FeedbackStore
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
    prediction_id: str = ""          # used to send feedback on this prediction


class FeedbackIn(BaseModel):
    prediction_id: str
    verdict: Literal["correct", "wrong", "missed"]
    detection_index: int | None = None  # for correct / wrong: which detection of the prediction
    class_name: str | None = None       # for missed: which class was not detected


CLASS_NAMES = ("longitudinal_crack", "transverse_crack", "alligator_crack", "pothole")
RECENT_PREDICTIONS = 500  # predictions kept in memory so that feedback can refer to them


def feedback_metrics(summary: dict) -> str:
    """User feedback in the Prometheus format (appended to /metrics)."""
    lines = ["# HELP rdd_feedback_total User feedback on the predictions, by verdict.",
             "# TYPE rdd_feedback_total counter"]
    lines += [f'rdd_feedback_total{{verdict="{v}"}} {n}' for v, n in summary["counts"].items()]
    if summary["precision"] is not None:
        lines += ["# HELP rdd_feedback_precision Share of judged detections that users marked as correct.",
                  "# TYPE rdd_feedback_precision gauge", f"rdd_feedback_precision {summary['precision']:.4f}"]
    return "\n".join(lines) + "\n"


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
        app.state.feedback = FeedbackStore()
        app.state.recent = OrderedDict()  # prediction_id -> detections (the last RECENT_PREDICTIONS)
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
        text = app.state.metrics.render(app.state.detector is not None, app.state.drift.summary())
        text += feedback_metrics(app.state.feedback.summary())
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4")

    @app.get("/drift")
    def drift():
        """Data drift (image statistics vs the training set) and prediction quality over the last images."""
        return app.state.drift.summary()

    @app.post("/feedback", status_code=201)
    def feedback(body: FeedbackIn):
        """The user confirms or rejects a detection, or reports a missed damage."""
        detections = app.state.recent.get(body.prediction_id)
        if detections is None:
            raise HTTPException(404, "Unknown or too old prediction_id.")
        if body.verdict == "missed":
            if body.class_name not in CLASS_NAMES:
                raise HTTPException(422, f"class_name must be one of {list(CLASS_NAMES)}")
            class_name, confidence = body.class_name, None
        else:
            if body.detection_index is None or not 0 <= body.detection_index < len(detections):
                raise HTTPException(422, "detection_index must point to a detection of this prediction.")
            d = detections[body.detection_index]
            class_name, confidence = d.class_name, d.confidence
        model = str(app.state.model_info.get("version") or app.state.model_info.get("path") or "")
        app.state.feedback.add(body.prediction_id, body.verdict, class_name, confidence, model)
        return {"status": "saved"}

    @app.get("/feedback/summary")
    def feedback_summary():
        """Counts per verdict, estimated precision (correct / (correct + wrong)) and per-class counts."""
        return app.state.feedback.summary()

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
        prediction_id = uuid.uuid4().hex
        app.state.recent[prediction_id] = detections
        while len(app.state.recent) > RECENT_PREDICTIONS:
            app.state.recent.popitem(last=False)
        return PredictResponse(
            prediction_id=prediction_id,
            image=ImageInfo(width=image.width, height=image.height),
            detections=[DetectionOut(class_id=d.class_id, class_name=d.class_name, confidence=round(d.confidence, 4),
                                     box=Box(x1=d.box[0], y1=d.box[1], x2=d.box[2], y2=d.box[3])) for d in detections],
            counts=counts, inference_ms=round(elapsed_ms, 1), model=app.state.model_info, image_check=image_check)

    return app


app = create_app()
