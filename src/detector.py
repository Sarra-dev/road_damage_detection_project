"""Object detector used by the API: a thin wrapper around an Ultralytics YOLO model.

The weights come from MODEL_PATH (a local best.pt) or, if it is not set, from the MLflow Model Registry
(alias `champion`, see model_registry.py). Ultralytics is imported lazily so that the API code and its
tests do not need PyTorch.
"""
import os
from dataclasses import dataclass


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 in pixels of the original image


class YoloDetector:
    def __init__(self, weights: str, imgsz: int = 640):
        from ultralytics import YOLO  # lazy: heavy import

        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.names = dict(self.model.names)

    def predict(self, image, conf: float = 0.25) -> list:
        """image: a PIL RGB image. Returns the detections sorted by confidence (highest first)."""
        result = self.model.predict(image, conf=conf, imgsz=self.imgsz, device="cpu", verbose=False)[0]
        boxes = result.boxes
        detections = [
            Detection(int(c), self.names[int(c)], float(p), tuple(float(v) for v in xyxy))
            for xyxy, p, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        ]
        return sorted(detections, key=lambda d: d.confidence, reverse=True)


def load_detector():
    """Returns (detector, model_info). MODEL_PATH wins; otherwise the registry's champion is used."""
    path = os.environ.get("MODEL_PATH")
    if path:
        info = {"source": "file", "path": path}
    else:
        from model_registry import champion_info, fetch_champion

        path = fetch_champion(out=os.environ.get("MODEL_CACHE", ".model_cache"))
        info = {"source": "registry", **champion_info()}
    return YoloDetector(path), info
