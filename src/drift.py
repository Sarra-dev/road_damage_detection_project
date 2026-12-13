"""Data-drift and prediction monitoring for the API (no extra dependency: Pillow only).

For each image sent to /predict we compute simple statistics (brightness, contrast, sharpness) and compare
them with the training set (configs/drift_reference.json, made by src/drift_reference.py).

Rule (easy to explain and to check):
  - the reference gives the 5th and 95th percentile of each statistic on the training images,
    so about 10% of normal images fall outside [p05, p95];
  - over the last WINDOW images, we measure the share of images outside that range;
  - if that share is above DRIFT_THRESHOLD (default 0.30, i.e. 3x the expected 10%), the feature is drifting.
We also follow the model's output (mean confidence, share of images with no detection): a drop is a sign
of concept drift / a weaker model, even when no label is available in production.
"""
import json
import os
import threading
from collections import deque
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

FEATURES = ("brightness", "contrast", "sharpness")
REFERENCE_FILE = Path(__file__).resolve().parents[1] / "configs" / "drift_reference.json"


def image_stats(image: Image.Image) -> dict[str, float]:
    """Brightness = mean grey level, contrast = std of grey levels, sharpness = mean edge strength (0-255)."""
    gray = image.convert("L")
    gray.thumbnail((320, 320))  # fast and independent of the upload size
    stat = ImageStat.Stat(gray)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges = ImageStat.Stat(edges.crop((1, 1, edges.width - 1, edges.height - 1)))  # the filter marks the border
    return {"brightness": stat.mean[0], "contrast": stat.stddev[0], "sharpness": edges.mean[0]}


def load_reference(path: str | Path | None = None) -> dict | None:
    path = Path(path or os.environ.get("DRIFT_REFERENCE", REFERENCE_FILE))
    if not path.exists():
        return None
    return json.loads(path.read_text())


def check_image(stats: dict[str, float], reference: dict | None) -> dict:
    """Compare ONE image with the training range [p05, p95] of each feature (shown to the user next to the result).

    About 10% of normal images are outside the range of a given feature, so one feature out of range is common;
    two or more is a real sign that the image does not look like the training data.
    """
    if not reference:
        return {"reference_loaded": False, "out_of_range": 0, "unusual": False, "features": {}}
    features = {}
    for f in FEATURES:
        ref = reference["features"].get(f)
        if ref is None:
            continue
        value = stats[f]
        status = "low" if value < ref["p05"] else "high" if value > ref["p95"] else "ok"
        features[f] = {"value": round(value, 2), "p05": ref["p05"], "p95": ref["p95"], "status": status}
    out = sum(v["status"] != "ok" for v in features.values())
    return {"reference_loaded": True, "out_of_range": out, "unusual": out >= 2, "features": features}


class DriftMonitor:
    def __init__(self, reference: dict | None, window: int = 100, threshold: float = 0.30):
        self.reference = reference
        self.window = window
        self.threshold = threshold
        self._lock = threading.Lock()
        self._outside = {f: deque(maxlen=window) for f in FEATURES}  # 1 if the image is outside [p05, p95]
        self._values = {f: deque(maxlen=window) for f in FEATURES}
        self._confidence = deque(maxlen=window)   # mean confidence per image (images with detections)
        self._empty = deque(maxlen=window)        # 1 if the image has no detection

    def update(self, stats: dict[str, float], confidences: list[float]) -> None:
        with self._lock:
            for f in FEATURES:
                self._values[f].append(stats[f])
                if self.reference and f in self.reference["features"]:
                    ref = self.reference["features"][f]
                    self._outside[f].append(int(not ref["p05"] <= stats[f] <= ref["p95"]))
            self._empty.append(int(not confidences))
            if confidences:
                self._confidence.append(sum(confidences) / len(confidences))

    def summary(self) -> dict:
        """Current state, used by /drift and /metrics."""
        with self._lock:
            features = {}
            for f in FEATURES:
                n = len(self._values[f])
                share = sum(self._outside[f]) / len(self._outside[f]) if self._outside[f] else None
                features[f] = {
                    "window_mean": sum(self._values[f]) / n if n else None,
                    "reference_mean": self.reference["features"][f]["mean"] if self.reference else None,
                    "share_outside_reference": share,
                    "drift": bool(share is not None and n >= 20 and share > self.threshold),
                }
            return {
                "reference_loaded": self.reference is not None,
                "images_in_window": len(self._empty),
                "window": self.window,
                "threshold": self.threshold,
                "features": features,
                "drift_detected": any(v["drift"] for v in features.values()),
                "mean_confidence": sum(self._confidence) / len(self._confidence) if self._confidence else None,
                "share_no_detection": sum(self._empty) / len(self._empty) if self._empty else None,
            }
