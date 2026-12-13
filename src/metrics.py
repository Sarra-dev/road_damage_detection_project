"""Tiny in-process metrics for the API, exposed in the Prometheus text format on /metrics.

No extra dependency: counters and one histogram are kept in memory (thread-safe).
They reset when the API restarts, which is what Prometheus expects from a counter.
"""
import threading
import time

try:  # system metrics (CPU, RAM); optional so that the metrics still work without psutil
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

# Upper bounds (seconds) of the inference-time histogram buckets
INFERENCE_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._requests: dict[str, int] = {}      # outcome -> number of /predict calls
        self._detections: dict[str, int] = {}    # class name -> number of detections
        self._bucket_counts = [0] * len(INFERENCE_BUCKETS)
        self._inference_sum = 0.0
        self._inference_count = 0
        self._start = time.time()
        self._process = psutil.Process() if psutil else None

    def record_request(self, outcome: str) -> None:
        """outcome: ok | invalid_image | too_large | model_unavailable."""
        with self._lock:
            self._requests[outcome] = self._requests.get(outcome, 0) + 1

    def record_inference(self, seconds: float, counts: dict[str, int]) -> None:
        with self._lock:
            self._inference_sum += seconds
            self._inference_count += 1
            for i, upper in enumerate(INFERENCE_BUCKETS):
                if seconds <= upper:
                    self._bucket_counts[i] += 1
            for name, n in counts.items():
                self._detections[name] = self._detections.get(name, 0) + n

    def _system_lines(self) -> list[str]:
        lines = [
            "# HELP rdd_uptime_seconds Seconds since the API started.",
            "# TYPE rdd_uptime_seconds gauge",
            f"rdd_uptime_seconds {time.time() - self._start:.1f}",
        ]
        if self._process is None:
            return lines
        mem = psutil.virtual_memory()
        values = [
            ("rdd_process_cpu_percent", "CPU used by the API process (percent of one core).",
             self._process.cpu_percent(interval=None)),
            ("rdd_process_memory_bytes", "Resident memory of the API process.", self._process.memory_info().rss),
            ("rdd_system_cpu_percent", "CPU used by the whole machine/container (percent).",
             psutil.cpu_percent(interval=None)),
            ("rdd_system_memory_percent", "RAM used by the whole machine/container (percent).", mem.percent),
        ]
        for name, help_text, value in values:
            lines += [f"# HELP {name} {help_text}", f"# TYPE {name} gauge", f"{name} {value}"]
        return lines

    @staticmethod
    def _drift_lines(drift: dict | None) -> list[str]:
        if drift is None:
            return []
        lines = [
            "# HELP rdd_drift_reference_loaded 1 if the training-set reference statistics are loaded.",
            "# TYPE rdd_drift_reference_loaded gauge",
            f"rdd_drift_reference_loaded {int(drift['reference_loaded'])}",
            "# HELP rdd_drift_images_in_window Images used for the drift statistics (sliding window).",
            "# TYPE rdd_drift_images_in_window gauge",
            f"rdd_drift_images_in_window {drift['images_in_window']}",
            "# HELP rdd_drift_detected 1 if at least one image feature drifts from the training set.",
            "# TYPE rdd_drift_detected gauge",
            f"rdd_drift_detected {int(drift['drift_detected'])}",
            "# HELP rdd_image_feature_window_mean Mean of an image feature over the window.",
            "# TYPE rdd_image_feature_window_mean gauge",
        ]
        for name, f in drift["features"].items():
            if f["window_mean"] is not None:
                lines.append(f'rdd_image_feature_window_mean{{feature="{name}"}} {f["window_mean"]:.4f}')
        lines += ["# HELP rdd_image_feature_reference_mean Mean of an image feature on the training set.",
                  "# TYPE rdd_image_feature_reference_mean gauge"]
        for name, f in drift["features"].items():
            if f["reference_mean"] is not None:
                lines.append(f'rdd_image_feature_reference_mean{{feature="{name}"}} {f["reference_mean"]}')
        lines += ["# HELP rdd_drift_share_outside Share of window images outside the training [p05, p95] "
                  "range (about 0.10 without drift).",
                  "# TYPE rdd_drift_share_outside gauge"]
        for name, f in drift["features"].items():
            if f["share_outside_reference"] is not None:
                lines.append(f'rdd_drift_share_outside{{feature="{name}"}} {f["share_outside_reference"]:.4f}')
        for key, metric, help_text in [
            ("mean_confidence", "rdd_prediction_mean_confidence",
             "Mean detection confidence over the window (images with detections)."),
            ("share_no_detection", "rdd_prediction_share_no_detection",
             "Share of window images with no detection."),
        ]:
            if drift[key] is not None:
                lines += [f"# HELP {metric} {help_text}", f"# TYPE {metric} gauge", f"{metric} {drift[key]:.4f}"]
        return lines

    def render(self, model_loaded: bool, drift: dict | None = None) -> str:
        with self._lock:
            lines = [
                "# HELP rdd_model_loaded 1 if the detection model is loaded, else 0.",
                "# TYPE rdd_model_loaded gauge",
                f"rdd_model_loaded {int(model_loaded)}",
                "# HELP rdd_predict_requests_total Calls to /predict, by outcome.",
                "# TYPE rdd_predict_requests_total counter",
            ]
            for outcome, n in sorted(self._requests.items()):
                lines.append(f'rdd_predict_requests_total{{outcome="{_escape(outcome)}"}} {n}')
            lines += [
                "# HELP rdd_detections_total Detected road damages, by class.",
                "# TYPE rdd_detections_total counter",
            ]
            for name, n in sorted(self._detections.items()):
                lines.append(f'rdd_detections_total{{class_name="{_escape(name)}"}} {n}')
            lines += [
                "# HELP rdd_inference_seconds Model inference time per image.",
                "# TYPE rdd_inference_seconds histogram",
            ]
            for upper, n in zip(INFERENCE_BUCKETS, self._bucket_counts):
                lines.append(f'rdd_inference_seconds_bucket{{le="{upper}"}} {n}')
            lines.append(f'rdd_inference_seconds_bucket{{le="+Inf"}} {self._inference_count}')
            lines.append(f"rdd_inference_seconds_sum {self._inference_sum:.6f}")
            lines.append(f"rdd_inference_seconds_count {self._inference_count}")
        lines += self._system_lines() + self._drift_lines(drift)
        return "\n".join(lines) + "\n"
