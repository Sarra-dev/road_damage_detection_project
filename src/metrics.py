"""Tiny in-process metrics for the API, exposed in the Prometheus text format on /metrics.

No extra dependency: counters and one histogram are kept in memory (thread-safe).
They reset when the API restarts, which is what Prometheus expects from a counter.
"""
import threading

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

    def render(self, model_loaded: bool) -> str:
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
        return "\n".join(lines) + "\n"
