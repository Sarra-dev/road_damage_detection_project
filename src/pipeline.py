"""Orchestration of the MLOps workflow with Prefect (UI: http://127.0.0.1:4200).

Two flows:
  - road-damage-pipeline: data checks -> validation -> drift reference -> unit tests (quality gate)
                          -> API health check -> optional training on a GPU machine
  - monitoring-check:     reads the API's /drift; if the data drifts, it starts the retraining
                          (Continuous Training trigger) or reports that a retraining is needed

  prefect server start                                   # terminal 1: Prefect UI
  python src/pipeline.py                                 # terminal 2: one run of the pipeline
  python src/pipeline.py --simulate-failure              # same, with a task that fails twice then succeeds
  python src/pipeline.py monitor                         # one run of the monitoring check
  python src/pipeline.py serve                           # monitoring check every 10 minutes (schedule in the UI)

Error handling:
  - retries + retry_delay_seconds on the tasks that can fail for temporary reasons (network, API start-up)
  - critical tasks (data, validation, tests) stop the flow when they fail: nothing is trained on bad data
  - non-critical tasks (API health, drift reference) run with return_state=True: their failure is logged
    and the flow goes on
  - on_failure hook: every failed task writes a clear message in the logs
  - timeout_seconds on the long tasks so that a blocked task does not block the whole pipeline
"""
import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "raw" / "rdd2022" / "data" / "images"
API_URL = "http://localhost:8001"


def report_failure(tsk, task_run, state):
    print(f"[on_failure] task '{task_run.name}' failed: {state.message}")


def run(cmd: list[str], timeout: int = 3600) -> str:
    """Run a project script; raise (so that Prefect can retry) if it fails."""
    logger = get_run_logger()
    logger.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
    logger.info(tail)
    if result.returncode != 0:
        raise RuntimeError(f"{cmd[1]} exited with code {result.returncode}")
    return tail


@task(name="check-data", on_failure=[report_failure])
def check_data() -> dict:
    logger = get_run_logger()
    counts = {s: len(list((IMAGES / s).rglob("*.jpg"))) if (IMAGES / s).exists() else 0
              for s in ("train", "valid", "test")}
    logger.info("Images per split: %s", counts)
    if counts["train"] == 0:
        raise FileNotFoundError("No training images: run `dvc pull data/raw/rdd2022.dvc`")
    if counts["valid"] == 0:
        logger.warning("No validation images: the dataset is incomplete (training is not possible)")
    return counts


@task(name="validate-data", retries=1, retry_delay_seconds=5, timeout_seconds=900, on_failure=[report_failure])
def validate_data() -> str:
    return run([sys.executable, "src/validate_data.py"], timeout=900)


@task(name="drift-reference", retries=2, retry_delay_seconds=5, timeout_seconds=900,
      on_failure=[report_failure])
def drift_reference() -> str:
    return run([sys.executable, "src/drift_reference.py"], timeout=900)


@task(name="unit-tests", timeout_seconds=600, on_failure=[report_failure])
def unit_tests() -> str:
    return run([sys.executable, "-m", "pytest", "-q"], timeout=600)


@task(name="flaky-step-demo", retries=3, retry_delay_seconds=2, on_failure=[report_failure])
def flaky_step(simulate_failure: bool) -> str:
    """Demo of the retry mechanism: with --simulate-failure it fails on the first two attempts."""
    from prefect.runtime import task_run

    attempt = task_run.run_count
    if simulate_failure and attempt <= 2:
        raise ConnectionError(f"simulated temporary failure (attempt {attempt})")
    return f"succeeded on attempt {attempt}"


def get_json(path: str, api_url: str) -> dict:
    with urllib.request.urlopen(f"{api_url}{path}", timeout=10) as r:
        return json.loads(r.read())


@task(name="api-health", retries=3, retry_delay_seconds=5, on_failure=[report_failure])
def api_health(api_url: str) -> dict:
    health = get_json("/health", api_url)
    get_run_logger().info("API health: %s", health)
    return health


@task(name="train", timeout_seconds=6 * 3600, on_failure=[report_failure])
def train(params_file: str) -> str:
    return run([sys.executable, "src/train.py", params_file], timeout=6 * 3600)


@flow(name="road-damage-pipeline", log_prints=True)
def pipeline(api_url: str = API_URL, run_training: bool = False, params_file: str = "params.yaml",
             simulate_failure: bool = False):
    logger = get_run_logger()
    counts = check_data()                       # critical: stops the flow if there is no data
    validate_data()                             # critical
    ref = drift_reference(return_state=True)    # non-critical: the previous reference stays valid
    if ref.is_failed():
        logger.warning("Drift reference not updated, the committed one is kept")
    unit_tests()                                # critical: quality gate, like the CI
    logger.info(flaky_step(simulate_failure))
    health = api_health(api_url, return_state=True)  # non-critical: the API may not be running
    if health.is_failed():
        logger.warning("API not reachable at %s: deployment checks skipped", api_url)
    if run_training:
        if counts["valid"] == 0:
            raise RuntimeError("Training refused: the validation split is missing")
        train(params_file)
    else:
        logger.info("Training skipped (it runs on a GPU machine: --train on Kaggle or a GPU server)")


@flow(name="monitoring-check", log_prints=True)
def monitoring_check(api_url: str = API_URL, retrain_on_drift: bool = False,
                     params_file: str = "params.kaggle.yaml"):
    """Continuous Training trigger: retrain when the API sees data drift."""
    logger = get_run_logger()
    drift = task(get_json, name="read-drift", retries=3, retry_delay_seconds=5)("/drift", api_url)
    logger.info("Drift state: %s", json.dumps(drift))
    if not drift["drift_detected"]:
        logger.info("No drift on the last %s images: nothing to do", drift["images_in_window"])
        return "no_drift"
    drifting = [f for f, v in drift["features"].items() if v["drift"]]
    logger.warning("Data drift detected on %s", drifting)
    if retrain_on_drift:
        train(params_file)
        return "retrained"
    logger.warning("Retraining needed: run the pipeline with training on the GPU machine")
    return "retraining_needed"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", nargs="?", default="pipeline", choices=["pipeline", "monitor", "serve"])
    p.add_argument("--api-url", default=API_URL)
    p.add_argument("--train", action="store_true", help="also train (GPU machine)")
    p.add_argument("--params", default=None)
    p.add_argument("--simulate-failure", action="store_true")
    a = p.parse_args()
    if a.mode == "pipeline":
        pipeline(a.api_url, a.train, a.params or "params.yaml", a.simulate_failure)
    elif a.mode == "monitor":
        monitoring_check(a.api_url)
    else:
        monitoring_check.serve(name="monitoring-every-10-min", cron="*/10 * * * *",
                               parameters={"api_url": a.api_url})
