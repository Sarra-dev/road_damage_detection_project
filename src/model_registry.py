"""Register the selected model in the MLflow Model Registry and fetch it again (for the API).

Register (only if the comparison accepted the run; --force overrides):
  python src/model_registry.py register --run exp6_yolo26s --folder kaggle_runs/exp6_yolo26s

Fetch the current champion weights (what the API calls at start-up):
  python src/model_registry.py fetch            # prints the local path of best.pt
or in Python:
  from model_registry import fetch_champion
  weights = fetch_champion()                    # -> path to best.pt, then YOLO(weights)

The tracking server is MLFLOW_TRACKING_URI, otherwise the local sqlite:///mlflow.db.
The weights are stored as the artifact `model/best.pt` of the training run; a registered model version
points at it and the alias `champion` marks the version to serve.
"""
import argparse
import os
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENT = "road-damage-detection"
MODEL_NAME = "road-damage-detector"
ALIAS = "champion"
WEIGHTS_DIR = "model"
WEIGHTS_FILE = "best.pt"


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return MlflowClient()


def _find_run(client: MlflowClient, run_name: str):
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        sys.exit(f"Experiment '{EXPERIMENT}' not found. Log the runs first (src/log_kaggle_run.py).")
    runs = client.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{run_name}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        sys.exit(f"No run named '{run_name}' in '{EXPERIMENT}'.")
    return runs[0]


def accepted(run) -> bool:
    """True if the comparison script accepted this run (noise-aware verdict, else the original rule)."""
    tags = run.data.tags
    verdict = tags.get("decision_noise_aware") or tags.get("decision")
    return verdict == "keep_new"


def register(run_name: str, folder: Path | None = None, name: str = MODEL_NAME, alias: str = ALIAS,
             force: bool = False) -> str:
    client = _client()
    run = _find_run(client, run_name)
    run_id = run.info.run_id
    if not accepted(run) and not force:
        verdict = run.data.tags.get("decision_noise_aware") or run.data.tags.get("decision") or "none yet"
        sys.exit(f"Run '{run_name}' was not accepted by the comparison (verdict: {verdict}).\n"
                 "Run scripts/run_comparison.sh first, or use --force to register it anyway.")

    # make sure the weights are an artifact of the run
    have = [a.path for a in client.list_artifacts(run_id, WEIGHTS_DIR)]
    if f"{WEIGHTS_DIR}/{WEIGHTS_FILE}" not in have:
        if folder is None or not (folder / WEIGHTS_FILE).exists():
            sys.exit(f"{WEIGHTS_FILE} is not stored in the run: give --folder with the results folder.")
        client.log_artifact(run_id, str(folder / WEIGHTS_FILE), artifact_path=WEIGHTS_DIR)
        print(f"Uploaded {folder / WEIGHTS_FILE} to the run")

    source = f"{run.info.artifact_uri}/{WEIGHTS_DIR}"
    try:
        client.create_registered_model(name, description="YOLO road damage detector (cracks and potholes)")
    except mlflow.exceptions.MlflowException:
        pass  # already exists
    existing = [v for v in client.search_model_versions(f"name='{name}'") if v.run_id == run_id]
    if existing:
        version = existing[0]
        print(f"Run already registered as version {version.version}")
    else:
        version = client.create_model_version(name, source=source, run_id=run_id,
                                              description=f"weights of run {run_name}")
        print(f"Registered {name} version {version.version}")

    m = run.data.metrics
    for key, metric in [("test_mAP50", "eval/test/all/mAP50"), ("test_mAP50-95", "eval/test/all/mAP50-95")]:
        if metric in m:
            client.set_model_version_tag(name, version.version, key, f"{m[metric]:.4f}")
    client.set_model_version_tag(name, version.version, "run_name", run_name)
    client.set_registered_model_alias(name, alias, version.version)
    print(f"Alias '{alias}' -> version {version.version} ({run_name})")
    return str(version.version)


def fetch_champion(name: str = MODEL_NAME, alias: str = ALIAS, out: str = ".model_cache") -> str:
    """Download the weights of the model version behind the alias and return the path of best.pt."""
    _client()
    folder = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}@{alias}", dst_path=out)
    path = Path(folder) / WEIGHTS_FILE
    if not path.exists():
        found = list(Path(folder).rglob(WEIGHTS_FILE))
        if not found:
            raise FileNotFoundError(f"{WEIGHTS_FILE} not found in {folder}")
        path = found[0]
    return str(path)


def champion_info(name: str = MODEL_NAME, alias: str = ALIAS) -> dict:
    """Name, alias, version and tags (run name, test scores) of the model version behind the alias."""
    version = _client().get_model_version_by_alias(name, alias)
    return {"name": name, "alias": alias, "version": str(version.version), **dict(version.tags)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("--run", required=True, help="MLflow run name, e.g. exp6_yolo26s")
    r.add_argument("--folder", type=Path, help="results folder with best.pt (if not stored in the run yet)")
    r.add_argument("--name", default=MODEL_NAME)
    r.add_argument("--alias", default=ALIAS)
    r.add_argument("--force", action="store_true", help="register even if the comparison did not accept the run")
    f = sub.add_parser("fetch")
    f.add_argument("--name", default=MODEL_NAME)
    f.add_argument("--alias", default=ALIAS)
    f.add_argument("--out", default=".model_cache")
    a = p.parse_args()
    if a.cmd == "register":
        register(a.run, a.folder, a.name, a.alias, a.force)
    else:
        print(fetch_champion(a.name, a.alias, a.out))
