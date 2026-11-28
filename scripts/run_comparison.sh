#!/usr/bin/env sh
# Log the baseline and the new run into MLflow (skipped if already logged), then compare them.
# Usage: scripts/run_comparison.sh [baseline_dir] [new_dir] [new_name]
set -eu
BASE_DIR="${1:-kaggle_runs/baseline}"
NEW_DIR="${2:-kaggle_runs/exp4_imgsz960}"
NEW_NAME="${3:-exp4_imgsz960}"
BASE_NAME="baseline_yolov8s"

# Log one run. Skip only if it is already in MLflow; any other error stops the script.
log_run() {
  if out=$(python src/log_kaggle_run.py "$@" 2>&1); then
    echo "$out"
  elif echo "$out" | grep -q "already exists"; then
    echo "-> already logged, skipping: $3"
  else
    echo "$out"
    return 1
  fi
}

log_run "$BASE_DIR" --name "$BASE_NAME" --tag selected=v1
log_run "$NEW_DIR" --name "$NEW_NAME"
python src/compare_runs_mlflow.py "$BASE_DIR" "$NEW_DIR" --baseline-name "$BASE_NAME" --new-name "$NEW_NAME"
