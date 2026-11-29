"""Compare a new run with the baseline and log the comparison to MLflow.

Usage (from the project root, after both runs were logged with log_kaggle_run.py):
  python src/compare_runs_mlflow.py kaggle_runs/baseline kaggle_runs/exp4_imgsz960 \
      --baseline-name baseline_yolov8s --new-name exp4_imgsz960

What it does:
  * reads eval_table.csv of both runs (valid + test splits, per country and per class)
  * applies the project's decision rule (see compare_logic.decide)
  * creates ONE MLflow run "compare_<new>_vs_<baseline>" in the same experiment with
      - metrics  delta/<split>/<group>/<class>/<metric>  and  decision/*
      - artifacts: comparison_<split>.csv, comparison_<split>.md, bar chart, training-curve chart
      - tags linking the two compared runs
  * tags the new run with its decision (decision=keep / rejected) so it shows in the runs table
  * optional --noise-dir: a rerun of the baseline with another seed (e.g. baseline_seed1). It measures
    the run-to-run noise, and a second, noise-aware verdict is added (reject / keep_new / inconclusive)
The tracking server is MLFLOW_TRACKING_URI, otherwise the local sqlite:///mlflow.db.
"""
import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from compare_logic import (  # noqa: E402
    compare,
    decide,
    decide_with_noise,
    load_table,
    noise_levels,
    noise_markdown,
    to_markdown,
)

p = argparse.ArgumentParser()
p.add_argument("baseline_dir", type=Path)
p.add_argument("new_dir", type=Path)
p.add_argument("--baseline-name", default="baseline_yolov8s")
p.add_argument("--new-name", required=True)
p.add_argument("--splits", nargs="+", default=["test", "valid"])
p.add_argument("--noise-dir", type=Path, help="results folder of a baseline rerun with another seed")
p.add_argument("--noise-name", default="baseline_seed1")
p.add_argument("--decision-split", default="test", help="split the verdict is based on")
args = p.parse_args()

for d in (args.baseline_dir, args.new_dir, *([args.noise_dir] if args.noise_dir else [])):
    if not (d / "eval_table.csv").exists():
        sys.exit(f"{d}/eval_table.csv not found: give the extracted results folders.")

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
experiment = mlflow.set_experiment("road-damage-detection")
client = MlflowClient()


def run_id_of(name):
    runs = client.search_runs([experiment.experiment_id], filter_string=f"tags.mlflow.runName = '{name}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        print(f"Warning: no MLflow run named '{name}'. Log it first with src/log_kaggle_run.py.")
    return runs[0].info.run_id if runs else None


base_id, new_id = run_id_of(args.baseline_name), run_id_of(args.new_name)
tables, decisions, noises, noise_decisions = {}, {}, {}, {}
for split in args.splits:
    base_table = load_table(args.baseline_dir / "eval_table.csv", split)
    tables[split] = compare(base_table, load_table(args.new_dir / "eval_table.csv", split))
    decisions[split] = decide(tables[split])
    if args.noise_dir:
        noises[split] = noise_levels(base_table, load_table(args.noise_dir / "eval_table.csv", split))
        noise_decisions[split] = decide_with_noise(tables[split], noises[split])
verdict = decisions[args.decision_split]
noise_verdict = noise_decisions.get(args.decision_split)


def bar_chart(path, split):
    t = tables[split].xs("all", level="group")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m in zip(axes, ["mAP50", "mAP50-95"]):
        x = range(len(t))
        err = noises[split].xs("all", level="group")[f"noise_{m}"] if split in noises else None
        ax.bar([i - 0.2 for i in x], t[f"baseline_{m}"], 0.4, yerr=err, capsize=3,
               label=args.baseline_name + (" (+/- seed noise)" if err is not None else ""))
        ax.bar([i + 0.2 for i in x], t[f"new_{m}"], 0.4, label=args.new_name)
        ax.set_xticks(list(x))
        ax.set_xticklabels([c.replace("_crack", "") for c in t.index], rotation=20)
        ax.set_title(f"{m} ({split})")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def curves_chart(path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, d in [(args.baseline_name, args.baseline_dir), (args.new_name, args.new_dir)]:
        f = d / "train_run" / "results.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        r.columns = [c.strip() for c in r.columns]
        axes[0].plot(r["epoch"], r["metrics/mAP50-95(B)"], label=name)
        axes[1].plot(r["epoch"], r["val/box_loss"], label=name)
    axes[0].set_title("validation mAP50-95 per epoch")
    axes[1].set_title("validation box loss per epoch")
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


run_name = f"compare_{args.new_name}_vs_{args.baseline_name}"
# re-running the script replaces the previous comparison instead of piling up duplicates
for old_run in client.search_runs([experiment.experiment_id], filter_string=f"tags.mlflow.runName = '{run_name}'"):
    client.delete_run(old_run.info.run_id)
with mlflow.start_run(run_name=run_name) as run, tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    mlflow.set_tags({
        "type": "comparison", "baseline_run": args.baseline_name, "new_run": args.new_name,
        "baseline_run_id": base_id or "", "new_run_id": new_id or "",
        "decision": "keep_new" if verdict["keep_new"] else "keep_baseline",
        "decision_split": args.decision_split,
    })
    if noise_verdict:
        mlflow.set_tags({"decision_noise_aware": noise_verdict["verdict"], "noise_run": args.noise_name})
    mlflow.log_param("decision_rule", "mAP50-95 up, transverse mAP50 up, no class mAP50 drop > 0.03")

    for split, t in tables.items():
        for (group, cls), row in t.iterrows():
            for m in ["mAP50", "mAP50-95"]:
                for kind in ["baseline", "new", "delta"]:
                    v = row[f"{kind}_{m}"]
                    if isinstance(v, float) and not math.isnan(v):
                        mlflow.log_metric(f"{kind}/{split}/{group}/{cls}/{m}", v)
        for name, ok in decisions[split]["checks"].items():
            mlflow.log_metric(f"decision/{split}/{name}", float(ok))
        mlflow.log_metric(f"decision/{split}/keep_new", float(decisions[split]["keep_new"]))

        if split in noises:
            for (group, cls), row in noises[split].iterrows():
                for m in ["mAP50", "mAP50-95"]:
                    if not math.isnan(row[f"noise_{m}"]):
                        mlflow.log_metric(f"noise/{split}/{group}/{cls}/{m}", row[f"noise_{m}"])
            nd = noise_decisions[split]
            mlflow.log_metric(f"decision_noise/{split}/overall_threshold", nd["overall_threshold"])
            mlflow.log_metric(f"decision_noise/{split}/keep_new", float(nd["verdict"] == "keep_new"))
            mlflow.log_metric(f"decision_noise/{split}/reject", float(nd["verdict"] == "reject"))
            (tmp / f"comparison_noise_{split}.md").write_text(
                noise_markdown(t, noises[split], nd, args.baseline_name, args.new_name, split))
        t.round(4).to_csv(tmp / f"comparison_{split}.csv")
        (tmp / f"comparison_{split}.md").write_text(
            to_markdown(t, decisions[split], args.baseline_name, args.new_name, split))
        bar_chart(tmp / f"bars_{split}.png", split)
    curves_chart(tmp / "training_curves.png")
    mlflow.log_artifacts(str(tmp), artifact_path="comparison")

    # make the verdict visible in the runs table of the two compared runs
    if new_id:
        client.set_tag(new_id, "decision", "keep_new" if verdict["keep_new"] else "rejected_vs_baseline")
        client.set_tag(new_id, "compared_with", args.baseline_name)
        if noise_verdict:
            client.set_tag(new_id, "decision_noise_aware", noise_verdict["verdict"])
    if base_id:
        client.set_tag(base_id, "role", "baseline")

    print(f"Logged comparison run '{run_name}' ({run.info.run_id}) to {mlflow.get_tracking_uri()}")

print()
print(args.new_name, "vs", args.baseline_name, f"[{args.decision_split} split]")
for name, ok in verdict["checks"].items():
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
print(f"  overall mAP50 {verdict['overall_delta_mAP50']:+.3f} | mAP50-95 {verdict['overall_delta_mAP50-95']:+.3f} "
      f"| worst class {verdict['worst_class']} {verdict['worst_class_delta_mAP50']:+.3f}")
print("  Verdict:", f"keep {args.new_name}" if verdict["keep_new"] else f"keep the baseline ({args.baseline_name})")
if noise_verdict:
    print(f"  Noise-aware verdict (noise run: {args.noise_name}): {noise_verdict['verdict']} - {noise_verdict['reason']}")
