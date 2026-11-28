"""Pure comparison logic (pandas only, no MLflow) so it can be unit-tested in CI.

A "run" is described by its eval_table.csv (columns: split, group, class, boxes,
mAP50, mAP50-95, ...). The first run is the reference (baseline).
"""
import pandas as pd

METRICS = ["mAP50", "mAP50-95"]
MAX_CLASS_DROP = 0.03          # a class may not lose more than this much mAP50
TRANSVERSE = "transverse_crack"


def load_table(path, split: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[df["split"] == split].set_index(["group", "class"])


def compare(baseline: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """One row per (group, class): boxes, baseline/new value and delta for each metric."""
    out = pd.DataFrame(index=baseline.index)
    out["boxes"] = baseline["boxes"]
    for m in METRICS:
        out[f"baseline_{m}"] = baseline[m]
        out[f"new_{m}"] = new[m].reindex(baseline.index)
        out[f"delta_{m}"] = out[f"new_{m}"] - out[f"baseline_{m}"]
    return out


def decide(cmp_table: pd.DataFrame) -> dict:
    """Decision rule of the project (README): keep a new run only if
    1. overall mAP50-95 rises, 2. transverse mAP50 rises,
    3. no class loses more than 0.03 mAP50.  Uses the group 'all' rows."""
    t = cmp_table.xs("all", level="group")
    per_class = t.drop(index="ALL")
    worst_class = per_class["delta_mAP50"].idxmin()
    worst_drop = float(per_class["delta_mAP50"].min())
    checks = {
        "overall_mAP50-95_up": bool(t.loc["ALL", "delta_mAP50-95"] > 0),
        "transverse_mAP50_up": bool(t.loc[TRANSVERSE, "delta_mAP50"] > 0),
        "no_class_drop_over_0.03": bool(worst_drop > -MAX_CLASS_DROP),
    }
    return {
        "keep_new": all(checks.values()),
        "checks": checks,
        "overall_delta_mAP50": float(t.loc["ALL", "delta_mAP50"]),
        "overall_delta_mAP50-95": float(t.loc["ALL", "delta_mAP50-95"]),
        "worst_class": worst_class,
        "worst_class_delta_mAP50": worst_drop,
    }


def to_markdown(cmp_table: pd.DataFrame, decision: dict, baseline: str, new: str, split: str) -> str:
    t = cmp_table.xs("all", level="group").round(3)
    lines = [f"# {new} vs {baseline} ({split} split, all images)", ""]
    lines.append("| class | boxes | base mAP50 | new mAP50 | delta | base mAP50-95 | new mAP50-95 | delta |")
    lines.append("|---|--:|--:|--:|--:|--:|--:|--:|")
    for cls, r in t.iterrows():
        lines.append(f"| {cls} | {int(r['boxes'])} | {r['baseline_mAP50']} | {r['new_mAP50']} | "
                     f"{r['delta_mAP50']:+} | {r['baseline_mAP50-95']} | {r['new_mAP50-95']} | "
                     f"{r['delta_mAP50-95']:+} |")
    lines += ["", "## Decision rule", ""]
    for name, ok in decision["checks"].items():
        lines.append(f"- {'PASS' if ok else 'FAIL'}: {name}")
    verdict = f"keep {new}" if decision["keep_new"] else f"keep the baseline ({baseline})"
    lines += ["", f"**Verdict: {verdict}.**", ""]
    return "\n".join(lines)
