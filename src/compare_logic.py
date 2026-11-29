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


# ---------------------------------------------------------------------------
# Noise-aware comparison
# Re-training the SAME model with another seed changes the scores a little (a lot for small classes).
# A run of the baseline with a different seed measures that noise, so a difference is only called
# real if it is larger than the noise.
# ---------------------------------------------------------------------------
MIN_OVERALL_MARGIN = 0.01   # overall mAP50-95 must move by more than this (and by more than the noise)
MIN_CLASS_BOXES = 100       # classes with fewer test boxes are reported but not judged


def noise_levels(baseline: pd.DataFrame, rerun: pd.DataFrame) -> pd.DataFrame:
    """Absolute difference between the baseline and a rerun of it with another seed."""
    out = pd.DataFrame(index=baseline.index)
    for m in METRICS:
        out[f"noise_{m}"] = (rerun[m].reindex(baseline.index) - baseline[m]).abs()
    return out


def decide_with_noise(cmp_table: pd.DataFrame, noise: pd.DataFrame) -> dict:
    """Verdict that takes the seed noise into account (group 'all' rows):
    reject       overall mAP50-95 is lower by more than the threshold, or a judged class loses
                 more mAP50 than max(0.03, its noise);
    keep_new     overall mAP50-95 is higher by more than the threshold and no judged class regresses;
    inconclusive nothing beyond the noise: keep the baseline unless the new run has another advantage.
    The overall threshold is max(overall noise, 0.01). Classes under 100 boxes are not judged."""
    t = cmp_table.xs("all", level="group")
    n = noise.xs("all", level="group")
    threshold = max(float(n.loc["ALL", "noise_mAP50-95"]), MIN_OVERALL_MARGIN)
    overall = float(t.loc["ALL", "delta_mAP50-95"])
    classes = []
    for cls in t.index.drop("ALL"):
        boxes = int(t.loc[cls, "boxes"])
        delta = float(t.loc[cls, "delta_mAP50"])
        tolerance = max(MAX_CLASS_DROP, float(n.loc[cls, "noise_mAP50"]))
        judged = boxes >= MIN_CLASS_BOXES
        classes.append({"class": cls, "boxes": boxes, "delta_mAP50": delta, "tolerance": tolerance,
                        "judged": judged, "regressed": judged and delta < -tolerance})
    regressed = [c["class"] for c in classes if c["regressed"]]
    if overall < -threshold:
        verdict, reason = "reject", f"overall mAP50-95 {overall:+.3f} is below -{threshold:.3f}"
    elif regressed:
        verdict, reason = "reject", "class(es) lost more than the tolerance: " + ", ".join(regressed)
    elif overall > threshold:
        verdict, reason = "keep_new", f"overall mAP50-95 {overall:+.3f} is above +{threshold:.3f}, no class regresses"
    else:
        verdict, reason = "inconclusive", f"overall mAP50-95 {overall:+.3f} is within +/-{threshold:.3f} and no class regresses"
    return {"verdict": verdict, "reason": reason, "overall_delta_mAP50-95": overall,
            "overall_threshold": threshold, "classes": classes}


def noise_markdown(cmp_table: pd.DataFrame, noise: pd.DataFrame, decision: dict,
                   baseline: str, new: str, split: str) -> str:
    t = cmp_table.xs("all", level="group")
    n = noise.xs("all", level="group")
    lines = [f"# {new} vs {baseline}, with seed noise ({split} split, all images)", ""]
    lines += ["`noise` = difference between two baseline runs that differ only by the seed.", "",
              "| class | boxes | delta mAP50 | noise | delta mAP50-95 | noise |", "|---|--:|--:|--:|--:|--:|"]
    for cls, r in t.iterrows():
        lines.append(f"| {cls} | {int(r['boxes'])} | {r['delta_mAP50']:+.3f} | {n.loc[cls, 'noise_mAP50']:.3f} | "
                     f"{r['delta_mAP50-95']:+.3f} | {n.loc[cls, 'noise_mAP50-95']:.3f} |")
    small = [c["class"] for c in decision["classes"] if not c["judged"]]
    lines += ["", f"**Verdict: {decision['verdict']}** ({decision['reason']}).", ""]
    if small:
        lines.append(f"Not judged (under {MIN_CLASS_BOXES} boxes): {', '.join(small)}.")
        lines.append("")
    return "\n".join(lines)
