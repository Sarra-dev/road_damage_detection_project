import pandas as pd

from compare_logic import compare, decide, load_table

CLASSES = ["ALL", "longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


def make_csv(path, m50, m5095):
    rows = [{"split": "test", "group": "all", "class": c, "boxes": 10,
             "mAP50": m50[c], "mAP50-95": m5095[c]} for c in CLASSES]
    pd.DataFrame(rows).to_csv(path, index=False)


BASE50 = {"ALL": 0.36, "longitudinal_crack": 0.33, "transverse_crack": 0.16, "alligator_crack": 0.59, "pothole": 0.37}
BASE5095 = {c: v / 2 for c, v in BASE50.items()}


def run(tmp_path, d50, d5095):
    make_csv(tmp_path / "b.csv", BASE50, BASE5095)
    make_csv(tmp_path / "n.csv", {c: BASE50[c] + d50.get(c, 0) for c in CLASSES},
             {c: BASE5095[c] + d5095.get(c, 0) for c in CLASSES})
    return decide(compare(load_table(tmp_path / "b.csv", "test"), load_table(tmp_path / "n.csv", "test")))


def test_better_run_is_kept(tmp_path):
    d = run(tmp_path, {"ALL": 0.02, "transverse_crack": 0.03}, {"ALL": 0.01})
    assert d["keep_new"] and all(d["checks"].values())


def test_worse_overall_is_rejected(tmp_path):
    d = run(tmp_path, {"ALL": -0.02, "transverse_crack": 0.03}, {"ALL": -0.01})
    assert not d["keep_new"] and not d["checks"]["overall_mAP50-95_up"]


def test_transverse_must_improve(tmp_path):
    d = run(tmp_path, {"ALL": 0.02, "transverse_crack": -0.01}, {"ALL": 0.01})
    assert not d["keep_new"] and not d["checks"]["transverse_mAP50_up"]


def test_one_class_collapsing_is_rejected(tmp_path):
    d = run(tmp_path, {"ALL": 0.02, "transverse_crack": 0.03, "pothole": -0.06}, {"ALL": 0.01})
    assert not d["keep_new"] and d["worst_class"] == "pothole"


# ---- noise-aware verdict -------------------------------------------------------------------------
from compare_logic import decide_with_noise, noise_levels  # noqa: E402

BOXES = {"ALL": 900, "longitudinal_crack": 380, "transverse_crack": 58, "alligator_crack": 300, "pothole": 200}


def make_csv_boxes(path, m50, m5095):
    rows = [{"split": "test", "group": "all", "class": c, "boxes": BOXES[c],
             "mAP50": m50[c], "mAP50-95": m5095[c]} for c in CLASSES]
    pd.DataFrame(rows).to_csv(path, index=False)


def run_noise(tmp_path, d50, d5095, noise50=None, noise5095=None):
    """baseline vs new (given deltas), noise = baseline vs a rerun shifted by the given amounts."""
    noise50, noise5095 = noise50 or {}, noise5095 or {}
    make_csv_boxes(tmp_path / "b.csv", BASE50, BASE5095)
    make_csv_boxes(tmp_path / "n.csv", {c: BASE50[c] + d50.get(c, 0) for c in CLASSES},
                   {c: BASE5095[c] + d5095.get(c, 0) for c in CLASSES})
    make_csv_boxes(tmp_path / "s.csv", {c: BASE50[c] + noise50.get(c, 0) for c in CLASSES},
                   {c: BASE5095[c] + noise5095.get(c, 0) for c in CLASSES})
    base = load_table(tmp_path / "b.csv", "test")
    cmp_table = compare(base, load_table(tmp_path / "n.csv", "test"))
    return decide_with_noise(cmp_table, noise_levels(base, load_table(tmp_path / "s.csv", "test")))


def test_difference_inside_noise_is_inconclusive(tmp_path):
    d = run_noise(tmp_path, {"ALL": 0.004, "transverse_crack": -0.03}, {"ALL": 0.003},
                  noise50={"transverse_crack": 0.03})
    assert d["verdict"] == "inconclusive"


def test_overall_loss_beyond_noise_is_rejected(tmp_path):
    d = run_noise(tmp_path, {"ALL": -0.02}, {"ALL": -0.02})
    assert d["verdict"] == "reject"


def test_overall_gain_beyond_noise_is_kept(tmp_path):
    d = run_noise(tmp_path, {"ALL": 0.03}, {"ALL": 0.03})
    assert d["verdict"] == "keep_new"


def test_class_regression_rejects_even_if_overall_flat(tmp_path):
    d = run_noise(tmp_path, {"ALL": 0.0, "pothole": -0.05}, {"ALL": 0.0})
    assert d["verdict"] == "reject" and "pothole" in d["reason"]


def test_small_class_is_not_judged(tmp_path):
    d = run_noise(tmp_path, {"ALL": 0.0, "transverse_crack": -0.10}, {"ALL": 0.0})
    assert d["verdict"] == "inconclusive"
    transverse = next(c for c in d["classes"] if c["class"] == "transverse_crack")
    assert not transverse["judged"]


def test_class_noise_widens_the_tolerance(tmp_path):
    # pothole lost 0.04 but the seed rerun moved it by 0.05: not a regression
    d = run_noise(tmp_path, {"ALL": 0.0, "pothole": -0.04}, {"ALL": 0.0}, noise50={"pothole": 0.05})
    assert d["verdict"] == "inconclusive"
