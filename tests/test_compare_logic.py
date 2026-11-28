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
