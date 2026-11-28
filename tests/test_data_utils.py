from pathlib import Path

import pytest

from data_utils import build_train_list

NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


def make_dataset(root: Path, labels: dict):
    """labels: {image_name: [class ids]} -> tiny YOLO-style train folder."""
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    for name, ids in labels.items():
        (root / "images" / "train" / f"{name}.jpg").write_bytes(b"x")
        (root / "labels" / "train" / f"{name}.txt").write_text(
            "\n".join(f"{c} 0.5 0.5 0.1 0.1" for c in ids))


def test_transverse_images_are_repeated(tmp_path):
    make_dataset(tmp_path, {"India_1": [0], "India_2": [1], "Czech_3": [1, 2], "Czech_4": []})
    out = tmp_path / "list.txt"
    info = build_train_list(tmp_path, NAMES, {"transverse_crack": 3}, out)
    assert info == {"unique_images": 4, "listed_images": 8, "repeated_images": 2}
    lines = out.read_text().splitlines()
    assert sum(ln.endswith("India_2.jpg") for ln in lines) == 3
    assert sum(ln.endswith("India_1.jpg") for ln in lines) == 1


def test_no_oversampling_lists_each_image_once(tmp_path):
    make_dataset(tmp_path, {"a": [0], "b": [3]})
    info = build_train_list(tmp_path, NAMES, {}, tmp_path / "list.txt")
    assert info["listed_images"] == info["unique_images"] == 2


def test_unknown_class_is_rejected(tmp_path):
    make_dataset(tmp_path, {"a": [0]})
    with pytest.raises(ValueError):
        build_train_list(tmp_path, NAMES, {"bridge": 2}, tmp_path / "list.txt")
