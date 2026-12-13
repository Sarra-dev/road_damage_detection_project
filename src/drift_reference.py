"""Compute the reference image statistics of the training set, used by the API's drift monitoring.

  python src/drift_reference.py            # 600 random train images -> configs/drift_reference.json
  python src/drift_reference.py --n 1000

Needs the data (dvc pull). The output is a small JSON file that is committed with the code.
"""
import argparse
import json
import random
import statistics
from pathlib import Path

from PIL import Image

from drift import FEATURES, REFERENCE_FILE, image_stats

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "raw" / "rdd2022" / "data" / "images" / "train"


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    k = (len(values) - 1) * q
    low, high = int(k), min(int(k) + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (k - low)


def main(n: int, seed: int, out: Path) -> None:
    files = sorted(p for p in TRAIN.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"No images in {TRAIN}: run `dvc pull` first.")
    sample = random.Random(seed).sample(files, min(n, len(files)))
    rows = []
    for i, f in enumerate(sample, 1):
        with Image.open(f) as im:
            rows.append(image_stats(im.convert("RGB")))
        if i % 100 == 0:
            print(f"{i}/{len(sample)} images")

    reference = {"source": "train split", "n_images": len(rows), "seed": seed, "features": {}}
    for feat in FEATURES:
        values = [r[feat] for r in rows]
        reference["features"][feat] = {
            "mean": round(statistics.mean(values), 3),
            "std": round(statistics.stdev(values), 3),
            "p05": round(percentile(values, 0.05), 3),
            "p95": round(percentile(values, 0.95), 3),
        }
    out.write_text(json.dumps(reference, indent=2))
    print(f"Saved {out}")
    print(json.dumps(reference["features"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=REFERENCE_FILE)
    a = p.parse_args()
    main(a.n, a.seed, a.out)
