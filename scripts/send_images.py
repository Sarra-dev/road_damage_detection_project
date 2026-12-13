"""Send test images to the API to fill the monitoring dashboards (demo).

  python scripts/send_images.py --n 60                   # normal images  -> no drift
  python scripts/send_images.py --n 60 --darken 0.25     # "night" images -> brightness drift
  python scripts/send_images.py --url http://localhost:8001 --n 30
"""
import argparse
import io
import random
from pathlib import Path

import requests
from PIL import Image, ImageEnhance

TEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "rdd2022" / "data" / "images" / "test"

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8001")
p.add_argument("--n", type=int, default=50)
p.add_argument("--darken", type=float, default=None, help="brightness factor, e.g. 0.25 to simulate night images")
a = p.parse_args()

files = sorted(f for f in TEST.rglob("*.jpg"))
if not files:
    raise SystemExit(f"No images in {TEST}: run `dvc pull` first.")
for i, f in enumerate(random.Random(0).sample(files, min(a.n, len(files))), 1):
    image = Image.open(f).convert("RGB")
    if a.darken is not None:
        image = ImageEnhance.Brightness(image).enhance(a.darken)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    r = requests.post(f"{a.url}/predict", files={"file": (f.name, buffer.getvalue(), "image/jpeg")}, timeout=60)
    print(i, f.name, r.status_code, r.json().get("counts") if r.ok else r.text[:100])

print(requests.get(f"{a.url}/drift", timeout=10).json())
