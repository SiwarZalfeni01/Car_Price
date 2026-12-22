"""Create placeholder images with real DVM file names, for SMOKE TESTS ONLY.

They let you check the whole image / multimodal pipeline (PySpark manifest ->
training -> evaluation -> API) before the real DVM-CAR front-view images are
downloaded. Metrics obtained on these images mean nothing.

    python scripts/make_synthetic_images.py --n 1500 --out /tmp/smoke/images
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("--manifest", default="data/processed/manifest.csv")
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=1500)
a = p.parse_args()

df = pd.read_csv(a.manifest).sample(a.n, random_state=0)
rng = np.random.default_rng(0)
logp = np.log(df.Price.values)
lo, hi = logp.min(), logp.max()
for (_, r), lp in zip(df.iterrows(), logp):
    t = (lp - lo) / (hi - lo)  # brighter + bigger body for expensive cars (learnable signal)
    img = Image.new("RGB", (300, 200), tuple(int(v) for v in rng.integers(150, 230, 3)))
    d = ImageDraw.Draw(img)
    w = int(120 + 120 * t)
    col = (int(255 * t), 60, int(255 * (1 - t)))
    d.rectangle([150 - w // 2, 80, 150 + w // 2, 150], fill=col)
    d.ellipse([150 - w // 2 + 5, 135, 150 - w // 2 + 35, 165], fill=(20, 20, 20))
    d.ellipse([150 + w // 2 - 35, 135, 150 + w // 2 - 5, 165], fill=(20, 20, 20))
    folder = Path(a.out) / str(r.Brand) / str(int(r.Registration_Year))
    folder.mkdir(parents=True, exist_ok=True)
    img.save(folder / r.Image_name, quality=90)
print(f"{a.n} images written to {a.out}")
