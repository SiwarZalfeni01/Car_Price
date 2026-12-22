"""Compare the trained models on the SAME test set and draw the result figures.

    python -m src.evaluation.evaluate

Writes results/comparison.csv, results/comparison.md, results/predictions_test.csv
and figures in results/figures/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.evaluation.metrics import regression_metrics  # noqa: E402
from src.inference import PricePredictor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LABELS = {"tabular": "MLP — Tabulaire", "image": "CNN — Image", "multimodal": "Fusion multimodale"}
COLORS = {"tabular": "#257de0", "image": "#f47230", "multimodal": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def run(models_dir: Path, manifest: Path, out_dir: Path, batch_size: int = 64):
    pred = PricePredictor(models_dir)
    if not pred.models:
        raise SystemExit("no trained model found in " + str(models_dir))
    df = pd.read_csv(manifest)
    test = df[df.split == "test"]
    image_models = [m for m in pred.models if m != "tabular"]
    if image_models:
        test = test[test.has_image == 1]
    test = test.reset_index(drop=True)
    print(f"common test set: {len(test)} ads, models: {pred.available_modes}")

    records = test.to_dict("records")
    preds = {}
    for mode in pred.models:
        out = []
        for i in range(0, len(test), batch_size):
            recs = records[i:i + batch_size]
            imgs = None
            if mode != "tabular":
                imgs = []
                for r in recs:
                    with Image.open(ROOT / r["image_path"]) as im:
                        imgs.append(im.convert("RGB"))
            out.append(pred.predict_batch(mode, imgs, recs if mode != "image" else None))
        preds[mode] = np.concatenate(out)

    y = test.Price.values
    rows = [{"Modèle": LABELS[m], "key": m, **regression_metrics(y, p)} for m, p in preds.items()]
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "comparison.csv", index=False)
    md = ["| Modèle | MAE (£) | RMSE (£) | R² | MAPE (%) | n |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['Modèle']} | {r['MAE']:,.0f} | {r['RMSE']:,.0f} | {r['R2']:.3f} | {r['MAPE_%']:.1f} | {r['n']} |")
    (out_dir / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    p = test[["Adv_ID", "Brand", "Model", "Registration_Year", "Price"]].copy()
    for m, v in preds.items():
        p[f"pred_{m}"] = v.round(0)
    p.to_csv(out_dir / "predictions_test.csv", index=False)
    figures(table, preds, y, out_dir / "figures")
    return table


def figures(table: pd.DataFrame, preds: dict, y: np.ndarray, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    keys = list(table.key)

    # 1. metric bars — one chart per metric (different scales, never a dual axis)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, fmt in zip(axes, ["MAE", "RMSE", "R2"], ["£{:,.0f}", "£{:,.0f}", "{:.3f}"]):
        vals = table[metric].values
        bars = ax.bar([LABELS[k] for k in keys], vals, color=[COLORS[k] for k in keys], width=0.55,
                      edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                        va="bottom", fontsize=9, color=INK, xytext=(0, 3), textcoords="offset points")
        ax.set_title(metric if metric != "R2" else "R²", color=INK, loc="left")
        ax.tick_params(axis="x", labelsize=8)
        _style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    # 2. predicted vs actual — small multiples, log scale
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4), squeeze=False)
    lo, hi = y.min() * 0.8, y.max() * 1.2
    for ax, k in zip(axes[0], keys):
        ax.scatter(y, preds[k], s=8, alpha=0.35, color=COLORS[k], linewidths=0)
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(LABELS[k], color=INK, loc="left")
        ax.set_xlabel("Prix réel (£)", color=INK2)
        ax.set_ylabel("Prix prédit (£)", color=INK2)
        _style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 3. MAE per price band
    bands = [0, 5_000, 10_000, 20_000, 40_000, np.inf]
    names = ["<5k", "5–10k", "10–20k", "20–40k", ">40k"]
    idx = np.digitize(y, bands[1:-1])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        mae = [np.mean(np.abs(preds[k][idx == b] - y[idx == b])) if (idx == b).any() else 0 for b in range(len(names))]
        ax.bar(np.arange(len(names)) + (j - (len(keys) - 1) / 2) * w, mae, width=w, color=COLORS[k],
               label=LABELS[k], edgecolor="white", linewidth=2)
    ax.set_xticks(range(len(names)), [f"£{n}" for n in names])
    ax.set_ylabel("MAE (£)", color=INK2)
    ax.set_title("Erreur absolue moyenne par tranche de prix", color=INK, loc="left")
    ax.legend(frameon=False, labelcolor=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "mae_by_price_band.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--models-dir", default=ROOT / "models", type=Path)
    a.add_argument("--manifest", default=ROOT / "data/processed/manifest.csv", type=Path)
    a.add_argument("--out-dir", default=ROOT / "results", type=Path)
    args = a.parse_args()
    run(args.models_dir, args.manifest, args.out_dir)
