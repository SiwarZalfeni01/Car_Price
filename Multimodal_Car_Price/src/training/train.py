"""Train one of the three models.

    python -m src.training.train --model tabular
    python -m src.training.train --model image       --batch-size 8
    python -m src.training.train --model multimodal  --batch-size 8

With the default frozen backbone (--unfreeze-last 0) the MobileNetV2 features
are computed once and cached in data/processed/ (fast, low VRAM). Use
--unfreeze-last 2 --no-cache for a limited fine-tuning of the last blocks
(images are then loaded progressively from disk at every epoch).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import regression_metrics
from src.models.networks import build_model
from src.preprocessing.features import NUM_COLS, TabularPreprocessor
from src.training.data import CarDataset, extract_cnn_features, load_manifest, train_transform

ROOT = Path(__file__).resolve().parents[2]


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def fit_or_load_preprocessor(manifest_path: Path, models_dir: Path, refit: bool = False) -> TabularPreprocessor:
    """The preprocessor is always fitted on the train split of the FULL manifest."""
    PRE_PATH = models_dir / "preprocessor.json"
    if PRE_PATH.exists() and not refit:
        return TabularPreprocessor.load(PRE_PATH)
    df = pd.read_csv(manifest_path)
    trim_path = manifest_path.parent / "trim_lookup.csv"
    trim = pd.read_csv(trim_path) if trim_path.exists() else None
    pre = TabularPreprocessor().fit(df[df.split == "train"], trim)
    pre.save(PRE_PATH)
    print(f"preprocessor saved -> {PRE_PATH}")
    return pre


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, device, pre: TabularPreprocessor) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, ys = [], []
    for b in loader:
        b = to_device(b, device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            z = model(**{k: v for k, v in b.items() if k != "y"})
        zs.append(z.float().cpu().numpy())
        ys.append(b["y"].cpu().numpy())
    return pre.decode_target(np.concatenate(zs)), pre.decode_target(np.concatenate(ys))


def train(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)
    manifest_path = Path(args.manifest)
    models_dir, res_dir = Path(args.models_dir), Path(args.results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    pre = fit_or_load_preprocessor(manifest_path, models_dir, args.refit_preprocessor)

    use_image = args.model in ("image", "multimodal")
    use_tab = args.model in ("tabular", "multimodal")
    df = load_manifest(manifest_path, need_images=use_image)
    if args.max_samples:
        df = df.sample(n=min(args.max_samples, len(df)), random_state=args.seed)
    splits = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    print({k: len(v) for k, v in splits.items()}, "device:", device)

    cfg = {"cardinalities": pre.cardinalities, "n_num": len(NUM_COLS), "pretrained": not args.no_pretrained,
           "unfreeze_last": args.unfreeze_last, "hidden": [256, 128], "dropout": 0.2}
    model = build_model(args.model, cfg).to(device)

    # -------- frozen backbone: compute the CNN features once
    feats = {s: None for s in splits}
    cache = use_image and args.unfreeze_last == 0 and not args.no_cache
    if cache:
        tag = "pretrained" if cfg["pretrained"] else "random"
        for s, d in splits.items():
            cf = manifest_path.parent / f"cnn_features_{tag}_{s}{'_n' + str(args.max_samples) if args.max_samples else ''}.npz"
            print(f"extracting MobileNetV2 features [{s}] ...")
            feats[s] = extract_cnn_features(d, model.cnn.backbone, ROOT, device, cf,
                                            batch_size=max(args.batch_size, 32), num_workers=args.num_workers)

    def make_loader(s, shuffle):
        ds = CarDataset(splits[s], pre, ROOT, use_image, use_tab,
                        transform=train_transform if (shuffle and not cache) else None, img_feats=feats[s])
        bs = args.batch_size if (use_image and not cache) else max(args.batch_size, 256)
        workers = args.num_workers if (use_image and not cache) else 0
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                          pin_memory=device.type == "cuda", drop_last=shuffle and len(ds) > bs)

    loaders = {"train": make_loader("train", True), "val": make_loader("val", False), "test": make_loader("test", False)}

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = torch.nn.SmoothL1Loss(beta=0.5)

    out_path = models_dir / f"{args.model}_model.pth"
    best, bad, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run, n = time.perf_counter(), 0.0, 0
        for b in loaders["train"]:
            b = to_device(b, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(**{k: v for k, v in b.items() if k != "y"}).float(), b["y"])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item() * len(b["y"])
            n += len(b["y"])
        yp, yt = predict(model, loaders["val"], device, pre)
        m = regression_metrics(yt, yp)
        sched.step(m["MAE"])
        history.append({"epoch": epoch, "train_loss": run / max(n, 1), **{f"val_{k}": v for k, v in m.items()}})
        print(f"epoch {epoch:3d}  loss {run / max(n, 1):.4f}  val MAE £{m['MAE']:.0f}  RMSE £{m['RMSE']:.0f}  "
              f"R2 {m['R2']:.4f}  ({time.perf_counter() - t0:.1f}s)", flush=True)
        if m["MAE"] < best - 1e-6:
            best, bad = m["MAE"], 0
            torch.save({"kind": args.model, "config": cfg, "state_dict": model.state_dict(),
                        "epoch": epoch, "val_metrics": m}, out_path)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break

    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    yp, yt = predict(model, loaders["test"], device, pre)
    test_m = regression_metrics(yt, yp)
    ckpt["test_metrics"] = test_m
    torch.save(ckpt, out_path)
    print("TEST:", json.dumps(test_m, indent=2))

    pd.DataFrame(history).to_csv(res_dir / f"history_{args.model}.csv", index=False)
    with open(res_dir / f"metrics_{args.model}.json", "w") as f:
        json.dump({"val": ckpt["val_metrics"], "test": test_m, "best_epoch": ckpt["epoch"],
                   "args": {k: str(v) for k, v in vars(args).items()}}, f, indent=2)
    return test_m


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["tabular", "image", "multimodal"], required=True)
    p.add_argument("--manifest", default=str(ROOT / "data/processed/manifest.csv"))
    p.add_argument("--models-dir", default=str(ROOT / "models"))
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--unfreeze-last", type=int, default=0, help="MobileNetV2 blocks to fine-tune (0 = frozen)")
    p.add_argument("--no-cache", action="store_true", help="do not cache CNN features")
    p.add_argument("--no-pretrained", action="store_true", help="random-init MobileNetV2 (tests only)")
    p.add_argument("--max-samples", type=int, default=0, help="sub-sample the dataset (quick experiments)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--refit-preprocessor", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
