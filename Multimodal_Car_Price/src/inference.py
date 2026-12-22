"""Load the trained models once and predict a price in one of the three modes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.models.networks import build_model
from src.preprocessing.features import TabularPreprocessor
from src.training.data import eval_transform

MODES = ("tabular", "image", "multimodal")


class PricePredictor:
    def __init__(self, models_dir: str | Path, device: str = "auto"):
        self.models_dir = Path(models_dir)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else ("cpu" if device == "auto" else device))
        pre_path = self.models_dir / "preprocessor.json"
        self.pre = TabularPreprocessor.load(pre_path) if pre_path.exists() else None
        self.models: dict[str, torch.nn.Module] = {}
        self.info: dict[str, dict] = {}
        for kind in MODES:
            path = self.models_dir / f"{kind}_model.pth"
            if not path.exists():
                continue
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            cfg = dict(ckpt["config"], pretrained=False)  # weights come from the checkpoint
            model = build_model(kind, cfg)
            model.load_state_dict(ckpt["state_dict"])
            self.models[kind] = model.to(self.device).eval()
            self.info[kind] = {"val_metrics": ckpt.get("val_metrics"), "test_metrics": ckpt.get("test_metrics"),
                               "epoch": ckpt.get("epoch")}

    @property
    def available_modes(self) -> list[str]:
        return list(self.models)

    def _tab(self, records: list[dict]):
        cats, nums = self.pre.transform(pd.DataFrame(records))
        return torch.from_numpy(cats).to(self.device), torch.from_numpy(nums).to(self.device)

    def _img(self, images: list[Image.Image]):
        return torch.stack([eval_transform(im.convert("RGB")) for im in images]).to(self.device)

    @torch.no_grad()
    def predict_batch(self, mode: str, images: list[Image.Image] | None = None,
                      records: list[dict] | None = None) -> np.ndarray:
        if mode not in self.models:
            raise KeyError(f"model '{mode}' is not available (train it first)")
        kw = {}
        if mode in ("tabular", "multimodal"):
            kw["cats"], kw["nums"] = self._tab(records)
        if mode in ("image", "multimodal"):
            kw["image"] = self._img(images)
        z = self.models[mode](**kw).float().cpu().numpy()
        return self.pre.decode_target(z)

    def predict(self, mode: str, image: Image.Image | None = None, features: dict | None = None) -> dict:
        price = float(self.predict_batch(mode, [image] if image is not None else None,
                                         [features] if features is not None else None)[0])
        val = (self.info.get(mode) or {}).get("val_metrics") or {}
        mape = val.get("MAPE_%")
        out = {"mode": mode, "price": round(price, 2), "currency": "GBP"}
        if mape:
            out["typical_error_pct"] = round(mape, 1)
            out["range"] = [round(price * (1 - mape / 100), -1), round(price * (1 + mape / 100), -1)]
        return out
