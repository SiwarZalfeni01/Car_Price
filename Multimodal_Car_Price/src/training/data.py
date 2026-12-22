"""Datasets, image transforms and MobileNetV2 feature caching."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.preprocessing.features import TabularPreprocessor

IMG_SIZE = 224
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

eval_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

train_transform = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.15, 0.15, 0.1),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def load_manifest(path: str | Path, need_images: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    if need_images:
        df = df[df.has_image == 1].reset_index(drop=True)
        if df.empty:
            raise SystemExit(
                "manifest.csv contains no image. Download the DVM-CAR front-view images into "
                "data/raw/images/ and re-run the PySpark pipeline (see README)."
            )
    return df


class CarDataset(Dataset):
    """Loads images progressively from disk; tabular features are pre-encoded once."""

    def __init__(self, df: pd.DataFrame, pre: TabularPreprocessor, project_root: Path,
                 use_image: bool, use_tabular: bool, transform=None, img_feats: np.ndarray | None = None):
        self.df = df.reset_index(drop=True)
        self.root = Path(project_root)
        self.use_image, self.use_tabular = use_image, use_tabular
        self.transform = transform or eval_transform
        self.img_feats = img_feats
        self.y = torch.from_numpy(pre.encode_target(self.df.Price.values))
        if use_tabular:
            c, n = pre.transform(self.df)
            self.cats, self.nums = torch.from_numpy(c), torch.from_numpy(n)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        item = {"y": self.y[i]}
        if self.use_tabular:
            item["cats"], item["nums"] = self.cats[i], self.nums[i]
        if self.use_image:
            if self.img_feats is not None:
                item["img_feat"] = torch.from_numpy(self.img_feats[i])
            else:
                item["image"] = self.transform(load_rgb(self.root / self.df.image_path[i]))
        return item


class _ImageOnly(Dataset):
    def __init__(self, paths, root):
        self.paths, self.root = list(paths), Path(root)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return eval_transform(load_rgb(self.root / self.paths[i]))


@torch.no_grad()
def extract_cnn_features(df: pd.DataFrame, backbone: torch.nn.Module, project_root: Path, device,
                         cache_file: Path | None = None, batch_size: int = 32, num_workers: int = 2) -> np.ndarray:
    """Run the frozen MobileNetV2 once over the images and cache the 1280-d vectors."""
    if cache_file is not None and cache_file.exists():
        data = np.load(cache_file, allow_pickle=True)
        if list(data["adv_ids"]) == df.Adv_ID.tolist():
            return data["feats"]
    backbone = backbone.to(device).eval()
    loader = DataLoader(_ImageOnly(df.image_path, project_root), batch_size=batch_size,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    out = []
    for k, x in enumerate(loader):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(backbone(x.to(device, non_blocking=True)).float().cpu().numpy())
        if k % 50 == 0:
            print(f"  features {min((k + 1) * batch_size, len(df))}/{len(df)}", flush=True)
    feats = np.concatenate(out).astype(np.float32)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, feats=feats, adv_ids=np.array(df.Adv_ID.tolist(), dtype=object))
    return feats
