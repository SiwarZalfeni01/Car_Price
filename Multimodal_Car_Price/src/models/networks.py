"""The three models of the project (PyTorch).

* TabularMLP          : embeddings + numeric -> Hidden -> ReLU -> Dropout -> price
* ImageRegressor      : MobileNetV2 (pre-trained, frozen) -> regression head -> price
* MultimodalRegressor : CNN branch + MLP branch -> concatenation -> regression -> price

All models predict the standardised log-price; see TabularPreprocessor.decode_target.
The image models accept either raw images (`image`) or pre-computed pooled
MobileNetV2 features (`img_feat`, 1280-d) so that a frozen backbone can be run
once over the dataset and the heads trained quickly on a 4 GB GPU / CPU.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models as tvm

CNN_FEAT_DIM = 1280


def _emb_dim(cardinality: int) -> int:
    return int(min(32, max(4, round(1.6 * cardinality ** 0.56))))


class TabularEncoder(nn.Module):
    """Embeddings + MLP. Returns the last hidden representation."""

    def __init__(self, cardinalities: list[int], n_num: int, hidden=(256, 128), dropout: float = 0.2):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(c, _emb_dim(c)) for c in cardinalities])
        in_dim = sum(_emb_dim(c) for c in cardinalities) + n_num
        layers: list[nn.Module] = []
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        self.mlp = nn.Sequential(*layers)
        self.out_dim = in_dim

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        emb = [e(cats[:, i]) for i, e in enumerate(self.embeddings)]
        return self.mlp(torch.cat(emb + [nums], dim=1))


class TabularMLP(nn.Module):
    def __init__(self, cardinalities, n_num, hidden=(256, 128), dropout=0.2):
        super().__init__()
        self.encoder = TabularEncoder(cardinalities, n_num, hidden, dropout)
        self.head = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, cats, nums, **_):
        return self.head(self.encoder(cats, nums)).squeeze(1)


def build_mobilenet_backbone(pretrained: bool = True) -> nn.Module:
    weights = tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    net = tvm.mobilenet_v2(weights=weights)
    return nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())  # -> [N, 1280]


def set_backbone_trainable(backbone: nn.Module, unfreeze_last: int = 0):
    """Freeze the whole backbone, then optionally unfreeze its last `unfreeze_last` blocks."""
    for p in backbone.parameters():
        p.requires_grad = False
    if unfreeze_last > 0:
        blocks = list(backbone[0].children())
        for blk in blocks[-unfreeze_last:]:
            for p in blk.parameters():
                p.requires_grad = True


class _ImageBranch(nn.Module):
    def __init__(self, pretrained=True, unfreeze_last=0):
        super().__init__()
        self.backbone = build_mobilenet_backbone(pretrained)
        set_backbone_trainable(self.backbone, unfreeze_last)
        self.unfreeze_last = unfreeze_last

    def features(self, image=None, img_feat=None):
        if img_feat is not None:
            return img_feat
        if self.unfreeze_last == 0:
            self.backbone.eval()  # frozen: keep BatchNorm statistics fixed
            with torch.no_grad():
                return self.backbone(image)
        return self.backbone(image)


class ImageRegressor(nn.Module):
    def __init__(self, pretrained=True, unfreeze_last=0, hidden=256, dropout=0.3):
        super().__init__()
        self.cnn = _ImageBranch(pretrained, unfreeze_last)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(CNN_FEAT_DIM, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, image=None, img_feat=None, **_):
        return self.head(self.cnn.features(image, img_feat)).squeeze(1)


class MultimodalRegressor(nn.Module):
    """Feature-level fusion (concatenation) of a CNN branch and an MLP branch."""

    def __init__(self, cardinalities, n_num, pretrained=True, unfreeze_last=0,
                 visual_dim=256, tab_hidden=(256, 128), fusion_hidden=128, dropout=0.3):
        super().__init__()
        self.cnn = _ImageBranch(pretrained, unfreeze_last)
        self.visual_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(CNN_FEAT_DIM, visual_dim), nn.ReLU())
        self.tabular = TabularEncoder(cardinalities, n_num, tab_hidden, dropout=0.2)
        self.regressor = nn.Sequential(
            nn.Linear(visual_dim + self.tabular.out_dim, fusion_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fusion_hidden, 1),
        )

    def forward(self, cats, nums, image=None, img_feat=None, **_):
        v = self.visual_proj(self.cnn.features(image, img_feat))
        t = self.tabular(cats, nums)
        return self.regressor(torch.cat([v, t], dim=1)).squeeze(1)


def build_model(kind: str, cfg: dict) -> nn.Module:
    if kind == "tabular":
        return TabularMLP(cfg["cardinalities"], cfg["n_num"], tuple(cfg.get("hidden", (256, 128))), cfg.get("dropout", 0.2))
    if kind == "image":
        return ImageRegressor(cfg.get("pretrained", True), cfg.get("unfreeze_last", 0))
    if kind == "multimodal":
        return MultimodalRegressor(cfg["cardinalities"], cfg["n_num"], cfg.get("pretrained", True), cfg.get("unfreeze_last", 0))
    raise ValueError(f"unknown model kind: {kind}")
