"""Data / model unit tests (no trained model or image needed)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.metrics import regression_metrics
from src.models.networks import ImageRegressor, MultimodalRegressor, TabularMLP
from src.preprocessing.features import NUM_COLS, TabularPreprocessor, validate_features

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/processed/manifest.csv"


def _toy():
    return pd.DataFrame({
        "Brand": ["Ford", "Ford", "BMW", "BMW"], "Model": ["Fiesta", "Focus", "3 Series", "X5"],
        "Fuel_Type": ["Petrol", "Diesel", "Diesel", None], "Body_Type": ["Hatchback"] * 3 + ["SUV"],
        "Gearbox": ["Manual", "Manual", "Automatic", "Automatic"], "Registration_Year": [2015, 2017, 2016, 2019],
        "Mileage": [40000, 20000, np.nan, 10000], "Engine_Size": [1.0, 1.5, 2.0, 3.0], "Door_num": [5, 5, 4, 5],
        "Seat_num": [5, 5, 5, 7], "Trim_New_Price": [14000, 19000, 30000, 60000], "Trim_CO2": [99, 110, 120, 180],
        "Price": [6000, 9000, 12000, 40000],
    })


def test_preprocessor_roundtrip(tmp_path):
    df = _toy()
    pre = TabularPreprocessor().fit(df)
    cats, nums = pre.transform(df)
    assert cats.shape == (4, 5) and nums.shape == (4, len(NUM_COLS))
    assert not np.isnan(nums).any()  # missing mileage imputed
    assert np.allclose(pre.decode_target(pre.encode_target(df.Price)), df.Price)
    pre.save(tmp_path / "p.json")
    pre2 = TabularPreprocessor.load(tmp_path / "p.json")
    assert np.array_equal(pre2.transform(df)[0], cats)


def test_unknown_category_maps_to_unk():
    pre = TabularPreprocessor().fit(_toy())
    cats, _ = pre.transform(pd.DataFrame([{"Brand": "Tesla", "Model": "Model 3", "Registration_Year": 2020, "Mileage": 1}]))
    assert cats[0, 0] == 0 and cats[0, 1] == 0


def test_validate_features():
    pre = TabularPreprocessor().fit(_toy())
    _, errors = validate_features({"Brand": "Ford", "Model": "Fiesta", "Registration_Year": 2015, "Mileage": 1000}, pre)
    assert errors == []
    _, errors = validate_features({"Brand": "", "Registration_Year": "abc"}, pre)
    assert len(errors) >= 3


def test_model_shapes():
    cats = torch.zeros(2, 5, dtype=torch.long)
    nums = torch.zeros(2, len(NUM_COLS))
    img = torch.zeros(2, 3, 224, 224)
    card = [3, 4, 3, 3, 3]
    assert TabularMLP(card, len(NUM_COLS)).eval()(cats, nums).shape == (2,)
    assert ImageRegressor(pretrained=False).eval()(image=img).shape == (2,)
    mm = MultimodalRegressor(card, len(NUM_COLS), pretrained=False).eval()
    assert mm(cats, nums, image=img).shape == (2,)
    assert mm(cats, nums, img_feat=torch.zeros(2, 1280)).shape == (2,)


def test_frozen_backbone_has_no_trainable_params():
    m = ImageRegressor(pretrained=False, unfreeze_last=0)
    assert not any(p.requires_grad for p in m.cnn.backbone.parameters())
    m2 = ImageRegressor(pretrained=False, unfreeze_last=2)
    assert any(p.requires_grad for p in m2.cnn.backbone.parameters())


def test_metrics():
    m = regression_metrics([100, 200], [110, 190])
    assert m["MAE"] == pytest.approx(10) and m["RMSE"] == pytest.approx(10)


@pytest.mark.skipif(not MANIFEST.exists(), reason="run the PySpark pipeline first")
def test_manifest_consistency():
    df = pd.read_csv(MANIFEST)
    required = ["image_path", "Adv_ID", "Brand", "Model", "Registration_Year", "Mileage", "Fuel_Type",
                "Engine_Size", "Body_Type", "Price", "split"]
    assert set(required) <= set(df.columns)
    assert df.Adv_ID.is_unique  # one image per ad, no duplicates
    assert df.Image_name.is_unique
    assert (df.Price > 0).all()
    # an ad (and its image) belongs to exactly one split
    assert df.groupby("Adv_ID").split.nunique().max() == 1
    # Image_name encodes Genmodel_ID and ad index -> must match Adv_ID
    parsed = df.Image_name.str.split(r"\$\$").map(lambda p: f"{p[4]}$${p[5]}")
    assert (parsed == df.Adv_ID).all()
    if (df.has_image == 1).any():
        sample = df[df.has_image == 1].sample(min(200, int(df.has_image.sum())), random_state=0)
        assert all((ROOT / p).exists() for p in sample.image_path)
