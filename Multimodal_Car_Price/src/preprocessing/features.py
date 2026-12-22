"""Tabular preprocessing shared by training, evaluation and the API.

* missing values  -> median (numeric, per model when available) / "<UNK>" (categorical)
* categorical     -> integer indices (fed to embedding layers of the MLP)
* numeric         -> log1p for skewed columns, then standardisation (z-score)
* target          -> log(price), standardised; predictions are converted back to GBP

Everything is fitted on the TRAIN split only and saved to JSON so that the
backend applies exactly the same transformation.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CAT_COLS = ["Brand", "Model", "Fuel_Type", "Body_Type", "Gearbox"]
NUM_COLS = ["Registration_Year", "Mileage", "Engine_Size", "Door_num", "Seat_num", "Trim_New_Price", "Trim_CO2"]
LOG_COLS = {"Mileage", "Trim_New_Price"}
# Features taken from the catalogue (Trim_table) or that the user may leave empty:
# filled from per-model statistics, then from global medians.
MODEL_LEVEL_FILL = ["Engine_Size", "Door_num", "Seat_num", "Trim_New_Price", "Trim_CO2"]
UNK = "<UNK>"


def model_key(brand, model) -> str:
    return f"{str(brand).strip()}::{str(model).strip()}"


@dataclass
class TabularPreprocessor:
    vocab: dict[str, list[str]] = field(default_factory=dict)
    num_median: dict[str, float] = field(default_factory=dict)
    num_mean: dict[str, float] = field(default_factory=dict)
    num_std: dict[str, float] = field(default_factory=dict)
    model_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    trim_lookup: dict[str, dict[str, float]] = field(default_factory=dict)  # "Brand::Model::Year"
    target_mean: float = 0.0
    target_std: float = 1.0
    ui: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, trim_lookup: pd.DataFrame | None = None, min_count: int = 1):
        for c in CAT_COLS:
            vc = train[c].dropna().astype(str).str.strip().value_counts()
            self.vocab[c] = [UNK] + sorted(vc[vc >= min_count].index.tolist())

        keys = train.apply(lambda r: model_key(r.Brand, r.Model), axis=1)
        grouped = train.assign(_k=keys).groupby("_k")[MODEL_LEVEL_FILL].median()
        self.model_stats = {
            k: {c: float(v) for c, v in row.items() if pd.notna(v)} for k, row in grouped.iterrows()
        }

        if trim_lookup is not None and len(trim_lookup):
            for r in trim_lookup.itertuples(index=False):
                k = f"{model_key(r.Brand, r.Model)}::{int(r.Year)}"
                d = {}
                if pd.notna(r.Trim_New_Price):
                    d["Trim_New_Price"] = float(r.Trim_New_Price)
                if pd.notna(r.Trim_CO2):
                    d["Trim_CO2"] = float(r.Trim_CO2)
                self.trim_lookup[k] = d

        x = self._numeric_raw(train)
        for c in NUM_COLS:
            col = x[c]
            self.num_median[c] = float(col.median())
            filled = col.fillna(self.num_median[c])
            self.num_mean[c] = float(filled.mean())
            self.num_std[c] = float(filled.std() or 1.0)

        y = np.log(train["Price"].astype(float).values)
        self.target_mean, self.target_std = float(y.mean()), float(y.std())
        self._build_ui(train)
        return self

    def _build_ui(self, train: pd.DataFrame):
        models_by_brand = (
            train.groupby("Brand")["Model"].apply(lambda s: sorted(s.dropna().unique().tolist())).to_dict()
        )
        self.ui = {
            "brands": sorted(models_by_brand),
            "models_by_brand": models_by_brand,
            "fuel_types": self.vocab["Fuel_Type"][1:],
            "body_types": self.vocab["Body_Type"][1:],
            "gearboxes": self.vocab["Gearbox"][1:],
            "year_range": [int(train.Registration_Year.min()), int(train.Registration_Year.max())],
            "mileage_max": int(train.Mileage.quantile(0.999)),
            "currency": "GBP",
        }

    # ------------------------------------------------------------ transform
    def fill_catalogue(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill catalogue / optional columns from Trim lookup and per-model medians."""
        df = df.copy()
        for c in NUM_COLS:
            if c not in df:
                df[c] = np.nan
        for i, r in df.iterrows():
            mk = model_key(r.get("Brand"), r.get("Model"))
            year = r.get("Registration_Year")
            trim = self.trim_lookup.get(f"{mk}::{int(year)}", {}) if pd.notna(year) else {}
            stats = self.model_stats.get(mk, {})
            for c in MODEL_LEVEL_FILL:
                if pd.isna(df.at[i, c]):
                    v = trim.get(c, stats.get(c))
                    if v is not None:
                        df.at[i, c] = v
        return df

    def _numeric_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        x = pd.DataFrame(index=df.index)
        for c in NUM_COLS:
            col = pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
            x[c] = np.log1p(col.clip(lower=0)) if c in LOG_COLS else col
        return x

    def transform(self, df: pd.DataFrame, fill: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return (categorical indices [N, n_cat] int64, numeric [N, n_num] float32)."""
        if fill:
            df = self.fill_catalogue(df)
        cats = np.zeros((len(df), len(CAT_COLS)), dtype=np.int64)
        for j, c in enumerate(CAT_COLS):
            index = {v: i for i, v in enumerate(self.vocab[c])}
            vals = df[c] if c in df else pd.Series([None] * len(df))
            cats[:, j] = [index.get(str(v).strip(), 0) if pd.notna(v) else 0 for v in vals]
        x = self._numeric_raw(df)
        nums = np.stack(
            [((x[c].fillna(self.num_median[c]) - self.num_mean[c]) / self.num_std[c]).values for c in NUM_COLS],
            axis=1,
        ).astype(np.float32)
        return cats, nums

    def encode_target(self, price) -> np.ndarray:
        return ((np.log(np.asarray(price, dtype=np.float64)) - self.target_mean) / self.target_std).astype(np.float32)

    def decode_target(self, z) -> np.ndarray:
        return np.exp(np.asarray(z, dtype=np.float64) * self.target_std + self.target_mean)

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocab[c]) for c in CAT_COLS]

    # -------------------------------------------------------------- persist
    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: str | Path) -> "TabularPreprocessor":
        with open(path) as f:
            return cls(**json.load(f))


def validate_features(payload: dict, pre: TabularPreprocessor) -> tuple[dict, list[str]]:
    """Validate a form payload coming from the UI. Returns (clean_record, errors)."""
    errors: list[str] = []
    rec: dict = {}
    brand = (payload.get("Brand") or "").strip()
    model = (payload.get("Model") or "").strip()
    if not brand:
        errors.append("La marque (Brand) est obligatoire.")
    if not model:
        errors.append("Le modèle (Model) est obligatoire.")
    rec["Brand"], rec["Model"] = brand, model

    def num(name, lo, hi, required=False):
        v = payload.get(name)
        if v in (None, ""):
            if required:
                errors.append(f"{name} est obligatoire.")
            return None
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{name} doit être un nombre.")
            return None
        if not math.isfinite(v) or not (lo <= v <= hi):
            errors.append(f"{name} doit être compris entre {lo} et {hi}.")
            return None
        return v

    rec["Registration_Year"] = num("Registration_Year", 1950, 2025, required=True)
    rec["Mileage"] = num("Mileage", 0, 1_000_000, required=True)
    rec["Engine_Size"] = num("Engine_Size", 0.5, 8.5)
    rec["Door_num"] = num("Door_num", 0, 7)
    rec["Seat_num"] = num("Seat_num", 1, 17)
    for c in ("Fuel_Type", "Body_Type", "Gearbox"):
        v = payload.get(c)
        rec[c] = v.strip() if isinstance(v, str) and v.strip() else None
    return rec, errors
