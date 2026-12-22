"""Prediction routes: one endpoint per mode + metadata for the form."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.services.image_validation import InvalidImage, read_image
from backend.services.predictor_service import get_predictor
from src.inference import PricePredictor
from src.preprocessing.features import validate_features

router = APIRouter(prefix="/api")


class CarFeatures(BaseModel):
    Brand: str = Field(..., examples=["Volkswagen"])
    Model: str = Field(..., examples=["Golf"])
    Registration_Year: int = Field(..., examples=[2016])
    Mileage: float = Field(..., examples=[45000])
    Fuel_Type: Optional[str] = Field(None, examples=["Petrol"])
    Engine_Size: Optional[float] = Field(None, examples=[1.4])
    Body_Type: Optional[str] = Field(None, examples=["Hatchback"])
    Gearbox: Optional[str] = Field(None, examples=["Manual"])
    Door_num: Optional[int] = Field(None, examples=[5])
    Seat_num: Optional[int] = Field(None, examples=[5])


def _require(pred: PricePredictor, mode: str):
    if mode not in pred.models:
        raise HTTPException(503, f"Le modèle '{mode}' n'est pas encore entraîné ou chargé.")


def _features(payload: dict, pred: PricePredictor) -> dict:
    rec, errors = validate_features(payload, pred.pre)
    if errors:
        raise HTTPException(422, {"message": "Données invalides", "errors": errors})
    return rec


async def _image(file: UploadFile):
    try:
        return read_image(await file.read())
    except InvalidImage as e:
        raise HTTPException(422, {"message": str(e), "errors": [str(e)]}) from None


@router.get("/health")
def health(pred: PricePredictor = Depends(get_predictor)):
    return {"status": "ok", "available_modes": pred.available_modes, "device": str(pred.device)}


@router.get("/metadata")
def metadata(pred: PricePredictor = Depends(get_predictor)):
    if pred.pre is None:
        raise HTTPException(503, "Préprocesseur absent : lancez l'entraînement.")
    metrics = {k: (v.get("test_metrics") or v.get("val_metrics")) for k, v in pred.info.items()}
    return {**pred.pre.ui, "available_modes": pred.available_modes, "metrics": metrics}


@router.post("/predict/tabular")
def predict_tabular(body: CarFeatures, pred: PricePredictor = Depends(get_predictor)):
    _require(pred, "tabular")
    rec = _features(body.model_dump(), pred)
    return {**pred.predict("tabular", features=rec), "inputs": rec}


@router.post("/predict/image")
async def predict_image(file: UploadFile = File(...), pred: PricePredictor = Depends(get_predictor)):
    _require(pred, "image")
    img = await _image(file)
    return {**pred.predict("image", image=img), "inputs": {"filename": file.filename, "size": list(img.size)}}


@router.post("/predict/multimodal")
async def predict_multimodal(
    file: UploadFile = File(...),
    Brand: str = Form(...), Model: str = Form(...),
    Registration_Year: str = Form(...), Mileage: str = Form(...),
    Fuel_Type: Optional[str] = Form(None), Engine_Size: Optional[str] = Form(None),
    Body_Type: Optional[str] = Form(None), Gearbox: Optional[str] = Form(None),
    Door_num: Optional[str] = Form(None), Seat_num: Optional[str] = Form(None),
    pred: PricePredictor = Depends(get_predictor),
):
    _require(pred, "multimodal")
    rec = _features(dict(Brand=Brand, Model=Model, Registration_Year=Registration_Year, Mileage=Mileage,
                         Fuel_Type=Fuel_Type, Engine_Size=Engine_Size, Body_Type=Body_Type, Gearbox=Gearbox,
                         Door_num=Door_num, Seat_num=Seat_num), pred)
    img = await _image(file)
    return {**pred.predict("multimodal", image=img, features=rec),
            "inputs": {**rec, "filename": file.filename}}
