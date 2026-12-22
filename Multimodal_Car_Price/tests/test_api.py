"""API tests. Set MODELS_DIR to a folder holding the trained models (default: models/)."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from backend.services.predictor_service import get_predictor

client = TestClient(app)
pred = get_predictor()
CAR = {"Brand": "Volkswagen", "Model": "Golf", "Registration_Year": 2016, "Mileage": 45000,
       "Fuel_Type": "Petrol", "Engine_Size": 1.4, "Body_Type": "Hatchback", "Gearbox": "Manual",
       "Door_num": 5, "Seat_num": 5}


def _jpeg(size=(300, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 30, 30)).save(buf, "JPEG")
    return buf.getvalue()


def needs(mode):
    return pytest.mark.skipif(mode not in pred.models, reason=f"{mode} model not trained")


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_metadata():
    r = client.get("/api/metadata")
    assert r.status_code == 200
    assert "Volkswagen" in r.json()["brands"]


@needs("tabular")
def test_tabular_prediction():
    r = client.post("/api/predict/tabular", json=CAR)
    assert r.status_code == 200, r.text
    assert r.json()["price"] > 0 and r.json()["currency"] == "GBP"


@needs("tabular")
def test_tabular_missing_optional_fields():
    r = client.post("/api/predict/tabular", json={k: CAR[k] for k in ("Brand", "Model", "Registration_Year", "Mileage")})
    assert r.status_code == 200, r.text


@needs("tabular")
def test_tabular_invalid_values():
    r = client.post("/api/predict/tabular", json={**CAR, "Registration_Year": 1800, "Mileage": -5})
    assert r.status_code == 422


@needs("tabular")
def test_tabular_missing_required():
    r = client.post("/api/predict/tabular", json={"Brand": "Ford"})
    assert r.status_code == 422


@needs("image")
def test_image_prediction():
    r = client.post("/api/predict/image", files={"file": ("car.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    assert r.json()["price"] > 0


@needs("image")
def test_invalid_image_file():
    r = client.post("/api/predict/image", files={"file": ("car.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 422


@needs("image")
def test_image_too_small():
    r = client.post("/api/predict/image", files={"file": ("car.jpg", _jpeg((10, 10)), "image/jpeg")})
    assert r.status_code == 422


@needs("multimodal")
def test_multimodal_prediction():
    data = {k: str(v) for k, v in CAR.items()}
    r = client.post("/api/predict/multimodal", data=data, files={"file": ("car.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "multimodal"
