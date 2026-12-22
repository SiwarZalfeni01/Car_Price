"""FastAPI backend.

    uvicorn backend.main:app --reload --port 8000      (from the project root)

Docs: http://localhost:8000/docs
If frontend/dist exists (npm run build), the React app is served on /.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.routes.predict import router
from backend.services.predictor_service import get_predictor

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(_app):
    get_predictor()  # load the models once at start-up
    yield


app = FastAPI(lifespan=lifespan, title="Estimation du prix des voitures d'occasion", version="1.0.0",
              description="Trois modes : image, caractéristiques, multimodal (DVM-CAR, prix en GBP).")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["*"], allow_headers=["*"],
)
app.include_router(router)


dist = ROOT / "frontend" / "dist"
if dist.is_dir():
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        """Serve the React single-page app (client-side routes fall back to index.html)."""
        f = (dist / path).resolve()
        if path and f.is_file() and dist.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(dist / "index.html")
