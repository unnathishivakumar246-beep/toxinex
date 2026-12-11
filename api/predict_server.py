"""FastAPI server exposing POST /predict for ToxiNex Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference.model_bridge import MODEL_KEYS, TARGETS, ToxiNexModelBundle

app = FastAPI(title="ToxiNex GNN & Random Forest Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BUNDLE = ToxiNexModelBundle(checkpoints_dir=Path("checkpoints"), seed=42)


class PredictRequest(BaseModel):
    smiles: str = Field(..., min_length=1)
    model: str = Field(default="GINEConv")
    target: str = Field(default="NR-AR")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "targets": TARGETS, "models": MODEL_KEYS}


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    try:
        return BUNDLE.predict(smiles=req.smiles, model_name=req.model, target=req.target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc