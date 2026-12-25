"""Web app: a JSON API and a one-page interface.

Run from the project root:  python -m scamshield serve   (then open http://127.0.0.1:8000)
The app loads models/scamshield.joblib, the same model the report describes.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from scamshield.config import Config, RunLog
from scamshield.text.normalize import normalize
from scamshield.training import load_model

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="ScamShield BD", version="1.0.0",
              description="Detect scam, promotional and normal messages in Bangla, English and Banglish.")


class Message(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class Batch(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=500)


@lru_cache(maxsize=1)
def get_model():
    path = Config.load().path("models_dir") / "scamshield.joblib"
    if not path.exists():
        raise HTTPException(503, "Model not trained yet. Run: python -m scamshield train")
    return load_model(path)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    m = get_model()
    return {"status": "ok", "model": m.meta, "risk_bands": {"low": m.bands.low, "high": m.bands.high}}


@app.get("/stats")
def stats():
    """Test results for the web page, read from the run log so they match the report."""
    log = RunLog(Config.load().path("reports_dir") / "run_log.json").data
    if "test_evaluation" not in log:
        raise HTTPException(503, "No test results yet. Run: python -m scamshield all")
    te = log["test_evaluation"]
    baseline = next(k for k in te["baselines"] if k != "majority")
    attacks = {a["attack"]: {} for a in te["under_attack"]}
    for a in te["under_attack"]:
        attacks[a["attack"]]["model" if a["model"] == "shipped model" else "baseline"] = a["macro_f1"]
    clean = {"model": te["scam_vs_rest"]["macro_f1"], "baseline": te["baselines"][baseline]["macro_f1"]}
    return {
        "test": {k: te["scam_vs_rest"][k]
                 for k in ("n", "accuracy", "majority_rate", "scam_rate", "scam_recall", "scam_precision", "macro_f1")},
        "scores": {"clean": clean, **attacks},
        "bands": te["risk_bands"],
        "unseen": log.get("cross_source", {}).get("leave_one_source_out", []),
        "trained": log.get("environment", {}).get("timestamp_utc", ""),
    }


@app.post("/predict")
def predict(msg: Message):
    res = get_model().explain(msg.text)
    res["word_effects"] = sorted(res["word_effects"], key=lambda w: -abs(w["effect"]))[:12]
    res["normalized"] = normalize(msg.text)  # what the model reads, for the page's analysis log
    return res


@app.post("/predict_batch")
def predict_batch(batch: Batch):
    m = get_model()
    labels = m.predict3(batch.texts)
    probs = m.scam_proba(batch.texts)
    return [{"text": t, "label": str(lab), "scam_probability": round(float(p), 4), "risk_band": m.bands.band(p)}
            for t, lab, p in zip(batch.texts, labels, probs)]
