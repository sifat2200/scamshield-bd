"""The ScamShield model: a two-stage classifier that learns from partial labels.

Stage 1 (scam vs rest) learns from every source.
Stage 2 (promotion vs normal) learns only from non-scam rows whose source
separates promotions from normal messages.

P(SCAM)  = p1
P(PROMO) = (1 - p1) * q
P(HAM)   = (1 - p1) * (1 - q)

A flat 3-class model could not use the Financial scams dataset's "ham" rows,
because they may hide promotions. The two-stage design uses all of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import LABELS3
from ..features.indicators import explain_indicators


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class RiskBands:
    low: float = 0.3
    high: float = 0.7

    def band(self, p: float) -> str:
        return "high" if p >= self.high else ("medium" if p >= self.low else "low")


@dataclass
class ScamShieldModel:
    stage1: object                      # fitted pipeline, classes [0, 1]
    stage2: object | None               # fitted pipeline, classes [0=HAM, 1=PROMO]
    bands: RiskBands = field(default_factory=RiskBands)
    threshold: float = 0.5
    meta: dict = field(default_factory=dict)

    def scam_proba(self, texts) -> np.ndarray:
        return self.stage1.predict_proba(list(texts))[:, 1]

    def predict_proba3(self, texts) -> np.ndarray:
        """Columns follow LABELS3 = [HAM, PROMO, SCAM]."""
        texts = list(texts)
        p1 = self.scam_proba(texts)
        q = self.stage2.predict_proba(texts)[:, 1] if self.stage2 is not None else np.zeros(len(texts))
        return np.column_stack([(1 - p1) * (1 - q), (1 - p1) * q, p1])

    def predict3(self, texts) -> np.ndarray:
        texts = list(texts)
        proba = self.predict_proba3(texts)
        p1 = proba[:, 2]
        rest = np.where(proba[:, 1] >= proba[:, 0], "PROMO", "HAM")
        return np.where(p1 >= self.threshold, "SCAM", rest)

    def explain(self, text: str, max_words: int = 60) -> dict:
        """Prediction with reasons: indicator matches and word contributions.

        Word contributions use occlusion: remove one word and measure how much the
        scam log-odds fall. Log-odds keep effects visible when the probability is
        close to 0 or 1. This works for any model in the pipeline.
        """
        proba = self.predict_proba3([text])[0]
        p_scam = float(proba[2])
        words = str(text).split()
        contrib: list[dict] = []
        if 1 < len(words) <= max_words:
            variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
            drops = _logit(p_scam) - _logit(self.scam_proba(variants))
            contrib = [{"word": w, "effect": round(float(d), 4)} for w, d in zip(words, drops)]
        label = "SCAM" if p_scam >= self.threshold else LABELS3[int(np.argmax(proba[:2]))]
        return {
            "label": label,
            "probabilities": {k: round(float(v), 4) for k, v in zip(LABELS3, proba)},
            "scam_probability": round(p_scam, 4),
            "risk_band": self.bands.band(p_scam),
            "reasons": explain_indicators(text),
            "word_effects": contrib,
        }
