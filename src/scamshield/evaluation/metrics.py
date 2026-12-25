"""Metrics that stay honest under class imbalance, plus significance tools."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def binary_metrics(y_true, p_scam, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_scam, dtype=float)
    yhat = (p >= threshold).astype(int)
    out = {
        "n": int(len(y)),
        "scam_rate": float(y.mean()),
        "accuracy": accuracy_score(y, yhat),
        # The accuracy of always answering the larger class, shown beside accuracy.
        "majority_rate": float(max(y.mean(), 1 - y.mean())),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "macro_f1": f1_score(y, yhat, average="macro", zero_division=0),
        "scam_precision": precision_score(y, yhat, zero_division=0),
        "scam_recall": recall_score(y, yhat, zero_division=0),
        "scam_f1": f1_score(y, yhat, zero_division=0),
        "mcc": matthews_corrcoef(y, yhat) if len(set(yhat)) > 1 or len(set(y)) > 1 else 0.0,
    }
    if len(set(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, p)
        out["pr_auc"] = average_precision_score(y, p)
        out["ece"] = expected_calibration_error(y, p)
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


def multiclass_metrics(y_true, y_pred, labels) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    counts = {lab: int((y_true == lab).sum()) for lab in labels}
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "majority_rate": round(max(counts.values()) / max(len(y_true), 1), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class_f1": {lab: round(float(v), 4) for lab, v in zip(labels, per)},
        "support": counts,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": list(labels),
    }


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def _macro_f1_fast(y: np.ndarray, yhat: np.ndarray) -> float:
    tp = np.sum((y == 1) & (yhat == 1))
    fp = np.sum((y == 0) & (yhat == 1))
    fn = np.sum((y == 1) & (yhat == 0))
    tn = len(y) - tp - fp - fn
    f1_pos = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / max(2 * tn + fn + fp, 1)
    return (f1_pos + f1_neg) / 2


def bootstrap_ci(y, p, metric: str = "macro_f1", n: int = 1000, seed: int = 42, threshold: float = 0.5):
    """95% bootstrap interval of the binary macro-F1 on one test set."""
    if metric != "macro_f1":
        raise ValueError("only macro_f1 is supported")
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p) >= threshold).astype(int)
    rng = np.random.RandomState(seed)
    vals = [_macro_f1_fast(y[i], yhat[i]) for i in (rng.randint(0, len(y), len(y)) for _ in range(n))]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test: do two models make different errors on the same rows?"""
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    a_ok, b_ok = a == y, b == y
    n01 = int((a_ok & ~b_ok).sum())   # A right, B wrong
    n10 = int((~a_ok & b_ok).sum())   # A wrong, B right
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": round(float(p), 5)}


def risk_band_thresholds(y_val, p_val, high_precision: float, low_recall: float) -> tuple[float, float]:
    """Cut points chosen on the validation set only.

    high: the lowest threshold whose precision reaches `high_precision`.
    low : the highest threshold that still catches `low_recall` of scams.
    """
    y_val, p_val = np.asarray(y_val), np.asarray(p_val)
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    ok = np.where(prec[:-1] >= high_precision)[0]
    high = float(thr[ok[0]]) if len(ok) else 0.9
    ok_low = np.where(rec[:-1] >= low_recall)[0]
    low = float(thr[ok_low[-1]]) if len(ok_low) else 0.1
    # Keep the bands on the right side of the 0.5 decision threshold.
    high = float(np.clip(high, 0.6, 0.99))
    low = float(np.clip(low, 0.01, 0.4))
    return round(low, 4), round(high, 4)


def band_table(y, p, low: float, high: float) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for name, m in (("low", p < low), ("medium", (p >= low) & (p < high)), ("high", p >= high)):
        rows.append({"band": name, "share_of_messages": round(float(m.mean()), 4),
                     "scam_rate_in_band": round(float(y[m].mean()), 4) if m.any() else None,
                     "n": int(m.sum())})
    return rows
