"""Build the static website: a compact model that runs inside the browser.

GitHub Pages serves files only, so it cannot run Python or the full model. This
trains a small linear model with the same preprocessing, features, adversarial
copies and hand-written rows, measures it on the same test rows, and writes
everything the page needs into docs/.
"""
from __future__ import annotations

import json
import logging
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import Config, RunLog
from .evaluation.metrics import binary_metrics, risk_band_thresholds
from .features import indicators as ind
from .models.build import WORD_PATTERN, make_features
from .models.hierarchical import RiskBands, ScamShieldModel
from .text import normalize as nz
from .text.attacks import attack_all
from .training import add_extra_rows, attacked_copies, evaluate_on_test, task_rows

log = logging.getLogger(__name__)
# (character features, word features), smallest first: visitors download these.
SIZES = [(15000, 5000), (60000, 20000), (120000, 40000)]
# Both are linear, so the browser only needs one weight per feature.
HEADS = [("logreg", 1.0), ("logreg", 4.0), ("logreg", 16.0), ("svm", 0.25), ("svm", 1.0)]
TOLERANCE = 0.004  # a bigger download must win by more than this on validation


def web_stats(data: dict) -> dict:
    """The test numbers the web page shows, taken from a run log."""
    te = data["test_evaluation"]
    baseline = next(k for k in te["baselines"] if k != "majority")
    attacks: dict = {a["attack"]: {} for a in te["under_attack"]}
    for a in te["under_attack"]:
        attacks[a["attack"]]["model" if a["model"] == "shipped model" else "baseline"] = a["macro_f1"]
    clean = {"model": te["scam_vs_rest"]["macro_f1"], "baseline": te["baselines"][baseline]["macro_f1"]}
    return {
        "test": {k: te["scam_vs_rest"][k]
                 for k in ("n", "accuracy", "majority_rate", "scam_rate", "scam_recall", "scam_precision", "macro_f1")},
        "scores": {"clean": clean, **attacks},
        "bands": te["risk_bands"],
        "unseen": data.get("cross_source", {}).get("leave_one_source_out", []),
        "trained": data.get("environment", {}).get("timestamp_utc", ""),
    }


# ---------- training ----------
def linear_head(kind: str, c: float, seed: int) -> CalibratedClassifierCV:
    head = (LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=seed) if kind == "logreg"
            else LinearSVC(C=c, class_weight="balanced", random_state=seed))
    # ensemble=False keeps one weight vector, so the model stays small enough to download.
    return CalibratedClassifierCV(head, cv=3, method="sigmoid", ensemble=False)


def feature_config(cfg: Config, size: tuple[int, int]) -> dict:
    return {**cfg["features"], "max_char_features": size[0], "max_word_features": size[1]}


def validation_views(sub: pd.DataFrame, cfg: Config) -> list[list[str]]:
    """The validation messages as written, in Banglish, and with every trick applied.

    The website meets messages as people type them, so the choice of its model
    looks at disguised text as well as clean text.
    """
    texts = sub["text"].tolist()
    strength, seed = cfg["robustness"]["attack_strength"], cfg["seed"] + 2
    return [texts] + [attack_all(texts, name, strength, seed) for name in ("banglish", "combined")]


def best_head(task: str, train: pd.DataFrame, val: pd.DataFrame, size, cfg: Config) -> tuple[float, str, Pipeline]:
    """(validation score, head name, fitted pipeline) of the best head for one feature size."""
    sub, y = task_rows(train, task)
    texts = sub["text"].tolist()
    extra_texts, extra_y = attacked_copies(texts, y, cfg, cfg["seed"])
    texts, y = texts + extra_texts, np.concatenate([y, extra_y])
    features = make_features(feature_config(cfg, size)).fit(texts)
    X = features.transform(texts)
    val_sub, val_y = task_rows(val, task)
    views = [features.transform(v) for v in validation_views(val_sub, cfg)]
    tried = []
    for kind, c in HEADS:
        clf = linear_head(kind, c, cfg["seed"]).fit(X, y)
        score = float(np.mean([binary_metrics(val_y, clf.predict_proba(v)[:, 1])["macro_f1"] for v in views]))
        log.info("[site %s] size %s %s(C=%s) val macro-F1 %.4f", task, size, kind, c, score)
        tried.append((score, f"{kind}(C={c})", Pipeline([("features", features), ("clf", clf)])))
    return max(tried, key=lambda t: t[0])


def train_compact(df: pd.DataFrame, cfg: Config) -> ScamShieldModel:
    """Choose features and classifier on validation, as the full pipeline does."""
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    train, n_extra = add_extra_rows(train, df, cfg)
    by_size = {size: best_head("scam", train, val, size, cfg) for size in SIZES}
    top = max(score for score, _, _ in by_size.values())
    size = next(s for s in SIZES if by_size[s][0] >= top - TOLERANCE)
    _, name1, stage1 = by_size[size]
    _, name2, stage2 = best_head("promo", train, val, size, cfg)
    rb = cfg["risk_bands"]
    low, high = risk_band_thresholds(val["is_scam"], stage1.predict_proba(val["text"].tolist())[:, 1],
                                     rb["high_precision"], rb["low_recall"])
    return ScamShieldModel(stage1=stage1, stage2=stage2, bands=RiskBands(low, high),
                           meta={"stage1": name1, "stage2": name2, "features": list(size),
                                 "extra_train_rows": n_extra})


def leave_one_source_out(df: pd.DataFrame, cfg: Config, model: ScamShieldModel) -> list[dict]:
    """Same test as experiments.cross_source, for the website's recipe."""
    head = model.stage1.named_steps["clf"].estimator
    rows = []
    for held in sorted(df["source"].unique()):
        tr = df[(df["source"] != held) & (df["split"] != "test")]
        te = df[(df["source"] == held) & (df["split"] == "test") & ~df["group"].isin(tr["group"])]
        if tr["is_scam"].nunique() < 2 or te["is_scam"].nunique() < 2:
            continue
        sub, y = task_rows(tr, "scam")
        clf = CalibratedClassifierCV(clone(head), cv=3, method="sigmoid", ensemble=False)
        features = make_features(feature_config(cfg, tuple(model.meta["features"])))
        pipe = Pipeline([("features", features), ("clf", clf)]).fit(sub["text"].tolist(), y)
        m = binary_metrics(te["is_scam"], pipe.predict_proba(te["text"].tolist())[:, 1])
        rows.append({"held_out": held, "macro_f1": m["macro_f1"], "scam_recall": m["scam_recall"], "n_test": m["n"]})
    return rows


# ---------- export ----------
def to_js(pattern: str) -> str:
    """A Python (Unicode) regex as the source of a JavaScript RegExp with the "u" flag.

    Python's \\w, \\d and \\b know every script; JavaScript's know ASCII only.
    """
    word, digit = r"\p{L}\p{N}_", r"\p{Nd}"
    boundary = f"(?:(?<=[{word}])(?![{word}])|(?<![{word}])(?=[{word}]))"
    out, in_class, i = [], False, 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\":
            code = pattern[i + 1]
            if code == "w":
                out.append(word if in_class else f"[{word}]")
            elif code == "d":
                out.append(digit)
            elif code == "b" and not in_class:
                out.append(boundary)
            else:
                out.append(ch + code)
            i += 2
            continue
        if ch == "[" and not in_class:
            in_class = True
        elif ch == "]" and in_class:
            in_class = False
        out.append(ch)
        i += 1
    return "".join(out)


def _sig(a: np.ndarray) -> list[float]:
    return [float(f"{v:.6g}") for v in a]


def export_stage(pipe: Pipeline) -> dict:
    features = dict(pipe.named_steps["features"].transformer_list)
    calibrated = pipe.named_steps["clf"].calibrated_classifiers_[0]
    linear, sig = calibrated.estimator, calibrated.calibrators[0]
    coef, at, out = linear.coef_[0], 0, {}
    for name in ("char", "word"):
        vec = features[name]
        terms = [None] * len(vec.vocabulary_)
        for term, j in vec.vocabulary_.items():
            terms[j] = term
        out[name] = {"ngram": list(vec.ngram_range), "terms": terms, "idf": _sig(vec.idf_),
                     "coef": _sig(coef[at:at + len(terms)])}
        at += len(terms)
    out["ind"] = {"max": _sig(features["ind"].max_), "coef": _sig(coef[at:])}
    out.update(intercept=float(linear.intercept_[0]), a=float(sig.a_), b=float(sig.b_))
    return out


def export_model(model: ScamShieldModel, stats: dict) -> dict:
    char = lambda code: chr(code)
    return {
        "normalize": {
            "invisible": nz._INVISIBLE_RE.pattern,
            "translate": {char(k): v for k, v in nz._TRANSLATE.items()},
            "leet": {char(k): v for k, v in nz._LEET.items()},
            "leet_token": to_js(nz._LEET_TOKEN_RE.pattern),
            "url": to_js(nz.URL_RE.pattern), "email": to_js(nz.EMAIL_RE.pattern),
            "phone": to_js(nz.PHONE_RE.pattern), "masked": to_js(nz.MASKED_RE.pattern),
            "number": to_js(nz.NUMBER_RE.pattern), "spaced": to_js(nz.SPACED_RE.pattern),
            "repeat": to_js(nz.REPEAT_RE.pattern), "space": to_js(nz.SPACE_RE.pattern),
            "word_token": to_js(WORD_PATTERN),
        },
        "indicators": [{"name": name, "pattern": to_js(rx.pattern), "explanation": text}
                       for name, (rx, text) in ind.INDICATORS.items()],
        "greeting": to_js(ind._GREETING.pattern),
        "link_explanation": ind.LINK_EXPLANATION,
        "phone_explanation": ind.PHONE_EXPLANATION,
        "stages": {"scam": export_stage(model.stage1), "promo": export_stage(model.stage2)},
        "bands": {"low": model.bands.low, "high": model.bands.high},
        "threshold": model.threshold,
        "stats": stats,
    }


def page_html(source: str) -> str:
    """The server's page, with the browser engine loaded before its script."""
    marker = '<script>\n"use strict";'
    if source.count(marker) != 1:
        raise ValueError("index.html: cannot find the main script")
    return source.replace(marker, '<script src="engine.js"></script>\n' + marker)


def build_site(cfg: Config, df: pd.DataFrame) -> dict:
    model = train_compact(df, cfg)
    test = evaluate_on_test(model, df, cfg)
    record = {"model": model.meta, "test_evaluation": test,
              "cross_source": {"leave_one_source_out": leave_one_source_out(df, cfg, model)},
              "environment": RunLog(cfg.path("reports_dir") / "run_log.json").data.get("environment", {})}

    docs, static = cfg.root / "docs", cfg.root / "app" / "static"
    docs.mkdir(exist_ok=True)
    payload = json.dumps(export_model(model, web_stats(record)), ensure_ascii=False, separators=(",", ":"))
    (docs / "model.json").write_text(payload, encoding="utf-8", newline="\n")
    (docs / "index.html").write_text(page_html((static / "index.html").read_text(encoding="utf-8")),
                                     encoding="utf-8", newline="\n")
    shutil.copyfile(static / "engine.js", docs / "engine.js")
    (docs / ".nojekyll").write_text("", encoding="utf-8")
    (cfg.path("reports_dir") / "site_model.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    path = cfg.path("models_dir") / "scamshield_browser.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    record["model_json_bytes"] = len(payload.encode("utf-8"))
    return record
