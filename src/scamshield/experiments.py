"""Research experiments: signal audit, shortcut probe, cross-source transfer, attack robustness."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline as sk_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import Config, RunLog
from .evaluation.metrics import binary_metrics
from .text.attacks import ATTACKS, attack_all, random_attack
from .text.normalize import basic, normalize
from .training import fit

log = logging.getLogger(__name__)


def _char_lr(pre, seed):
    return sk_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, preprocessor=pre,
                                       sublinear_tf=True, max_features=50000),
                       LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))


def signal_audit(df: pd.DataFrame, cfg: Config) -> dict:
    """Gate: is the label learnable from the text at all? CV macro-F1 vs shuffled labels."""
    a = cfg["audit"]
    d = df[df["split"] != "test"].sample(min(a["sample_size"], int((df["split"] != "test").sum())),
                                         random_state=cfg["seed"])
    X, y = d["text"].tolist(), d["is_scam"].to_numpy()
    cv = StratifiedKFold(3, shuffle=True, random_state=cfg["seed"])
    score = lambda t: float(cross_val_score(_char_lr(normalize, cfg["seed"]), X, t, cv=cv,
                                            scoring="f1_macro").mean())
    rng = np.random.RandomState(cfg["seed"])
    real = score(y)
    null = [score(rng.permutation(y)) for _ in range(a["n_permutations"])]
    p = (1 + sum(s >= real for s in null)) / (len(null) + 1)
    return {"cv_macro_f1": round(real, 4), "shuffled_max": round(max(null), 4),
            "shuffled_mean": round(float(np.mean(null)), 4), "p_value": round(p, 4),
            # With k shuffles the smallest possible p is 1/(k+1); the gate also asks for a clear margin.
            "min_possible_p": round(1 / (len(null) + 1), 4),
            "passed": bool(real > max(null) + 0.05), "n": len(d)}


def source_probe(df: pd.DataFrame, cfg: Config) -> dict:
    """Shortcut check: how well can the text reveal which dataset it came from?

    If the source is easy to predict from masking artefacts, a scam model may
    learn the dataset instead of the scam. Compare raw text with normalized text.
    """
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    if train["source"].nunique() < 2:
        return {"skipped": "only one source"}
    out = {"majority_rate": round(float(val["source"].value_counts(normalize=True).max()), 4)}
    for name, pre in (("raw_text", basic), ("normalized_text", normalize)):
        clf = _char_lr(pre, cfg["seed"]).fit(train["text"].tolist(), train["source"])
        out[name + "_accuracy"] = round(float((clf.predict(val["text"].tolist()) == val["source"]).mean()), 4)
    return out


def cross_source(df: pd.DataFrame, cfg: Config, best: dict) -> dict:
    """Train on one source, test on each source (scam vs rest).

    The diagonal uses the source's own test split. Off-diagonal cells use the
    target source's test split, minus near-duplicate groups seen in training.
    Also "leave one source out": train on all others, test on the held-out one.
    """
    b = best["scam"]
    sources = sorted(df["source"].unique())
    matrix, loso = [], []
    for s_train in sources:
        tr = df[(df["source"] == s_train) & (df["split"] == "train")]
        if tr["is_scam"].nunique() < 2:
            continue
        pipe = fit("scam", tr, b["name"], b["params"], cfg, cfg["seed"])
        for s_test in sources:
            te = df[(df["source"] == s_test) & (df["split"] == "test") & ~df["group"].isin(tr["group"])]
            if te["is_scam"].nunique() < 2:
                continue
            m = binary_metrics(te["is_scam"], pipe.predict_proba(te["text"].tolist())[:, 1])
            matrix.append({"train_source": s_train, "test_source": s_test, "macro_f1": m["macro_f1"],
                           "scam_recall": m["scam_recall"], "n_test": m["n"]})
    for held in sources:
        tr = df[(df["source"] != held) & (df["split"] != "test")]
        te = df[(df["source"] == held) & (df["split"] == "test") & ~df["group"].isin(tr["group"])]
        if tr["is_scam"].nunique() < 2 or te["is_scam"].nunique() < 2:
            continue
        pipe = fit("scam", tr, b["name"], b["params"], cfg, cfg["seed"])
        m = binary_metrics(te["is_scam"], pipe.predict_proba(te["text"].tolist())[:, 1])
        loso.append({"held_out": held, "macro_f1": m["macro_f1"], "scam_recall": m["scam_recall"], "n_test": m["n"]})
    return {"matrix": matrix, "leave_one_source_out": loso}


def robustness(df: pd.DataFrame, cfg: Config, best: dict) -> dict:
    """Attack benchmark for three training recipes of the selected scam model.

    - no_normalization : raw lower-cased text (ablation)
    - normalization    : the default pipeline
    - normalization+adv: default pipeline + attacked copies of training rows
    """
    r = cfg["robustness"]
    b = best["scam"]
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    rng = np.random.RandomState(cfg["seed"])
    aug_idx = rng.rand(len(train)) < r["augment_fraction"]
    aug_texts = random_attack(train["text"][aug_idx].tolist(), r["attack_strength"], cfg["seed"])
    aug_y = train["is_scam"].to_numpy()[aug_idx]
    recipes = {
        "no_normalization": fit("scam", train, b["name"], b["params"], cfg, cfg["seed"], use_normalization=False),
        "normalization": fit("scam", train, b["name"], b["params"], cfg, cfg["seed"]),
        "normalization+adv": fit("scam", train, b["name"], b["params"], cfg, cfg["seed"],
                                 extra_texts=aug_texts, extra_y=aug_y),
    }
    y, clean = test["is_scam"].to_numpy(), test["text"].tolist()
    sets = {"clean": clean}
    sets.update({name: attack_all(clean, name, r["attack_strength"], cfg["seed"] + 1) for name in ATTACKS})
    rows = []
    for recipe, pipe in recipes.items():
        for attack, texts in sets.items():
            m = binary_metrics(y, pipe.predict_proba(texts)[:, 1])
            rows.append({"recipe": recipe, "attack": attack, "macro_f1": m["macro_f1"],
                         "scam_recall": m["scam_recall"]})
        log.info("robustness: %s done", recipe)
    return {"table": rows, "attack_strength": r["attack_strength"],
            "augmented_rows": int(aug_idx.sum())}


def run_experiments(cfg: Config, df: pd.DataFrame, best: dict, which: list[str]) -> dict:
    log_ = RunLog(cfg.path("reports_dir") / "run_log.json")
    if "audit" in which:
        log_.update("signal_audit", signal_audit(df, cfg))
        log_.update("source_probe", source_probe(df, cfg))
    if "crosssource" in which:
        log_.update("cross_source", cross_source(df, cfg, best))
    if "robustness" in which:
        log_.update("robustness", robustness(df, cfg, best))
    return log_.data
