"""Model pipelines: character + word TF-IDF + risk indicators -> linear classifier.

Normalization lives inside the pipeline, so training, evaluation, the attack
benchmark and the app all apply exactly the same preprocessing.
"""
from __future__ import annotations

import itertools

import numpy as np

from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ..features.indicators import IndicatorFeatures
from ..text.normalize import basic, normalize

# Bangla vowel signs are not "word" characters for Python's \w, so the default
# token pattern would cut Bangla words apart. This pattern keeps them whole.
WORD_PATTERN = "[\\w" + chr(0x0980) + "-" + chr(0x09FF) + "]+"


def make_features(feat_cfg: dict, use_normalization: bool = True) -> FeatureUnion:
    pre = normalize if use_normalization else basic
    return FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(feat_cfg["char_ngram"]),
                                 preprocessor=pre, min_df=feat_cfg["min_df"], sublinear_tf=True,
                                 max_features=feat_cfg["max_char_features"], dtype=np.float32)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=tuple(feat_cfg["word_ngram"]),
                                 preprocessor=pre, token_pattern=WORD_PATTERN, min_df=feat_cfg["min_df"],
                                 sublinear_tf=True, max_features=feat_cfg["max_word_features"],
                                 dtype=np.float32)),
        ("ind", IndicatorFeatures(deobfuscate=use_normalization)),
    ])


def make_classifier(name: str, params: dict, seed: int):
    """A classifier head that takes the sparse TF-IDF + indicator matrix as input."""
    p = params
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(C=p.get("C", 4.0), max_iter=3000, class_weight="balanced", random_state=seed)
    if name == "svm":
        # Calibration turns SVM margins into probabilities for the risk bands.
        return CalibratedClassifierCV(LinearSVC(C=p.get("C", 0.5), class_weight="balanced", random_state=seed),
                                      cv=3, method="sigmoid")
    if name == "sgd":
        return SGDClassifier(loss="modified_huber", alpha=p.get("alpha", 1e-5), class_weight="balanced",
                             max_iter=50, tol=1e-4, random_state=seed)
    if name == "ridge":
        return CalibratedClassifierCV(RidgeClassifier(alpha=p.get("alpha", 1.0), class_weight="balanced"),
                                      cv=3, method="sigmoid")
    if name == "passive_aggressive":
        return CalibratedClassifierCV(PassiveAggressiveClassifier(C=p.get("C", 0.1), class_weight="balanced",
                                                                  random_state=seed, max_iter=50), cv=3, method="sigmoid")
    if name == "cnb":
        # Naive Bayes probabilities are extreme; calibration makes them usable.
        return CalibratedClassifierCV(ComplementNB(alpha=p.get("alpha", 0.3)), cv=3, method="sigmoid")
    if name == "mnb":
        return CalibratedClassifierCV(MultinomialNB(alpha=p.get("alpha", 0.1)), cv=3, method="sigmoid")
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=p.get("k", 15), metric="cosine", weights="distance",
                                    algorithm="brute")
    if name == "random_forest":
        # Trees on 300k sparse columns are slow; keep the most informative ones.
        return Pipeline([("select", SelectKBest(chi2, k=p.get("k_features", 20000))),
                         ("clf", RandomForestClassifier(n_estimators=p.get("n_estimators", 300),
                                                        class_weight="balanced_subsample", n_jobs=-1,
                                                        random_state=seed))])
    if name == "extra_trees":
        return Pipeline([("select", SelectKBest(chi2, k=p.get("k_features", 20000))),
                         ("clf", ExtraTreesClassifier(n_estimators=p.get("n_estimators", 300),
                                                      class_weight="balanced_subsample", n_jobs=-1,
                                                      random_state=seed))])
    if name == "hist_gboost":
        # Gradient boosting needs dense input: chi2 selection, then a 256-dim SVD.
        return Pipeline([("select", SelectKBest(chi2, k=p.get("k_features", 30000))),
                         ("svd", TruncatedSVD(n_components=p.get("svd", 256), random_state=seed)),
                         ("clf", HistGradientBoostingClassifier(max_iter=p.get("max_iter", 300),
                                                                learning_rate=p.get("lr", 0.1),
                                                                class_weight="balanced", random_state=seed))])
    if name == "mlp":
        return Pipeline([("select", SelectKBest(chi2, k=p.get("k_features", 30000))),
                         ("svd", TruncatedSVD(n_components=p.get("svd", 256), random_state=seed)),
                         ("scale", StandardScaler()),
                         ("clf", MLPClassifier(hidden_layer_sizes=tuple(p.get("hidden", [256])), alpha=1e-3,
                                               early_stopping=True, max_iter=200, random_state=seed))])
    raise ValueError(f"Unknown classifier {name}")


def make_ensemble(members: list[tuple[str, dict]], seed: int):
    """Soft vote over the best configuration of several model families."""
    return VotingClassifier([(f"m{i}_{n}", make_classifier(n, p, seed)) for i, (n, p) in enumerate(members)],
                            voting="soft")


def make_pipeline(name: str, params: dict, feat_cfg: dict, seed: int = 42,
                  use_normalization: bool = True) -> Pipeline:
    head = (make_ensemble([(m["name"], m["params"]) for m in params["members"]], seed)
            if name == "ensemble" else make_classifier(name, params, seed))
    return Pipeline([("features", make_features(feat_cfg, use_normalization)), ("clf", head)])


def grid_configs(grid: dict) -> list[tuple[str, dict]]:
    """Expand {'logreg': {'C': [1, 4]}} into [('logreg', {'C': 1}), ('logreg', {'C': 4})]."""
    out: list[tuple[str, dict]] = []
    for name, space in grid.items():
        keys = list(space)
        for values in itertools.product(*(space[k] for k in keys)):
            out.append((name, dict(zip(keys, values))))
    return out


def config_id(name: str, params: dict) -> str:
    if name == "ensemble":
        return "ensemble(" + "+".join(m["model"] for m in params["members"]) + ")"
    return name + ("(" + ",".join(f"{k}={v}" for k, v in params.items()) + ")" if params else "")
