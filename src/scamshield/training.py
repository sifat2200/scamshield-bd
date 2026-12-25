"""Model selection on validation, one final test evaluation, and the multi-seed study."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
import numpy as np
import pandas as pd

from . import LABELS3
from .config import Config, RunLog
from .data.loaders import load_extra
from .data.prepare import resplit
from .evaluation.metrics import (band_table, binary_metrics, bootstrap_ci, mcnemar, multiclass_metrics,
                                 risk_band_thresholds)
from .models.build import config_id, grid_configs, make_classifier, make_ensemble, make_features, make_pipeline
from .models.hierarchical import RiskBands, ScamShieldModel
from .text.attacks import attack_all, random_attack
from .text.normalize import normalize

log = logging.getLogger(__name__)
BASELINE = ("logreg", {"C": 4.0})
ALREADY_CALIBRATED = {"majority", "svm", "ridge", "passive_aggressive", "cnb", "mnb"}


def task_rows(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, np.ndarray]:
    if task == "scam":
        return df, df["is_scam"].to_numpy()
    if task == "promo":
        sub = df[df["label3"].isin(["PROMO", "HAM"])]
        return sub, (sub["label3"] == "PROMO").astype(int).to_numpy()
    raise ValueError(task)


def fit(task: str, df: pd.DataFrame, name: str, params: dict, cfg: Config, seed: int,
        use_normalization: bool = True, extra_texts=None, extra_y=None, augment: bool = False):
    sub, y = task_rows(df, task)
    X = sub["text"].tolist()
    if augment:
        extra_texts, extra_y = attacked_copies(X, y, cfg, seed)
    if extra_texts is not None:
        X, y = X + list(extra_texts), np.concatenate([y, extra_y])
    pipe = make_pipeline(name, params, cfg["features"], seed, use_normalization)
    if cfg.get("calibrate_final", False) and name not in ALREADY_CALIBRATED:
        # Sigmoid calibration (3-fold, training rows only) makes probabilities usable for risk bands.
        pipe.steps[-1] = ("clf", CalibratedClassifierCV(pipe.steps[-1][1], cv=3, method="sigmoid"))
    return pipe.fit(X, y)


def _score_rows(task, name, params, y_val, p_val, y_test, p_test, seconds):
    mv, mt = binary_metrics(y_val, p_val), binary_metrics(y_test, p_test)
    return {"task": task, "model": config_id(name, params), "name": name, "params": params,
            **{k: mv.get(k) for k in ("macro_f1", "scam_f1", "pr_auc", "roc_auc", "balanced_accuracy")},
            # Test scores are recorded for information only; selection uses validation.
            "test_macro_f1": mt["macro_f1"], "test_pr_auc": mt.get("pr_auc"),
            "fit_seconds": round(seconds, 1)}


def attacked_copies(texts: list[str], y: np.ndarray, cfg: Config, seed: int):
    """Adversarial training data: attacked copies of a random share of the training rows.

    Each chosen row gets one attack (Banglish transliteration, look-alike letters,
    leetspeak, invisible characters, ...). Used on training rows only.
    """
    r = cfg["robustness"]
    rng = np.random.RandomState(seed)
    idx = np.where(rng.rand(len(texts)) < r["augment_fraction"])[0]
    attacked = random_attack([texts[i] for i in idx], r["attack_strength"], seed)
    return attacked, np.asarray(y)[idx]


def use_adversarial(cfg: Config) -> bool:
    return bool(cfg.get("adversarial_training", False))


def select_models(df: pd.DataFrame, cfg: Config) -> dict:
    """Train every model in the grid and pick the best on the validation split.

    Features are fitted once per task on the training split and shared by all
    classifier heads, which makes a large grid affordable. After the single
    models, a soft-voting ensemble of the best configuration of the top three
    model families is added. The winner is the row with the highest validation
    macro-F1 (ties: higher PR-AUC). Test scores are stored beside each row for
    reporting, never for choosing.
    """
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    results, best, confirmations = [], {}, []
    seed = cfg["seed"]
    for task in ("scam", "promo"):
        tr, ytr = task_rows(train, task)
        va, yv = task_rows(val, task)
        te, yt = task_rows(test, task)
        if tr.empty or len(set(ytr)) < 2 or len(set(yv)) < 2:
            log.warning("Task %s has too few classes, skipped", task)
            continue
        t0 = time.time()
        feats = make_features(cfg["features"]).fit(tr["text"].tolist())
        Xtr, Xva, Xte = (feats.transform(d["text"].tolist()) for d in (tr, va, te))
        log.info("[%s] features: %d columns in %.0fs", task, Xtr.shape[1], time.time() - t0)
        rows = []
        for name, params in [("majority", {})] + grid_configs(cfg["grid"]):
            t0 = time.time()
            try:
                head = make_classifier(name, params, seed).fit(Xtr, ytr)
            except Exception as e:  # one failing model must not stop the grid
                log.warning("[%s] %s failed: %s", task, config_id(name, params), e)
                continue
            rows.append(_score_rows(task, name, params, yv, head.predict_proba(Xva)[:, 1],
                                    yt, head.predict_proba(Xte)[:, 1], time.time() - t0))
            log.info("[%s] %-34s val macro-F1 %.4f  (%.0fs)", task, rows[-1]["model"], rows[-1]["macro_f1"],
                     rows[-1]["fit_seconds"])
        # Ensemble of the best configuration of the three strongest families.
        fam_best: dict[str, dict] = {}
        for r in sorted(rows, key=lambda r: (r["macro_f1"], r.get("pr_auc") or 0), reverse=True):
            if r["name"] != "majority" and r["name"] not in fam_best:
                fam_best[r["name"]] = r
        members = [{"name": r["name"], "params": r["params"], "model": r["model"]} for r in list(fam_best.values())[:3]]
        if len(members) >= 2:
            t0 = time.time()
            ens = make_ensemble([(m["name"], m["params"]) for m in members], seed).fit(Xtr, ytr)
            rows.append(_score_rows(task, "ensemble", {"members": members}, yv, ens.predict_proba(Xva)[:, 1],
                                    yt, ens.predict_proba(Xte)[:, 1], time.time() - t0))
            log.info("[%s] %-34s val macro-F1 %.4f", task, rows[-1]["model"], rows[-1]["macro_f1"])
        rows.sort(key=lambda r: (r["macro_f1"], r.get("pr_auc") or 0), reverse=True)
        for rank, r in enumerate(rows, 1):
            r["rank"] = rank
        results += rows
        top = [r for r in rows if r["name"] != "majority"][:cfg.get("confirm_top_k", 5)]
        confirm = confirm_on_seeds(df, cfg, task, top)
        confirmations += confirm
        winner = confirm[0]
        best[task] = {"name": winner["name"], "params": winner["params"], "model": winner["model"]}
    return {"best": best, "table": results, "seed_confirmation": confirmations}


def confirm_on_seeds(df: pd.DataFrame, cfg: Config, task: str, candidates: list[dict]) -> list[dict]:
    """Re-score the top validation candidates on validation splits from several seeds.

    Differences of a few thousandths on one validation split are within noise.
    The winner is the candidate with the best mean validation macro-F1 over all
    seeds. The test split of each seed is not looked at.
    """
    scores = {c["model"]: [c["macro_f1"]] for c in candidates}
    for seed in [s for s in cfg["seeds"] if s != cfg["seed"]]:
        d = resplit(df, cfg, seed)
        tr, ytr = task_rows(d[d["split"] == "train"], task)
        va, yv = task_rows(d[d["split"] == "val"], task)
        feats = make_features(cfg["features"]).fit(tr["text"].tolist())
        Xtr, Xva = feats.transform(tr["text"].tolist()), feats.transform(va["text"].tolist())
        for c in candidates:
            head = (make_ensemble([(m["name"], m["params"]) for m in c["params"]["members"]], seed)
                    if c["name"] == "ensemble" else make_classifier(c["name"], c["params"], seed))
            head.fit(Xtr, ytr)
            scores[c["model"]].append(binary_metrics(yv, head.predict_proba(Xva)[:, 1])["macro_f1"])
        log.info("[%s] seed %s confirmation done", task, seed)
    out = []
    for c in candidates:
        v = np.array(scores[c["model"]])
        out.append({"task": task, "model": c["model"], "name": c["name"], "params": c["params"],
                    "val_macro_f1_mean": round(float(v.mean()), 4), "val_macro_f1_std": round(float(v.std(ddof=1)), 4)
                    if len(v) > 1 else 0.0, "n_seeds": len(v), "per_seed": [round(float(x), 4) for x in v]})
    out.sort(key=lambda r: r["val_macro_f1_mean"], reverse=True)
    for rank, r in enumerate(out, 1):
        r["rank"] = rank
    return out


def add_extra_rows(train: pd.DataFrame, df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, int]:
    """Training rows plus the hand-written ones, minus any that repeat a val or test message."""
    extra = load_extra(cfg)
    held_out = set(df.loc[df["split"] != "train", "text"].map(normalize))
    extra = extra[~extra["text"].map(normalize).isin(held_out)]
    if extra.empty:
        return train, 0
    return pd.concat([train, extra], ignore_index=True), len(extra)


def build_model(df: pd.DataFrame, cfg: Config, best: dict, seed: int) -> ScamShieldModel:
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    b1 = best["scam"]
    adv = use_adversarial(cfg)
    train, n_extra = add_extra_rows(train, df, cfg)
    stage1 = fit("scam", train, b1["name"], b1["params"], cfg, seed, augment=adv)
    stage2 = None
    if "promo" in best:
        b2 = best["promo"]
        stage2 = fit("promo", train, b2["name"], b2["params"], cfg, seed, augment=adv)
    p_val = stage1.predict_proba(val["text"].tolist())[:, 1]
    rb = cfg["risk_bands"]
    low, high = risk_band_thresholds(val["is_scam"], p_val, rb["high_precision"], rb["low_recall"])
    return ScamShieldModel(stage1=stage1, stage2=stage2, bands=RiskBands(low, high),
                           meta={"stage1": b1["model"], "stage2": best.get("promo", {}).get("model"),
                                 "seed": seed, "adversarial_training": adv,
                                 "extra_train_rows": n_extra,
                                 "trained_on": "train split" + (f" + {n_extra} hand-written rows" if n_extra else "")
                                               + (" + attacked copies" if adv else "")})


def evaluate_on_test(model: ScamShieldModel, df: pd.DataFrame, cfg: Config) -> dict:
    """The single test-set evaluation of the selected model, with comparisons."""
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    texts, y = test["text"].tolist(), test["is_scam"].to_numpy()
    p = model.scam_proba(texts)
    out: dict = {"scam_vs_rest": binary_metrics(y, p, model.threshold)}
    out["scam_vs_rest"]["macro_f1_ci95"] = bootstrap_ci(y, p, "macro_f1", seed=cfg["seed"])

    # Baselines on the same test rows.
    maj = fit("scam", train, "majority", {}, cfg, cfg["seed"])
    base = fit("scam", train, *BASELINE, cfg, cfg["seed"])
    p_base = base.predict_proba(texts)[:, 1]
    out["baselines"] = {"majority": binary_metrics(y, maj.predict_proba(texts)[:, 1]),
                        config_id(*BASELINE): binary_metrics(y, p_base)}
    out["mcnemar_vs_baseline"] = mcnemar(y, (p >= 0.5).astype(int), (p_base >= 0.5).astype(int))

    # Breakdowns.
    out["by_source"] = {s: binary_metrics(y[m], p[m]) for s in test["source"].unique()
                        if (m := (test["source"] == s).to_numpy()).sum() > 0}
    out["by_script"] = {s: binary_metrics(y[m], p[m]) for s in test["script"].unique()
                        if (m := (test["script"] == s).to_numpy()).sum() >= 20}

    # Three classes where the label is known: two-stage model against a flat model.
    t3 = test[test["label3"] != ""]
    if not t3.empty and model.stage2 is not None:
        pred_h = model.predict3(t3["text"].tolist())
        out["three_class"] = multiclass_metrics(t3["label3"], pred_h, LABELS3)
        tr3 = train[train["label3"] != ""]
        flat = make_pipeline(*BASELINE, cfg["features"], cfg["seed"]).fit(tr3["text"].tolist(), tr3["label3"])
        pred_f = flat.predict(t3["text"].tolist())
        out["three_class_flat_baseline"] = multiclass_metrics(t3["label3"], pred_f, LABELS3)
        out["mcnemar_two_stage_vs_flat"] = mcnemar(t3["label3"].to_numpy(), pred_h, pred_f)

    # The shipped model and the plain baseline on attacked versions of the same test rows.
    r = cfg["robustness"]
    under_attack = []
    for attack in ("banglish", "combined"):
        attacked = attack_all(texts, attack, r["attack_strength"], cfg["seed"] + 1)
        for label, pa in (("shipped model", model.scam_proba(attacked)),
                          (config_id(*BASELINE), base.predict_proba(attacked)[:, 1])):
            m = binary_metrics(y, pa)
            under_attack.append({"attack": attack, "model": label, "macro_f1": m["macro_f1"],
                                 "scam_recall": m["scam_recall"], "scam_precision": m["scam_precision"]})
    out["under_attack"] = under_attack
    if model.stage2 is not None and not t3.empty:
        bl = attack_all(t3["text"].tolist(), "banglish", r["attack_strength"], cfg["seed"] + 1)
        out["three_class_banglish"] = multiclass_metrics(t3["label3"], model.predict3(bl), LABELS3)

    out["risk_bands"] = {"low": model.bands.low, "high": model.bands.high,
                         "table": band_table(y, p, model.bands.low, model.bands.high)}
    return out


def multi_seed_study(df: pd.DataFrame, cfg: Config, best: dict) -> dict:
    """Re-split with several seeds; report mean +- std of the chosen model and the baseline."""
    rows = []
    for seed in cfg["seeds"]:
        d = resplit(df, cfg, seed)
        train, test = d[d["split"] == "train"], d[d["split"] == "test"]
        y = test["is_scam"].to_numpy()
        b1 = best["scam"]
        for label, (name, params) in (("selected", (b1["name"], b1["params"])), ("baseline", BASELINE)):
            shipped = label == "selected"      # same recipe as the shipped model
            rows_in = add_extra_rows(train, d, cfg)[0] if shipped else train
            pipe = fit("scam", rows_in, name, params, cfg, seed, augment=use_adversarial(cfg) and shipped)
            m = binary_metrics(y, pipe.predict_proba(test["text"].tolist())[:, 1])
            rows.append({"seed": seed, "model": label, **{k: m.get(k) for k in
                                                          ("macro_f1", "scam_f1", "scam_recall", "pr_auc")}})
        log.info("seed %s done", seed)
    tab = pd.DataFrame(rows)
    summary = tab.groupby("model")[["macro_f1", "scam_f1", "scam_recall", "pr_auc"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return {"per_seed": rows, "summary": summary.round(4).reset_index().to_dict("records")}


def save_model(model: ScamShieldModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_model(path: Path) -> ScamShieldModel:
    return joblib.load(path)


def run_training(cfg: Config, df: pd.DataFrame, run_seeds: bool = True) -> dict:
    log_ = RunLog(cfg.path("reports_dir") / "run_log.json")
    sel = select_models(df, cfg)
    pd.DataFrame(sel["table"]).drop(columns=["params"]).to_csv(
        cfg.path("reports_dir") / "model_selection.csv", index=False)
    pd.DataFrame(sel["seed_confirmation"]).drop(columns=["params"]).to_csv(
        cfg.path("reports_dir") / "model_selection_seeds.csv", index=False)
    log_.update("model_selection", sel)
    model = build_model(df, cfg, sel["best"], cfg["seed"])
    save_model(model, cfg.path("models_dir") / "scamshield.joblib")
    test = evaluate_on_test(model, df, cfg)
    log_.update("test_evaluation", {"model": model.meta, **test})
    if run_seeds:
        log_.update("multi_seed", multi_seed_study(df, cfg, sel["best"]))
    return log_.data
