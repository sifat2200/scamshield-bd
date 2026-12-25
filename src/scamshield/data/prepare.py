"""Cleaning, duplicate handling, near-duplicate groups and leakage-safe splits."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors

from ..text.normalize import deobfuscate, normalize, script_tag

log = logging.getLogger(__name__)


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact copies; keep template variants for grouping.

    - Exact copies (same text after deobfuscation, before masking) count once,
      preferring a row with a known 3-class label (a promotion copied into a
      scam/ham-only source keeps its PROMO label).
    - Texts that become identical only after masking numbers, links and phones
      ("received Tk 500" / "received Tk 750") are real, different messages from
      one template. They stay, and near_duplicate_groups() keeps each template
      inside one split.
    - If masked-identical texts disagree on scam vs not-scam, all are removed.
    - If known 3-class labels of exact copies disagree (HAM vs PROMO), the kept
      row's 3-class label is cleared, so it only trains the scam stage.
    """
    df = df.copy()
    df["norm"] = df["text"].map(normalize)
    df = df[df["norm"].str.len() > 0]
    df["exact"] = df["text"].map(deobfuscate)
    n0 = len(df)
    scam_per_text = df.groupby("norm")["is_scam"].nunique()
    conflict = set(scam_per_text[scam_per_text > 1].index)
    n_conflict_rows = int(df["norm"].isin(conflict).sum())
    df = df[~df["norm"].isin(conflict)]
    known = df[df["label3"] != ""].groupby("exact")["label3"].nunique()
    ambiguous3 = set(known[known > 1].index)
    df = df.assign(_has3=(df["label3"] != "").astype(int))
    dup_by_source = df[df.duplicated("exact", keep=False)].groupby("source").size().to_dict()
    df = df.sort_values("_has3", ascending=False, kind="stable").drop_duplicates(subset=["exact"], keep="first")
    df = df.sort_index().drop(columns="_has3")
    df.loc[df["exact"].isin(ambiguous3), "label3"] = ""
    stats = {"rows_before": n0, "scam_conflict_texts": len(conflict),
             "conflicting_rows_removed": n_conflict_rows, "ham_promo_ambiguous_texts": len(ambiguous3),
             "rows_in_exact_copy_sets_by_source": dup_by_source,
             "duplicate_rows_removed": n0 - n_conflict_rows - len(df), "rows_after": len(df),
             "template_variants_kept": int(df.duplicated("norm").sum())}
    return df.drop(columns="exact").reset_index(drop=True), stats


def cap_templates(df: pd.DataFrame, max_per_template: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Keep at most `max_per_template` messages per masked template.

    Some datasets hold thousands of copies of one notification that differ only
    in numbers (BTTC has one balance-deduction template more than 2,000 times).
    Left in, such a template dominates its class and makes scores look better
    than they are on new messages.
    """
    if not max_per_template:
        return df, {"max_per_template": None, "rows_removed": 0}
    sizes = df["norm"].value_counts()
    keep = (df.sample(frac=1.0, random_state=seed).groupby("norm", sort=False).head(max_per_template).index)
    out = df.loc[sorted(keep)].reset_index(drop=True)
    big = sizes[sizes > max_per_template]
    return out, {"max_per_template": max_per_template, "templates_capped": int(big.size),
                 "rows_removed": int(len(df) - len(out)),
                 "largest_templates": {t[:80]: int(n) for t, n in big.head(5).items()}}


def near_duplicate_groups(texts: list[str], threshold: float = 0.9) -> np.ndarray:
    """Group ids: texts with char n-gram cosine >= threshold end up in one group.

    Template messages ("Your OTP is 1234", "Your OTP is 9876") are near-copies;
    if one copy is in training and another in test, the test score is inflated.
    """
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    X = vec.fit_transform(texts)
    nn = NearestNeighbors(radius=1.0 - threshold, metric="cosine", algorithm="brute")
    nn.fit(X)
    graph = nn.radius_neighbors_graph(X, mode="connectivity")
    _, groups = connected_components(graph, directed=False)
    return groups


def assign_splits(df: pd.DataFrame, test_size: float, val_size: float, seed: int) -> pd.Series:
    """Train / val / test split, stratified by source and label, grouped by near-duplicate group."""
    strata = (df["source"] + "|" + df["is_scam"].astype(str)).to_numpy()
    groups = df["group"].to_numpy()
    split = np.array(["train"] * len(df), dtype=object)

    def one_fold(idx: np.ndarray, frac: float, rs: int) -> np.ndarray:
        k = max(2, int(round(1 / frac)))
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=rs)
        _, held = next(sgkf.split(np.zeros(len(idx)), strata[idx], groups[idx]))
        return idx[held]

    all_idx = np.arange(len(df))
    test_idx = one_fold(all_idx, test_size, seed)
    split[test_idx] = "test"
    rest = np.setdiff1d(all_idx, test_idx)
    val_idx = one_fold(rest, val_size / (1 - test_size), seed + 1)
    split[val_idx] = "val"
    return pd.Series(split, index=df.index, name="split")


def prepare(df: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    clean, dup_stats = drop_exact_duplicates(df)
    clean, cap_stats = cap_templates(clean, cfg["dedup"].get("max_per_template", 5), cfg["seed"])
    clean["group"] = near_duplicate_groups(clean["norm"].tolist(), cfg["dedup"]["near_dup_threshold"])
    clean["script"] = clean["text"].map(script_tag)
    clean["n_chars"] = clean["text"].str.len()
    sizes = clean["group"].value_counts()
    clean["split"] = assign_splits(clean, cfg["split"]["test_size"], cfg["split"]["val_size"], cfg["seed"])
    check_no_leak(clean)
    audit = {
        "per_source_raw": df.groupby(["source", "label"]).size().unstack(fill_value=0).to_dict("index"),
        "duplicates": dup_stats,
        "template_cap": cap_stats,
        "near_dup_groups": {"n_groups": int(sizes.size), "rows_in_multi_groups": int(sizes[sizes > 1].sum()),
                            "largest_group": int(sizes.max()), "threshold": cfg["dedup"]["near_dup_threshold"]},
        "split_counts": clean.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict("index"),
        "split_by_source": clean.groupby(["split", "source"]).size().unstack(fill_value=0).to_dict("index"),
        "script_by_source": clean.groupby(["source", "script"]).size().unstack(fill_value=0).to_dict("index"),
        "label_counts": clean["label"].value_counts().to_dict(),
        "label3_known": int((clean["label3"] != "").sum()),
    }
    return clean, audit


def check_no_leak(df: pd.DataFrame) -> None:
    """Fail loudly if a near-duplicate group or a normalized text appears in two splits."""
    per_group = df.groupby("group")["split"].nunique()
    if (per_group > 1).any():
        raise AssertionError(f"{int((per_group > 1).sum())} near-duplicate groups cross splits")
    per_text = df.groupby("norm")["split"].nunique()
    if (per_text > 1).any():
        raise AssertionError("identical normalized texts cross splits")


def resplit(df: pd.DataFrame, cfg, seed: int) -> pd.DataFrame:
    """Same data, a new random split (for the multi-seed study)."""
    out = df.copy()
    out["split"] = assign_splits(out, cfg["split"]["test_size"], cfg["split"]["val_size"], seed)
    check_no_leak(out)
    return out
