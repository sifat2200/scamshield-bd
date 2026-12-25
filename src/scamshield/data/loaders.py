"""Load the three source datasets into one table with one label scheme.

Unified labels
--------------
- SCAM  : scam, smishing, spam, fraud, phishing (BTTC "SPAM" covers fraud,
          phishing, gambling and fake prizes, so it maps here)
- PROMO : legitimate marketing (telecom packs, shop offers)
- HAM   : normal personal or transactional messages

Every row gets `is_scam` (0/1). Rows also get `label3` (HAM / PROMO / SCAM)
unless the source has no promotional class: the Financial scams dataset only
has scam / ham, and its "ham" may contain promotions, so its ham rows get an
empty `label3` and are used only for the scam-vs-rest task.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

from ..config import Config

log = logging.getLogger(__name__)

LABEL_MAP = {
    "scam": "SCAM", "spam": "SCAM", "smish": "SCAM", "smishing": "SCAM", "fraud": "SCAM",
    "phishing": "SCAM", "fake": "SCAM", "malicious": "SCAM", "1": "SCAM",
    "ham": "HAM", "normal": "HAM", "legit": "HAM", "legitimate": "HAM", "genuine": "HAM",
    "not scam": "HAM", "non-scam": "HAM", "0": "HAM",
    "promo": "PROMO", "promotional": "PROMO", "promotion": "PROMO", "advertisement": "PROMO",
}
TEXT_NAMES = ("text", "message", "messages", "sms", "content", "body", "msg", "text_clean")
LABEL_NAMES = ("label", "labels", "class", "category", "type", "target", "tag")
READ_EXT = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json")


class DataError(RuntimeError):
    pass


def find_data_file(folder: Path) -> Path:
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() in READ_EXT
                   and not p.name.lower().startswith("readme"))
    if not files:
        raise DataError(f"No data file in {folder}. See README section 'Get the data'.")
    if len(files) > 1:
        log.warning("Several files in %s, using %s", folder, files[0].name)
    return files[0]


def read_table(path: Path) -> pd.DataFrame:
    """Read every cell as text. keep_default_na=False keeps words like 'None' as text."""
    suf = path.suffix.lower()
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str, keep_default_na=False)
    if suf == ".json":
        return pd.read_json(path, dtype=str)
    sep = "\t" if suf == ".tsv" else None
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "utf-16"):
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc, sep=sep,
                               engine="python")
        except (UnicodeDecodeError, UnicodeError, pd.errors.ParserError) as e:
            last_err = e
    raise DataError(f"Could not read {path}: {last_err}")


def detect_columns(df: pd.DataFrame, text_col: str = "", label_col: str = "") -> tuple[str, str]:
    cols = {c.strip().lower(): c for c in df.columns}
    if text_col and text_col not in df.columns:
        text_col = cols.get(text_col.lower(), "")
    if label_col and label_col not in df.columns:
        label_col = cols.get(label_col.lower(), "")
    if not label_col:
        label_col = next((cols[n] for n in LABEL_NAMES if n in cols), "")
    if not label_col:
        few = [c for c in df.columns if 1 < df[c].nunique() <= 10]
        label_col = few[0] if few else ""
    if not text_col:
        text_col = next((cols[n] for n in TEXT_NAMES if n in cols), "")
    if not text_col:
        others = [c for c in df.columns if c != label_col]
        text_col = max(others, key=lambda c: df[c].astype(str).str.len().mean()) if others else ""
    if not text_col or not label_col:
        raise DataError(f"Could not find text and label columns among {list(df.columns)}")
    return text_col, label_col


def map_label(value: str) -> str | None:
    return LABEL_MAP.get(str(value).strip().lower())


def load_source(name: str, spec: dict, root: Path) -> pd.DataFrame:
    path = find_data_file(root / spec["dir"])
    df = read_table(path)
    text_col, label_col = detect_columns(df, spec.get("text_col", ""), spec.get("label_col", ""))
    raw_labels = df[label_col].astype(str)
    mapped = raw_labels.map(map_label)
    unknown = sorted(raw_labels[mapped.isna()].unique().tolist())
    if unknown:
        # A few blank or odd labels are dropped; many unknown labels mean a wrong mapping.
        share = mapped.isna().mean()
        msg = f"{name}: {mapped.isna().sum()} rows with unknown labels {unknown[:10]}"
        if share > 0.05:
            raise DataError(msg + ". Add them to LABEL_MAP in data/loaders.py.")
        log.warning(msg + " were dropped")
    out = pd.DataFrame({
        "source": name,
        "text": df[text_col].astype(str).str.strip(),
        "raw_label": raw_labels,
        "label": mapped,
    })
    # Optional metadata that some sources carry.
    for meta, names in {"channel": ("source", "channel"), "annotation": ("annotation_process",)}.items():
        col = next((c for c in df.columns if c.strip().lower() in names and c != text_col), None)
        out[meta] = df[col].astype(str) if col else ""
    out = out[out["label"].notna() & (out["text"].str.len() > 0)].copy()
    out["is_scam"] = (out["label"] == "SCAM").astype(int)
    has_promo = bool(spec.get("has_promo_class", True))
    out["label3"] = out["label"].where(has_promo | (out["label"] == "SCAM"), "")
    out["file"] = path.name
    log.info("%s: %d rows from %s (text=%s, label=%s)", name, len(out), path.name, text_col, label_col)
    return out.reset_index(drop=True)


def load_all(cfg: Config, only: list[str] | None = None) -> pd.DataFrame:
    frames, missing = [], []
    for name, spec in cfg["sources"].items():
        if only and name not in only:
            continue
        try:
            frames.append(load_source(name, spec, cfg.root))
        except DataError as e:
            missing.append(f"{name}: {e}")
    if missing:
        for m in missing:
            log.warning(m)
    if not frames:
        raise DataError("No dataset could be loaded:\n" + "\n".join(missing))
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "uid", [hashlib.md5(f"{s}|{i}|{t}".encode("utf-8")).hexdigest()[:12]
                         for i, (s, t) in enumerate(zip(df["source"], df["text"]))])
    return df


def load_extra(cfg: Config) -> pd.DataFrame:
    """Hand-written training messages for scam types the public datasets lack.

    Columns: text, label (scam / ham / promo). These are not real data, so they
    only ever join the training rows of the shipped model.
    """
    rel = cfg.get("extra_train")
    if not rel:
        return pd.DataFrame(columns=["source", "text", "is_scam", "label3"])
    path = cfg.root / rel
    if not path.exists():
        raise DataError(f"extra_train file not found: {path}")
    df = read_table(path)
    label = df["label"].map(map_label)
    if label.isna().any():
        raise DataError(f"Unknown labels in {path}: {sorted(df.loc[label.isna(), 'label'].unique())}")
    return pd.DataFrame({"source": "handwritten", "text": df["text"].str.strip(),
                         "is_scam": (label == "SCAM").astype(int), "label3": label})


def inspect_sources(cfg: Config) -> list[dict]:
    """What the loader sees in each raw file, before any cleaning."""
    report = []
    for name, spec in cfg["sources"].items():
        entry = {"source": name, "dir": spec["dir"]}
        try:
            path = find_data_file(cfg.root / spec["dir"])
            df = read_table(path)
            text_col, label_col = detect_columns(df, spec.get("text_col", ""), spec.get("label_col", ""))
            entry.update({
                "file": path.name, "rows": len(df), "columns": list(df.columns),
                "text_col": text_col, "label_col": label_col,
                "raw_label_counts": df[label_col].value_counts().to_dict(),
                "unmapped_labels": sorted({v for v in df[label_col].unique() if map_label(v) is None}),
                "empty_text": int((df[text_col].str.strip() == "").sum()),
            })
        except DataError as e:
            entry["error"] = str(e)
        report.append(entry)
    return report
