"""Figures that show what data preparation did (reports/figures/prep_*.png).

Run after `python -m scamshield prepare`:
    python scripts/make_preprocessing_figures.py
Every number comes from reports/run_log.json and data/processed/dataset.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LABELS = {"HAM": "Normal", "PROMO": "Promotion", "SCAM": "Scam"}
SOURCES = {"bttc": "BTTC", "bangla_smish": "BanglaBarta", "financial_scams": "Financial scams"}

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "figure.facecolor": "white"})


def style(ax, grid_axis: str) -> None:
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name: str, title: str, subtitle: str) -> None:
    height = fig.get_figheight()
    fig.text(0.015, 1 - 0.14 / height, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.015, 1 - 0.48 / height, subtitle, fontsize=10.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / height))
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)
    print("wrote", FIGURES / name)


def funnel(audit: dict) -> None:
    dup, cap = audit["duplicates"], audit["template_cap"]
    start = dup["rows_before"]
    clean = start - dup["conflicting_rows_removed"]
    steps = [("Loaded from three datasets", start, ""),
             ("Contradicting labels removed", clean, f"-{dup['conflicting_rows_removed']:,}"),
             ("Exact duplicates removed", dup["rows_after"], f"-{dup['duplicate_rows_removed']:,}"),
             (f"At most {cap['max_per_template']} per template", dup["rows_after"] - cap["rows_removed"],
              f"-{cap['rows_removed']:,}")]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    y = np.arange(len(steps))[::-1]
    ax.barh(y, [n for _, n, _ in steps], height=0.55, color=BLUE)
    for yi, (_, n, removed) in zip(y, steps):
        ax.text(n + 150, yi, f"{n:,}" + (f"  ({removed})" if removed else ""), va="center")
    ax.set_yticks(y, [s for s, _, _ in steps])
    ax.set_xlim(0, start * 1.22)
    style(ax, "x")
    save(fig, "prep_1_cleaning_steps.png", "From raw rows to the training data",
         "Number of messages left after each cleaning step")


def by_source(audit: dict, data: pd.DataFrame) -> None:
    raw = audit["per_source_raw"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    x = np.arange(len(LABELS))
    for ax, (source, name) in zip(axes, SOURCES.items()):
        before = [raw[source].get(k, 0) for k in LABELS]
        counts = data.loc[data["source"] == source, "label"].value_counts()
        after = [int(counts.get(k, 0)) for k in LABELS]
        for offset, values, color, label in ((-0.2, before, BLUE, "Raw"), (0.2, after, ORANGE, "After cleaning")):
            bars = ax.bar(x + offset, values, width=0.38, color=color, label=label, edgecolor="white", linewidth=1)
            ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=2, fontsize=9)
        ax.set_xticks(x, list(LABELS.values()))
        ax.set_title(name, fontsize=11.5, color=INK)
        style(ax, "y")
    axes[0].set_ylim(0, max(max(v.values()) for v in raw.values()) * 1.15)
    axes[2].legend(frameon=False, loc="upper right")
    save(fig, "prep_2_before_after.png", "Each dataset before and after cleaning", "Messages per label")


def templates(audit: dict) -> None:
    # Plain names for the five largest templates, in the order the audit lists them.
    names = ["Money deducted, new balance", "Balance after recharge", "Bonus data pack offer (1)",
             "Bonus data pack offer (2)", "Data pack recharge offer"]
    sizes = list(audit["template_cap"]["largest_templates"].values())[:len(names)]
    keep = audit["template_cap"]["max_per_template"]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    y = np.arange(len(sizes))[::-1]
    ax.barh(y, sizes, height=0.55, color=BLUE)
    for yi, n in zip(y, sizes):
        ax.text(n + 25, yi, f"{n:,} copies, {keep} kept", va="center")
    ax.set_yticks(y, names[:len(sizes)])
    ax.set_xlim(0, max(sizes) * 1.28)
    style(ax, "x")
    save(fig, "prep_3_repeated_templates.png", "One notice was repeated more than 2,000 times",
         "Copies of the five largest templates, which differ only in numbers")


def splits(data: pd.DataFrame) -> None:
    order = {"train": "Training", "val": "Validation", "test": "Test"}
    table = data.groupby(["split", "label"]).size().unstack(fill_value=0).loc[list(order)]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    x = np.arange(len(order))
    for offset, key, color in zip((-0.27, 0, 0.27), LABELS, (BLUE, AQUA, ORANGE)):
        bars = ax.bar(x + offset, table[key], width=0.25, color=color, label=LABELS[key], edgecolor="white")
        ax.bar_label(bars, labels=[f"{v:,}" for v in table[key]], padding=2, fontsize=9.5)
    ax.set_xticks(x, [f"{name} ({int(table.loc[k].sum()):,})" for k, name in order.items()])
    ax.set_ylim(0, table.to_numpy().max() * 1.15)
    ax.legend(frameon=False, loc="upper right")
    style(ax, "y")
    save(fig, "prep_4_splits.png", "Training, validation and test sets",
         "Near-copies of a message always stay in the same set")


def main() -> None:
    audit = json.loads((ROOT / "reports" / "run_log.json").read_text(encoding="utf-8"))["prepare"]
    data = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv", keep_default_na=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    funnel(audit)
    by_source(audit, data)
    templates(audit)
    splits(data)


if __name__ == "__main__":
    main()
