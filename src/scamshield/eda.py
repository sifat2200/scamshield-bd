"""Exploratory data analysis: figures and a short markdown summary."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Config
from .features.indicators import find_indicators

COLORS = {"HAM": "#4C78A8", "PROMO": "#F2A541", "SCAM": "#D1495B"}


def _save(fig, cfg: Config, name: str) -> str:
    path = cfg.figures / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def run_eda(cfg: Config, df: pd.DataFrame) -> dict:
    files = []

    counts = df.groupby(["source", "label"]).size().unstack(fill_value=0).reindex(columns=list(COLORS), fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot.bar(stacked=True, ax=ax, color=[COLORS[c] for c in counts.columns], width=0.7)
    ax.set_ylabel("Messages")
    ax.set_xlabel("")
    ax.set_title("Messages per source and label (after cleaning)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Label", frameon=False)
    files.append(_save(fig, cfg, "eda_labels_by_source.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [lab for lab in COLORS if (df["label"] == lab).any()]
    data = [np.log10(df.loc[df["label"] == lab, "n_chars"].clip(lower=1)) for lab in labels]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    for patch, lab in zip(bp["boxes"], labels):
        patch.set_facecolor(COLORS[lab])
        patch.set_alpha(0.7)
    ax.set_ylabel("Message length (log10 characters)")
    ax.set_title("Message length by label")
    files.append(_save(fig, cfg, "eda_length_by_label.png"))

    mix = pd.crosstab(df["source"], df["script"], normalize="index")
    fig, ax = plt.subplots(figsize=(7, 4))
    mix.plot.barh(stacked=True, ax=ax, colormap="tab20c", width=0.7)
    ax.set_xlabel("Share of messages")
    ax.set_ylabel("")
    ax.set_title("Script of each message, by source")
    ax.legend(title="Script", frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    files.append(_save(fig, cfg, "eda_script_by_source.png"))

    ind = pd.DataFrame([find_indicators(t) for t in df["text"]]).gt(0)
    ind["label"] = df["label"].to_numpy()
    prev = ind.groupby("label").mean().T.reindex(columns=labels)
    fig, ax = plt.subplots(figsize=(6, 7))
    im = ax.imshow(prev.to_numpy(), aspect="auto", cmap="Reds", vmin=0, vmax=max(prev.to_numpy().max(), 0.01))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(prev)), prev.index)
    for i in range(prev.shape[0]):
        for j in range(prev.shape[1]):
            ax.text(j, i, f"{prev.iat[i, j]:.0%}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Share of messages with the indicator")
    ax.set_title("Risk indicators by label")
    files.append(_save(fig, cfg, "eda_indicators_by_label.png"))

    sizes = df["group"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(sizes, bins=np.logspace(0, np.log10(max(sizes.max(), 2)) + 0.1, 25), color="#4C78A8")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Messages in a near-duplicate group")
    ax.set_ylabel("Number of groups")
    ax.set_title("Near-duplicate group sizes")
    files.append(_save(fig, cfg, "eda_near_duplicate_groups.png"))

    return {"figures": files, "indicator_prevalence": prev.round(4).to_dict(),
            "length_median_by_label": df.groupby("label")["n_chars"].median().to_dict()}
