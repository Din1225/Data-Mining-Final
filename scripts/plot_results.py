"""Draw the training cue comparison, inference diagram and held-out review curve."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from train_models import precision_at_budget

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIGURES = RESULTS / "figures"
INK, TEAL, RUST = "#272a30", "#006d74", "#9c462c"


def exploration():
    eda = json.loads((RESULTS / "eda.json").read_text())
    fig, ax = plt.subplots(figsize=(3.28, 1.90))
    cues = {"forwarding": "Forwarding", "affect": "Affect word", "punctuation": "! or ?"}
    for i, cue in enumerate(cues):
        absent, present = [r["misinfo_rate"] * 100 for r in eda["binned_target"][cue]["rows"]]
        ax.plot([absent, present], [i, i], lw=1.4, color="#8c9293", zorder=1)
        ax.scatter(
            absent,
            i,
            s=34,
            facecolor="white",
            edgecolor=INK,
            zorder=2,
            label="Absent" if i == 0 else None,
        )
        ax.scatter(
            present, i, s=30, marker="D", color=TEAL, zorder=3, label="Present" if i == 0 else None
        )
    ax.set(
        xlim=(70.8, 81.2),
        xticks=[72, 74, 76, 78, 80],
        ylim=(-0.65, 2.55),
        yticks=range(len(cues)),
        yticklabels=list(cues.values()),
        xlabel="Messages labeled misinformation (%)",
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=2,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.1,
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", alpha=0.17)
    fig.tight_layout(pad=0.35)
    fig.savefig(FIGURES / "training-cues.pdf")
    plt.close(fig)


def pipeline():
    labels = [
        "Reader submissions\nand reply labels",
        "Eligible messages\ngrouped by family",
        "Character sequences\nand four style cues",
        "Text score combined\nwith style cues",
        "Ranked messages\nfor human review",
    ]
    fig, ax = plt.subplots(figsize=(8.3, 0.70))
    ax.set(xlim=(-0.52, len(labels) - 0.48), ylim=(-0.5, 0.5))
    ax.axis("off")
    for i, label in enumerate(labels):
        shade = "#f4f4f4" if i in (0, len(labels) - 1) else "white"
        ax.add_patch(
            FancyBboxPatch(
                (i - 0.43, -0.33),
                0.86,
                0.66,
                boxstyle="round,pad=.012,rounding_size=.03",
                linewidth=0.7,
                facecolor=shade,
                edgecolor="#777",
            )
        )
        ax.text(i, 0, label, ha="center", va="center", fontsize=9, color=INK)
        if i:
            ax.annotate(
                "",
                xy=(i - 0.441, 0),
                xytext=(i - 0.558, 0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "#626262",
                    "lw": 0.8,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 7,
                },
            )
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(FIGURES / "pipeline.pdf")
    plt.close(fig)


def queue():
    predictions = pd.read_csv(RESULTS / "predictions.tsv.gz", sep="\t")
    test = predictions.loc[predictions.split == "test"]
    labels = test.label.to_numpy()
    fig, ax = plt.subplots(figsize=(3.28, 2.08))
    fractions = np.arange(1, 101) / 100
    models = [
        ("C", "Text + style", TEAL, "-"),
        ("A", "Text alone", INK, "--"),
        ("style", "Style alone", RUST, ":"),
    ]
    for key, name, color, style in models:
        scores = test[key].to_numpy()
        curve = [100 * precision_at_budget(labels, scores, q) for q in fractions]
        ax.plot(100 * fractions, curve, label=name, lw=1.6, linestyle=style, color=color)
    ax.axhline(90, linestyle=(0, (1, 3)), lw=0.8, color="#666666")
    ax.scatter(
        20,
        100 * precision_at_budget(labels, test.C.to_numpy()),
        facecolor="white",
        edgecolor=TEAL,
        s=26,
        zorder=5,
    )
    ax.set(
        xlim=(0, 100),
        ylim=(66, 101.5),
        xticks=[0, 20, 40, 60, 80, 100],
        yticks=[70, 80, 90, 100],
        xlabel="Share of messages reviewed (%)",
        ylabel="Queue precision (%)",
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        handlelength=1.25,
        handletextpad=0.3,
        columnspacing=0.8,
        fontsize=7.6,
    )
    ax.grid(axis="y", alpha=0.12)
    fig.tight_layout(pad=0.35)
    fig.savefig(FIGURES / "queue.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.2,
        }
    )
    exploration()
    pipeline()
    queue()
