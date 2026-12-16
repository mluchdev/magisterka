import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from baseline.eval_desklib import THRESHOLD, test_scores
from common import RESULTS, auroc, roc, tpr_at_fpr
from data.observer_data import eval_sets
from model.train import CLASSES

NAME = "desklib"
TITLE = "desklib on the mix test texts (human vs DeepSeek / Sol / Opus full-paper chunks)"
COLORS = {"human": "#2a78d6", "DeepSeek": "#eb6834", "Sol": "#2f9e6e", "Opus": "#8a5cc7"}
INK, MUTED, GRID = "#1a1a19", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
})


def save(fig, suffix):
    fig.tight_layout()
    fig.savefig(RESULTS / f"{NAME}_{suffix}.png", dpi=150)


def generator_vs_human(scores, generator):
    texts = scores[scores.group.isin(["human", generator])]
    return (texts.group == generator).to_numpy().astype(int), texts.score.to_numpy()


def plot_roc(scores):
    fig, (lin, log) = plt.subplots(1, 2, figsize=(11, 4.8))
    for generator in CLASSES[1:]:
        y, s = generator_vs_human(scores, generator)
        fpr, tpr = roc(y, s)
        label = f"{generator} (AUROC {auroc(y, s):.3f}, TPR@1% {tpr_at_fpr(y, s, 0.01):.3f}, @0.1% {tpr_at_fpr(y, s, 0.001):.3f})"
        for ax in (lin, log):
            ax.plot(fpr, tpr, color=COLORS[generator], lw=2, label=label)
    for ax in (lin, log):
        ax.set(xlabel="False positive rate (human texts flagged as AI)", ylabel="True positive rate (AI texts detected)", ylim=(0, 1.01))
    lin.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="random")
    lin.set(xlim=(0, 1), title="Full range")
    lin.legend(loc="lower right", frameon=False, fontsize=8)
    log.set(xscale="log", xlim=(1e-3, 1), title="Low-FPR region (log scale)")
    for fpr in (0.01, 0.001):
        log.axvline(fpr, color=MUTED, lw=1, ls=":")
    fig.suptitle(f"ROC curve, generator vs human: {TITLE}")
    save(fig, "roc")


def plot_confusion(scores):
    machine = (scores.group != "human").to_numpy().astype(int)
    predicted = (scores.score >= THRESHOLD).to_numpy().astype(int)
    cm = np.zeros((2, 2), int)  # rows = true (human, AI), cols = predicted (human, AI)
    np.add.at(cm, (machine, predicted), 1)
    rows = cm / cm.sum(axis=1, keepdims=True)
    f1 = 2 * cm[1, 1] / (2 * cm[1, 1] + cm[0, 1] + cm[1, 0])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({rows[i, j]:.1%})", ha="center", va="center", color="white" if rows[i, j] > 0.5 else INK, fontsize=12)
    ax.set_xticks([0, 1], ["human", "AI"])
    ax.set_yticks([0, 1], ["human", "AI"])
    ax.set(xlabel="Predicted", ylabel="True")
    ax.set_title(f"Confusion matrix (threshold {THRESHOLD}, F1 = {f1:.3f})\n{TITLE}", fontsize=11)
    save(fig, "confusion_matrix")


def plot_scores(scores):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for group in CLASSES:
        group_scores = scores.score[scores.group == group]
        ax.hist(group_scores, bins=np.linspace(0, 1, 41), color=COLORS[group], alpha=0.6, edgecolor="#fcfcfb", label=f"{group} (n = {len(group_scores)})")
    ax.axvline(THRESHOLD, color=INK, lw=1, ls="--", label=f"threshold {THRESHOLD}")
    ax.set(xlabel="desklib score, P(AI-generated)", ylabel="Number of texts")
    ax.set_title(f"Score distribution: {TITLE}", fontsize=11)
    ax.legend(frameon=False)
    save(fig, "score_distribution")


if __name__ == "__main__":
    scores = eval_sets(test_scores())["mix"]
    RESULTS.mkdir(exist_ok=True)
    plot_roc(scores)
    plot_confusion(scores)
    plot_scores(scores)
    print(*sorted(RESULTS.glob(f"{NAME}_*.png")), sep="\n")
