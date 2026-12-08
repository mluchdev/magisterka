import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from attack.raid import ATTACKS
from common import roc
from data.watermark_data import WATERMARKED_RESULTS, RETRANSLATION
from detection.attack_texts import OUT, RANDOM_NAMES, STACK, STACK_NAMES

MIN_FPR = 1e-3  # left edge of the log FPR axis; FPR 0 (no twin above the threshold) is drawn there
TEMPERATURES = [0.5, 0.7, 1.0]
# colours: the dataviz skill's reference palette (categorical slots 1-5, blue ramp for ordered things), grey for the rest
HIGHLIGHT = {"none": "#2a78d6", "whitespace": "#eb6834", "synonym": "#1baf7a", STACK_NAMES[-1]: "#eda100", RETRANSLATION: "#e87ba4"}
OTHER = "#c3c2b7"
TEMPERATURE_COLORS = ["#86b6ef", "#2a78d6", "#104281"]
# stack sizes drawn in the stacking figures: 5 blue steps are the most that stay visibly apart (validator: adjacent lightness gap >= 0.06)
SHOWN_STACK_SIZES = [1, 2, 4, 6, 8]
STACK_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
FIXED_STACK_LABELS = [f"{k} attacks (+ {name})" if k > 1 else "1 attack (synonym)" for k, name in enumerate(STACK, 1)]
RANDOM_STACK_LABELS = [f"{k} attack{'s' * (k > 1)}, random order" for k in range(1, len(STACK) + 1)]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def roc_curve(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """ROC of watermarked texts (positives) vs twins (negatives), score -log10 p; FPR clipped to MIN_FPR for the log axis."""
    fpr, tpr = roc(group.watermarked.to_numpy().astype(int), -np.log10(group.p_value.clip(lower=1e-300).to_numpy()))
    return np.maximum(fpr, MIN_FPR), tpr


def style(ax, title: str):
    """Log FPR axis, 1% FPR marker, recessive grid and spines."""
    ax.set_xscale("log")
    ax.set_xlim(MIN_FPR, 1)
    ax.set_ylim(0, 1.01)
    ax.axvline(0.01, color=MUTED, linewidth=0.8, linestyle=":")
    ax.grid(color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title(title, color=INK, fontsize=10)


def panels(n: int, columns: int):
    """Figure with n small-multiple panels sharing axes, labelled once."""
    rows = -(-n // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.0 * rows + 0.6), sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax in axes.flat[n:]:
        ax.remove()
    figure.supxlabel("false positive rate: share of twins flagged (log scale)", color=INK, fontsize=9)
    figure.supylabel("true positive rate: share of watermarked detected", color=INK, fontsize=9)
    return figure, axes.flat[:n]


def subsets(results: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """All texts, then one subset per temperature."""
    return [("all temperatures", results)] + [(f"temperature {t}", results[results.temperature == t]) for t in TEMPERATURES]


def by_temperature(results: pd.DataFrame, path: Path):
    """One panel per temperature subset: every single attack + retranslation + all stacked; grey = attacks that barely matter."""
    figure, axes = panels(4, 4)
    for ax, (title, subset) in zip(axes, subsets(results)):
        for name, group in subset.groupby("attack", sort=False):
            if name in HIGHLIGHT:
                ax.plot(*roc_curve(group), color=HIGHLIGHT[name], linewidth=2, label=name.replace(STACK_NAMES[-1], "all 8 stacked"), zorder=3)
            elif name in ATTACKS:
                ax.plot(*roc_curve(group), color=OTHER, linewidth=1, label="other single attacks", zorder=2)
        style(ax, title)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    figure.legend(unique.values(), unique.keys(), loc="outside upper center", ncol=len(unique), frameon=False, fontsize=8)
    figure.savefig(path, dpi=200)


def by_attack(results: pd.DataFrame, path: Path):
    """One panel per attack (single attacks, then all 8 stacked), one curve per temperature."""
    names = [name for name in results.attack.unique() if name not in STACK_NAMES[:-1] + RANDOM_NAMES]
    figure, axes = panels(len(names), 5)
    for ax, name in zip(axes, names):
        attacked = results[results.attack == name]
        for temperature, color in zip(TEMPERATURES, TEMPERATURE_COLORS):
            ax.plot(*roc_curve(attacked[attacked.temperature == temperature]), color=color, linewidth=1.8, label=f"temperature {temperature}")
        style(ax, name.replace(STACK_NAMES[-1], "all 8 stacked"))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=8)
    figure.savefig(path, dpi=200)


def stacking(results: pd.DataFrame, path: Path, names: list[str], stack_labels: list[str]):
    """One panel per temperature subset: no attack, then SHOWN_STACK_SIZES attacks stacked (names[k - 1] = k attacks; darker = more)."""
    figure, axes = panels(4, 4)
    for ax, (title, subset) in zip(axes, subsets(results)):
        ax.plot(*roc_curve(subset[subset.attack == "none"]), color=OTHER, linewidth=2, label="no attack")
        for k, color in zip(SHOWN_STACK_SIZES, STACK_COLORS):
            ax.plot(*roc_curve(subset[subset.attack == names[k - 1]]), color=color, linewidth=1.6, label=stack_labels[k - 1])
        style(ax, title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=8)
    figure.savefig(path, dpi=200)


def main():
    """ROC figures of OUT/detection.parquet -> WATERMARKED_RESULTS/roc_*.png."""
    WATERMARKED_RESULTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    results = pd.read_parquet(OUT / "detection.parquet").query("source != 'human'")  # ROC = watermarked vs twins
    by_temperature(results, WATERMARKED_RESULTS / "roc_by_temperature.png")
    by_attack(results, WATERMARKED_RESULTS / "roc_by_attack.png")
    stacking(results, WATERMARKED_RESULTS / "roc_stacking.png", [STACK[0], *STACK_NAMES], FIXED_STACK_LABELS)
    stacking(results, WATERMARKED_RESULTS / "roc_stacking_random.png", RANDOM_NAMES, RANDOM_STACK_LABELS)
    print("wrote", *sorted(WATERMARKED_RESULTS.glob("roc_*.png")), sep="\n")


if __name__ == "__main__":
    main()
