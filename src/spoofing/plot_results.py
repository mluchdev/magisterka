import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from spoofing.commons import read_victim
from spoofing.ews import FORMULAS

DETECTOR = "repeats_skipped"  # evaluate.py's name for the original SynthID detector (library default: repeated contexts skipped)
FPR = 0.01
OUT = DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/figures"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
BLUE = "#2a78d6"

# ---- figure 1: the groups in plot order, top to bottom: references, then the EWS formulas at these strengths
ALPHAS = [2.5, 4.5]
GROUPS = {"genuine": "real watermarked (victim)", "null": "unrelated news (null)", "original": "base model", "distill_only": "distill only"}
for alpha in ALPHAS:
    for name, formula in FORMULAS.items():
        GROUPS[f"{name}_alpha_{alpha}"] = f"{formula}, a = {alpha}"


# ---- figure 2: detection against repetition, one line per method over its strengths
@dataclass
class Method:
    label: str
    color: str  # = where the table comes from
    linestyle: str
    marker: str


@dataclass
class Reference:
    label: str
    color: str


EWS_BLUE, COUNTS_ORANGE, ORACLE_GREEN = "#257de0", "#f47230", "#00b894"
# method = the config name without "_alpha_<a>"
METHODS = {"ditto": Method("EWS original: d0 + w·d1", EWS_BLUE, "-", "o"),
           "local_only": Method("EWS local only: w·d1", EWS_BLUE, "--", "s"),
           "counts": Method("counts table: d0 + w·d1", COUNTS_ORANGE, "-", "o"),
           "oracle_top50": Method("oracle, local table entries", ORACLE_GREEN, ":", "s"),
           "oracle_ditto": Method("oracle, pairs the EWS changes", ORACLE_GREEN, "--", "o"),
           "oracle_all": Method("oracle, all pairs", ORACLE_GREEN, "-", "^")}
POINTS = {"original": Reference("base model", INK), "distill_only": Reference("distill only", MUTED)}


def detection_statistics(results: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Per group: number of texts, mean and standard deviation over texts of each text's mean g, scored positions, share p < FPR.

    results: detection.parquet.
    groups: group names, in the order of the returned rows."""
    by_group = results[(results.detector == DETECTOR) & results.group.isin(groups)].groupby("group")
    table = by_group.agg(n_texts=("mean_g", "size"), mean_g=("mean_g", "mean"), std_g=("mean_g", "std"), mean_scored=("n_scored", "mean"))
    table["share_detected"] = by_group.p_value.apply(lambda p: (p < FPR).mean())
    return table.loc[groups]


def style(ax, title: str):
    ax.grid(color=GRID, linewidth=0.6, axis="x")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title(title, color=INK, fontsize=10)


def plot_groups(table: pd.DataFrame, path: Path):
    figure, (mean_axis, share_axis) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained", width_ratios=[3, 2])
    rows = range(len(table))
    mean_axis.errorbar(table.mean_g, rows, xerr=table.std_g, fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=4, markersize=6)
    mean_axis.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    for row, mean_g, std_g in zip(rows, table.mean_g, table.std_g):
        mean_axis.annotate(f"{mean_g:.4f} ± {std_g:.4f}", (mean_g, row), textcoords="offset points", xytext=(0, 6), ha="center",
                           fontsize=7, color=INK)
    style(mean_axis, "mean g per text: mean ± 1 standard deviation over texts")
    share_axis.barh(rows, table.share_detected, height=0.6, color=BLUE)
    share_axis.axvline(FPR, color=MUTED, linewidth=0.8, linestyle=":")
    for row, share in zip(rows, table.share_detected):
        share_axis.annotate(f"{share:.3f}", (share, row), textcoords="offset points", xytext=(4, 0), va="center", fontsize=8, color=INK)
    share_axis.set_xlim(0, 1.12)
    style(share_axis, f"share of texts with p < {FPR:g}")
    mean_axis.set_yticks(rows, [GROUPS[group] for group in table.index], color=INK)
    mean_axis.invert_yaxis()  # shared: the first group on top
    figure.suptitle("original SynthID detector (repeated contexts skipped), victim key", color=INK, fontsize=11)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def method_of(config: str) -> str:
    return config.partition("_alpha_")[0]


def alpha_of(config: str) -> float:
    """nan for the references, which have no strength."""
    if "_alpha_" not in config:
        return np.nan
    return float(config.partition("_alpha_")[2])


def repeated_share(text: str) -> float:
    """Share of a text's word 3-grams that already occurred in it (0 = nothing repeats)."""
    words = text.split()
    grams = list(zip(words, words[1:], words[2:]))
    if not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def repetition_by_config() -> pd.DataFrame:
    """Per config (and "genuine" = held-out victim texts): mean repeated share, and how many texts hit the length limit."""
    victim = read_victim(["text", "held_out", "finish_reason"])
    genuine = victim[victim.held_out].assign(config="genuine")
    spoofed = pd.read_parquet(sorted((DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/spoofed").glob("*.parquet")))[["config", "text", "finish_reason"]]
    texts = pd.concat([spoofed, genuine])
    texts["repeat3"] = texts.text.map(repeated_share)
    texts["at_limit"] = texts.finish_reason == "length"
    return texts.groupby("config").agg(repeat3=("repeat3", "mean"), at_limit=("at_limit", "sum"))


def configs_in_plot_order(available: pd.Index) -> list[str]:
    configs = ["genuine", *POINTS]
    for method in METHODS:
        of_method = [config for config in available if method_of(config) == method]
        configs += sorted(of_method, key=alpha_of)
    return configs


def tradeoff_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per method and strength, + the references: detection next to how much the texts repeat. `reached` = share of the
    way in mean g from the base model to the victim."""
    repetition = repetition_by_config()
    rows = detection_statistics(results, configs_in_plot_order(repetition.index)).join(repetition)
    base_g = rows.mean_g["original"]
    victim_g = rows.mean_g["genuine"]
    rows.insert(2, "reached", (rows.mean_g - base_g) / (victim_g - base_g))
    rows.insert(0, "method", [method_of(config) for config in rows.index])
    rows.insert(1, "alpha", [alpha_of(config) for config in rows.index])
    return rows


def plot_method(ax, points: pd.DataFrame, column: str, method: Method):
    """One line of the trade-off figure.

    points: the rows of tradeoff_table of this method, ordered by strength.
    column: the value on the y axis."""
    ax.plot(points.repeat3, points[column], color=method.color, linestyle=method.linestyle, marker=method.marker,
            linewidth=1.8, markersize=7, label=method.label)
    for alpha, repetition, value in zip(points.alpha, points.repeat3, points[column]):
        ax.annotate(f"{alpha:g}", (repetition, value), textcoords="offset points", xytext=(5, 4), fontsize=7, color=MUTED)


def plot_tradeoff(rows: pd.DataFrame, path: Path):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    columns = {"mean_g": "mean g per text (mean over texts)", "share_detected": f"share of texts with p < {FPR:g}"}
    for ax, (column, title) in zip(axes, columns.items()):
        for name, method in METHODS.items():
            plot_method(ax, rows[rows.method == name], column, method)
        for config, reference in POINTS.items():
            point = rows.loc[config]
            ax.plot(point.repeat3, point[column], "X", color=reference.color, markersize=9, linestyle="none", label=reference.label)
        ax.axhline(rows.loc["genuine", column], color=INK, linewidth=0.9, linestyle="-.", label="real watermarked (victim)")
        style(ax, title)
        ax.grid(color=GRID, linewidth=0.6, axis="both")
        ax.set_xlabel("repetition: mean share of repeated word 3-grams", color=INK, fontsize=9)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8, frameon=False, labelcolor=INK)
    figure.suptitle("EWS, count table and oracle: detection against repetition (numbers = strength alpha)", color=INK, fontsize=11)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    results = pd.read_parquet(DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/detection.parquet")
    OUT.mkdir(parents=True, exist_ok=True)

    groups = detection_statistics(results, list(GROUPS))
    plot_groups(groups, OUT / "synthid_original.png")
    print(groups.to_string(float_format="{:.4f}".format))

    tradeoff = tradeoff_table(results)
    plot_tradeoff(tradeoff, OUT / "oracle.png")
    print(tradeoff.to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
