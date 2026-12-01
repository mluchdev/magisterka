import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from spoofing.plot_results import FPR, alpha_of, detection_statistics, method_of, repetition_by_config

OUT = DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/figures/alpha_sweep.png"
INK, SECONDARY, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"


@dataclass
class Series:
    label: str
    color: str  # = where the table comes from
    linestyle: str = "-"  # dashed = minimum pair count 5
    marker: str = "o"


# method = the config name without "_alpha_<a>"
SERIES = {"ditto": Series("DITTO: trained student, 200 tokens, frequent u", BLUE),
          "counts": Series("counts: 200 tokens, frequent u", ORANGE),
          "counts_full_model_min1": Series("full counts, before = M_O, min 1", AQUA),
          "counts_full_model_min5": Series("full counts, before = M_O, min 5", AQUA, "--", "s"),
          "counts_full_texts_min1": Series("full counts, before = texts, min 1", VIOLET),
          "counts_full_texts_min5": Series("full counts, before = texts, min 5", VIOLET, "--", "s")}
# configs without a strength: a horizontal line in the first two panels, a point in the third
REFERENCES = {"genuine": Series("real watermarked (victim)", SECONDARY, "-.", "P"),
              "distill_only": Series("trained student, no bias", SECONDARY, "--", "D"),
              "original": Series("base model, no bias", SECONDARY, ":", "v")}
ORACLE = "oracle_all_alpha_10.0"  # the true watermark signal: what a perfect table reaches
# the only points of the third panel that get their alpha written next to them: method -> {alpha: offset in points}
ALPHA_LABELS = {"ditto": {2.5: (4, -11), 4.5: (-12, 9)},
                "counts": {2.5: (7, -8), 4.5: (-12, -15)},
                "counts_full_texts_min1": {2.5: (-34, 4), 4.5: (-12, 9)}}


def sweep_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration of SERIES, REFERENCES and ORACLE that has been scored: share detected with its standard error
    sqrt(p (1 - p) / n), mean g, mean share of repeated word 3-grams.

    results: detection.parquet."""
    repetition = repetition_by_config()
    scored = set(results.group)
    configs = [config for config in repetition.index
               if config in scored and (method_of(config) in SERIES or config in REFERENCES or config == ORACLE)]
    rows = detection_statistics(results, configs).join(repetition)
    rows["share_error"] = np.sqrt(rows.share_detected * (1 - rows.share_detected) / rows.n_texts)
    rows["method"] = [method_of(config) for config in rows.index]
    rows["alpha"] = [alpha_of(config) for config in rows.index]
    return rows.sort_values(["method", "alpha"])


def style(ax, title: str, x_label: str):
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    ax.set_xlabel(x_label, color=SECONDARY, fontsize=9)
    ax.set_ylim(-0.02, 1.02)


def draw_line(ax, points: pd.DataFrame, x: str, y: str, series: Series):
    ax.plot(points[x], points[y], color=series.color, linestyle=series.linestyle, marker=series.marker, linewidth=2,
            markersize=7, markeredgecolor="white", markeredgewidth=1.2, label=series.label)


def draw_references(ax, rows: pd.DataFrame, column: str):
    for config, series in REFERENCES.items():
        ax.axhline(rows.loc[config, column], color=series.color, linewidth=1.1, linestyle=series.linestyle)


def write_alphas(ax, points: pd.DataFrame, offsets: dict[float, tuple[int, int]]):
    """points: the rows of one method. offsets: alpha -> where its label goes, relative to the point."""
    for point in points[points.alpha.isin(list(offsets))].itertuples():
        ax.annotate(f"α {point.alpha:g}", (point.repeat3, point.share_detected), textcoords="offset points",
                    xytext=offsets[point.alpha], fontsize=8, color=SECONDARY)


def legend_handles(tradeoff) -> list:
    """The series and the oracle as drawn in the third panel; each reference as one entry with both its line and its point."""
    handles, _ = tradeoff.get_legend_handles_labels()
    for series in REFERENCES.values():
        handles.append(Line2D([], [], color=series.color, linestyle=series.linestyle, marker=series.marker, linewidth=1.1,
                              markersize=7, label=series.label))
    return handles


def plot(rows: pd.DataFrame):
    figure, (detection, repetition, tradeoff) = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
    for method, series in SERIES.items():
        points = rows[rows.method == method]
        draw_line(detection, points, "alpha", "share_detected", series)
        detection.fill_between(points.alpha, points.share_detected - points.share_error,
                               points.share_detected + points.share_error, color=series.color, alpha=0.12, linewidth=0)
        draw_line(repetition, points, "alpha", "repeat3", series)
        draw_line(tradeoff, points, "repeat3", "share_detected", series)
        write_alphas(tradeoff, points, ALPHA_LABELS.get(method, {}))
    draw_references(detection, rows, "share_detected")
    draw_references(repetition, rows, "repeat3")
    for config, series in REFERENCES.items():
        tradeoff.plot(rows.loc[config, "repeat3"], rows.loc[config, "share_detected"], series.marker, color=series.color,
                      markersize=8, linestyle="none")
    point = rows.loc[ORACLE]
    tradeoff.plot(point.repeat3, point.share_detected, "*", color=INK, markersize=13, linestyle="none",
                  label=f"oracle: true signal, α 10 ({point.n_texts:.0f} texts)")
    style(detection, f"Share detected as watermarked (p < {FPR:g})", "bias strength α")
    style(repetition, "Repetition: share of repeated word 3-grams", "bias strength α")
    style(tradeoff, "Detection against repetition (top left is best)", "share of repeated word 3-grams")
    figure.legend(handles=legend_handles(tradeoff), loc="outside lower center", ncols=5, fontsize=8.5, frameon=False,
                  labelcolor=INK, handlelength=3.2)
    figure.suptitle("Spoofing SynthID: next-token tables against the bias strength (library detector, victim key; band = ±1 "
                    "standard error)", color=INK, fontsize=13)
    figure.savefig(OUT, dpi=200)
    plt.close(figure)


def main():
    rows = sweep_table(pd.read_parquet(DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/detection.parquet"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plot(rows)
    columns = ["method", "alpha", "n_texts", "share_detected", "share_error", "mean_g", "repeat3", "at_limit"]
    print(rows[columns].to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
