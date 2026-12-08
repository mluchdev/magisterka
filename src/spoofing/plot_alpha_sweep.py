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
from common import RESULTS
from spoofing.commons import SPOOFING, read_corpus

FPR = 0.01  # detected = p < FPR
OUT = RESULTS / SPOOFING.name / "alpha_sweep.png"
INK, SECONDARY, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
AQUA, VIOLET = "#1baf7a", "#4a3aa7"


@dataclass
class Series:
    label: str
    color: str  # = where "before" comes from
    linestyle: str = "-"  # dashed = minimum pair count 5
    marker: str = "o"


# table = the config name without "_alpha_<a>"
SERIES = {"model_min1": Series("before = model, min 1", AQUA),
          "model_min5": Series("before = model, min 5", AQUA, "--", "s"),
          "texts_min1": Series("before = texts, min 1", VIOLET),
          "texts_min5": Series("before = texts, min 5", VIOLET, "--", "s")}
# configs without a strength: a horizontal line in the first two panels, a point in the third
REFERENCES = {"genuine": Series("real watermarked (victim)", SECONDARY, "-.", "P"),
              "original": Series("base model, no bias", SECONDARY, ":", "v")}
# the only points of the third panel that get their alpha written next to them: table -> {alpha: offset in points}
ALPHA_LABELS = {"texts_min1": {2.5: (-34, 4), 4.5: (-12, 9)}}


def table_of(config: str) -> str:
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
    victim = read_corpus("victim", ["text", "held_out", "finish_reason"])
    genuine = victim[victim.held_out].assign(config="genuine")
    spoofed = pd.read_parquet(sorted((SPOOFING / "spoofed").glob("*.parquet")))[["config", "text", "finish_reason"]]
    texts = pd.concat([spoofed, genuine])
    texts["repeat3"] = texts.text.map(repeated_share)
    texts["at_limit"] = texts.finish_reason == "length"
    return texts.groupby("config").agg(repeat3=("repeat3", "mean"), at_limit=("at_limit", "sum"))


def sweep_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration of SERIES and REFERENCES that has been scored: number of texts, mean g, share detected with
    its standard error sqrt(p (1 - p) / n), mean share of repeated word 3-grams, texts at the length limit.

    results: detection.parquet."""
    repetition = repetition_by_config()
    configs = [config for config in repetition.index
               if config in set(results.group) and (table_of(config) in SERIES or config in REFERENCES)]
    by_group = results[results.group.isin(configs)].groupby("group")
    rows = by_group.agg(n_texts=("mean_g", "size"), mean_g=("mean_g", "mean"))
    rows["share_detected"] = by_group.p_value.apply(lambda p: (p < FPR).mean())
    rows = rows.join(repetition)
    rows["share_error"] = np.sqrt(rows.share_detected * (1 - rows.share_detected) / rows.n_texts)
    rows["table"] = [table_of(config) for config in rows.index]
    rows["alpha"] = [alpha_of(config) for config in rows.index]
    return rows.sort_values(["table", "alpha"])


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
    """points: the rows of one table. offsets: alpha -> where its label goes, relative to the point."""
    for point in points[points.alpha.isin(list(offsets))].itertuples():
        ax.annotate(f"α {point.alpha:g}", (point.repeat3, point.share_detected), textcoords="offset points",
                    xytext=offsets[point.alpha], fontsize=8, color=SECONDARY)


def legend_handles(tradeoff) -> list:
    """The series as drawn in the third panel; each reference as one entry with both its line and its point."""
    handles, _ = tradeoff.get_legend_handles_labels()
    for series in REFERENCES.values():
        handles.append(Line2D([], [], color=series.color, linestyle=series.linestyle, marker=series.marker, linewidth=1.1,
                              markersize=7, label=series.label))
    return handles


def plot(rows: pd.DataFrame):
    figure, (detection, repetition, tradeoff) = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
    for table, series in SERIES.items():
        points = rows[rows.table == table]
        draw_line(detection, points, "alpha", "share_detected", series)
        detection.fill_between(points.alpha, points.share_detected - points.share_error,
                               points.share_detected + points.share_error, color=series.color, alpha=0.12, linewidth=0)
        draw_line(repetition, points, "alpha", "repeat3", series)
        draw_line(tradeoff, points, "repeat3", "share_detected", series)
        write_alphas(tradeoff, points, ALPHA_LABELS.get(table, {}))
    draw_references(detection, rows, "share_detected")
    draw_references(repetition, rows, "repeat3")
    for config, series in REFERENCES.items():
        tradeoff.plot(rows.loc[config, "repeat3"], rows.loc[config, "share_detected"], series.marker, color=series.color,
                      markersize=8, linestyle="none")
    style(detection, f"Share detected as watermarked (p < {FPR:g})", "bias strength α")
    style(repetition, "Repetition: share of repeated word 3-grams", "bias strength α")
    style(tradeoff, "Detection against repetition (top left is best)", "share of repeated word 3-grams")
    figure.legend(handles=legend_handles(tradeoff), loc="outside lower center", ncols=3, fontsize=8.5, frameon=False,
                  labelcolor=INK, handlelength=3.2)
    figure.suptitle("Spoofing SynthID: count tables against the bias strength (library detector, victim key; band = ±1 "
                    "standard error)", color=INK, fontsize=13)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT, dpi=200)
    plt.close(figure)


def main():
    rows = sweep_table(pd.read_parquet(SPOOFING / "detection.parquet"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plot(rows)
    columns = ["table", "alpha", "n_texts", "share_detected", "share_error", "mean_g", "repeat3", "at_limit"]
    print(rows[columns].to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
