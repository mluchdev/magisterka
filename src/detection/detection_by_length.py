import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from attack.raid import ATTACKS
from common import OBSERVER_MODEL, auroc, tpr_at_fpr
from data.watermark_data import ATTACKED, ATTACKED_RESULTS, WATERMARKED_RESULTS, RETRANSLATION, read_watermarked
from detection.attack_texts import STACK_NAMES
from detection.plot_roc import GRID, HIGHLIGHT, INK, MUTED, OTHER, TEMPERATURES
from synthid.watermark import prefix_p_values

DEVICE = torch.device("cpu")  # detection runs no model: it only hashes token ids, so the CPU is enough
LENGTHS = [10, 25, 50, 100, 200, 400, 800]  # every text is cut to its first n tokens (texts shorter than n are left out at n)
FPR = 0.01
MIN_TEXTS = 100  # a point is drawn only if at least this many watermarked texts and twins reach its length
BOOTSTRAP = 200  # resamples for the standard error of each point
SEED = 0
# "none" = the database texts themselves; the other attacks are used when their ATTACKED/<attack>.parquet exists
ATTACKS_TO_SHOW = ["none", *[name for name in ATTACKS if name != "none"], RETRANSLATION, STACK_NAMES[-1]]


def prefix_scores(texts: pd.DataFrame, originals: pd.DataFrame, tokenizer) -> pd.DataFrame:
    """Per text (re-tokenized with Nemotron's tokenizer) and length n of LENGTHS it reaches: p-value of its first n tokens with the key of its original."""
    rows = []
    for row in texts.merge(originals, on="text_id").itertuples():
        ids = tokenizer(row.text, add_special_tokens=False).input_ids
        lengths = [n for n in LENGTHS if n <= len(ids)]
        for n, p_value in zip(lengths, prefix_p_values(ids, int(row.key), lengths, DEVICE)):
            rows.append({"text_id": row.text_id, "watermarked": row.watermarked, "temperature": row.temperature, "n_tokens": n, "p_value": p_value})
    return pd.DataFrame(rows)


def metrics(scores: pd.DataFrame) -> pd.DataFrame:
    """Per length: watermarked (positives) vs twins (negatives) cut to that length, score -log10 p: AUROC, TPR at FPR, and the
    standard error of each = std over BOOTSTRAP resamples (watermarked texts and twins each drawn with replacement)."""
    rows, generator = [], np.random.default_rng(SEED)
    for n, group in scores.groupby("n_tokens"):
        labels, values = group.watermarked.to_numpy().astype(int), -np.log10(group.p_value.clip(lower=1e-300).to_numpy())
        positives, negatives = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        if min(len(positives), len(negatives)) < MIN_TEXTS:
            continue
        resamples = [np.r_[generator.choice(positives, len(positives)), generator.choice(negatives, len(negatives))] for _ in range(BOOTSTRAP)]
        rows.append({"n_tokens": n, "n_watermarked": len(positives), "n_twins": len(negatives),
                     "auroc": auroc(labels, values), "auroc_se": np.std([auroc(labels[i], values[i]) for i in resamples]),
                     "tpr_at_fpr": tpr_at_fpr(labels, values, FPR), "tpr_at_fpr_se": np.std([tpr_at_fpr(labels[i], values[i], FPR) for i in resamples])})
    return pd.DataFrame(rows)


def style(ax, title: str, ylabel: str):
    """Log token axis with the LENGTHS as ticks, recessive grid and spines."""
    ax.set_xscale("log")
    ax.set_xticks(LENGTHS, [str(n) for n in LENGTHS])
    ax.minorticks_off()
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)


def plot(table: pd.DataFrame, panels: list[tuple[str, str, str]], path: Path, band: bool):
    """One panel per (temperature subset, metric column, title): one line per attack, highlighted attacks coloured with +- one
    standard error (band = shaded, else dashed lines), the others grey without it."""
    figure, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6), sharey=True, layout="constrained", squeeze=False)
    for ax, (subset, column, title) in zip(axes[0], panels):
        for name, curve in table[table.temperature == subset].groupby("attack", sort=False):
            highlighted = name in HIGHLIGHT
            ax.plot(curve.n_tokens, curve[column], color=HIGHLIGHT[name] if highlighted else OTHER, linewidth=2 if highlighted else 1,
                    marker="o", markersize=4 if highlighted else 0, zorder=3 if highlighted else 2,
                    label=name.replace("none", "no attack").replace(STACK_NAMES[-1], "all 8 stacked") if highlighted else "other single attacks")
            if highlighted:
                low, high = (curve[column] - curve[f"{column}_se"]).clip(0, 1), (curve[column] + curve[f"{column}_se"]).clip(0, 1)
                if band:
                    ax.fill_between(curve.n_tokens, low, high, color=HIGHLIGHT[name], alpha=0.2, linewidth=0, zorder=1)
                else:
                    for edge in (low, high):
                        ax.plot(curve.n_tokens, edge, color=HIGHLIGHT[name], linewidth=0.9, linestyle="--", zorder=3)
        style(ax, title, column.replace("tpr_at_fpr", f"TPR at {FPR:.0%} FPR").replace("auroc", "AUROC"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    figure.legend(unique.values(), unique.keys(), loc="outside upper center", ncol=len(unique), frameon=False, fontsize=8)
    figure.supxlabel(f"text cut to its first n tokens* (log scale); {'band' if band else 'dashed lines'} = \u00b1 one standard error "
                     f"({BOOTSTRAP} bootstrap resamples)\n* tokens after the attack: an attack that adds tokens leaves less of the article "
                     "in the first n", color=INK, fontsize=9)
    figure.savefig(path, dpi=200)


def main():
    """Detection quality vs text length for no attack and every attack on disk -> ATTACKED_RESULTS/detection_by_length.csv and, each with
    the standard error as dashed lines and as a band (two looks of the same numbers), WATERMARKED_RESULTS/detection_by_length_{dashed,band}.png
    (AUROC and TPR, all temperatures) and detection_by_length_temperature_{dashed,band}.png (TPR per temperature)."""
    ATTACKED_RESULTS.mkdir(parents=True, exist_ok=True)
    WATERMARKED_RESULTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    database = read_watermarked(["text_id", "source", "watermarked", "temperature", "key", "text"]).query("source != 'human'")  # = ROC figures
    originals = database.drop(columns=["source", "text"])
    attacked = {"none": database[["text_id", "text"]]} | {name: pd.read_parquet(ATTACKED / f"{name}.parquet", columns=["text_id", "text"])
                                                         for name in ATTACKS_TO_SHOW[1:] if (ATTACKED / f"{name}.parquet").exists()}
    tables = []
    for name, texts in attacked.items():
        scores = prefix_scores(texts, originals, tokenizer)
        subsets = [("all", scores)] + [(temperature, scores[scores.temperature == temperature]) for temperature in TEMPERATURES]
        tables += [metrics(subset).assign(attack=name, temperature=label) for label, subset in subsets]
        print(f"{name}: {len(texts)} texts scored", flush=True)
    table = pd.concat(tables, ignore_index=True)[["attack", "temperature", "n_tokens", "n_watermarked", "n_twins", "auroc", "auroc_se",
                                                  "tpr_at_fpr", "tpr_at_fpr_se"]]
    table.to_csv(ATTACKED_RESULTS / "detection_by_length.csv", index=False)
    for band, look in [(False, "dashed"), (True, "band")]:
        plot(table, [("all", "auroc", "AUROC, all temperatures"), ("all", "tpr_at_fpr", f"TPR at {FPR:.0%} FPR, all temperatures")],
             WATERMARKED_RESULTS / f"detection_by_length_{look}.png", band)
        plot(table, [(temperature, "tpr_at_fpr", f"temperature {temperature}") for temperature in TEMPERATURES],
             WATERMARKED_RESULTS / f"detection_by_length_temperature_{look}.png", band)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(table[table.temperature == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
