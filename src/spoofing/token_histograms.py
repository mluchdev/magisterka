import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA, OBSERVER_MODEL
from data.watermark_data import read_watermarked
from spoofing.commons import STUDENT, VICTIM_KEY, VICTIM_TEMPERATURE, WATERMARK_NGRAM, read_victim
from spoofing.distill import CUTOFF
from spoofing.ews import D0_FACTORS, FORMULAS, EWSBias, EWSTable
from spoofing.student import chat_prompt, load_student, news_chat
from synthid.watermark import DEPTH, HISTORY, processor

N_TEXTS = None  # None = every held-out victim text that ended at EOS (and as many unwatermarked ones)
# watermarked = held-out victim texts. unwatermarked = control: twins of data/watermarked_news (same model and sampling, no
# watermark) scored with the victim key, so their tokens were not picked for their g-values
SETS = ["watermarked", "unwatermarked"]
OLD_SYSTEM_PROMPT = "seasoned journalist"  # the first database pairs had a system message; the victim texts have none
ALPHA = 2.5
THRESHOLD = 0.5  # g = 1 if the token's mean g-value is above this, else 0
BINS = 50
OUT = DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/token_histograms"
# the victim key, then keys that watermarked nothing: the same statistics under them are what no signal looks like
KEYS = [VICTIM_KEY + k for k in range(21)]
G_COLUMNS = ["mean_g"] + [f"mean_g_wrong_{k}" for k in range(1, len(KEYS))]  # mean g under each of KEYS: 0/30 ... 30/30
GAP_COLUMNS = ["p_s", "p_o", "p_s_minus_p_o", "ln_p_s_minus_ln_p_o", *D0_FACTORS]
# figure file -> its panels: column of positions.parquet -> panel title
FIGURES = {"probabilities": {"p_s": "P_S (trained)", "p_o": "P_O (base)", "p_s_minus_p_o": "P_S - P_O"},
           "bias": {name: f"{name}: {formula}" for name, formula in FORMULAS.items()}}
COLORS = {0: "#2a78d6", 1: "#eb6834"}  # dataviz reference palette, categorical slots 1 and 2
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
TEXT_COLUMNS = ["text_id", "title", "category", "date", "text", "finish_reason", "token_ids", "token_starts"]


def token_of_span(spans: list[tuple[int, int]]) -> dict[tuple[int, int], int]:
    """Character span (start, end) -> index of the token that covers it. A character split over several byte tokens gives all
    of them the same span: such spans are left out."""
    count = Counter(spans)
    return {span: index for index, span in enumerate(spans) if count[span] == 1}


def aligned_positions(text: str, token_starts: np.ndarray, llama_spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(Llama position t, Nemotron position k) of the tokens where both tokenizers cut the text the same way: Llama tokens
    t-1, t cover exactly the same characters as Nemotron tokens k-1, k.

    text: the article.
    token_starts: the character where each Nemotron token starts (it ends where the next one starts).
    llama_spans: (first character, end character) of each Llama token."""
    token_ends = [*token_starts[1:].tolist(), len(text)]
    nemotron_spans = list(zip(token_starts.tolist(), token_ends))
    llama_index = token_of_span(llama_spans)
    nemotron_index = token_of_span(nemotron_spans)

    same_span = set()  # (t, k): Llama token t and Nemotron token k cover the same characters
    for span in llama_index.keys() & nemotron_index.keys():
        same_span.add((llama_index[span], nemotron_index[span]))
    # g depends on the previous token too, so the pair before has to match as well
    return sorted((t, k) for t, k in same_span if (t - 1, k - 1) in same_span)


def held_out_victim_texts() -> pd.DataFrame:
    victim = read_victim(TEXT_COLUMNS + ["held_out"])
    ended = victim.finish_reason == "eos"
    return victim[victim.held_out & ended].sort_values("text_id").iloc[:N_TEXTS]


def unwatermarked_twins(count: int) -> pd.DataFrame:
    database = read_watermarked(TEXT_COLUMNS + ["prompt_id", "prompt", "source", "temperature"])
    is_twin = database.source == "twin"
    same_temperature = database.temperature == VICTIM_TEMPERATURE
    ended = database.finish_reason == "eos"
    has_system_message = database.prompt.str.contains(OLD_SYSTEM_PROMPT)
    twins = database[is_twin & same_temperature & ended & ~has_system_message]
    return twins.sort_values("prompt_id").head(count)


def read_texts(name: str) -> pd.DataFrame:
    victim = held_out_victim_texts()
    if name == "watermarked":
        return victim
    return unwatermarked_twins(len(victim))


def g_values_under_keys(token_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """token_ids: the text in victim tokens.
    Returns (tokens - 1, keys) mean g under every key of KEYS, and (tokens - 1,) whether the original detector scores the
    position (repeated contexts are skipped); row k - 1 belongs to token k."""
    ids = torch.tensor(np.array([token_ids]), dtype=torch.long)
    processors = [processor(key, ids.device, WATERMARK_NGRAM, HISTORY) for key in KEYS]
    mean_g_per_key = []
    for key_processor in processors:
        g_values = key_processor.compute_g_values(ids)[0]  # (tokens - 1, DEPTH)
        mean_g_per_key.append(g_values.mean(-1))
    scored = processors[0].compute_context_repetition_mask(ids)[0]
    return torch.stack(mean_g_per_key, 1).numpy(), scored.numpy()


@torch.no_grad()
def log_probabilities(model, ids: torch.Tensor, n_article: int) -> torch.Tensor:
    """ln P of every article token given everything before it.

    ids: (1, tokens) chat prompt followed by the article.
    n_article: how many of the last tokens are the article."""
    logits = model(input_ids=ids, logits_to_keep=n_article + 1, use_cache=False).logits[0, :-1].float()
    targets = ids[0, -n_article:]
    return (logits.gather(1, targets[:, None])[:, 0] - logits.logsumexp(-1)).cpu()


@dataclass
class TextValues:
    table: pd.DataFrame  # one row per aligned position
    n_positions: int  # positions of the text that could have been aligned
    n_different_strings: int  # aligned positions whose Llama and Nemotron token strings differ


def count_different_strings(tokenizer, nemotron, tokens: list[int], victim_ids: np.ndarray, positions: list[tuple[int, int]]) -> int:
    """victim_ids: the text in victim tokens.
    positions: aligned_positions of the text."""
    different = 0
    for t, k in positions:
        if tokenizer.decode([tokens[t]]) != nemotron.decode([int(victim_ids[k])]):
            different += 1
    return different


def text_values(row, tokenizer, nemotron, model, ews: EWSBias) -> TextValues:
    """Per aligned position of one text: mean g, ln P under both models, the EWS bias values of the token.

    row: one text (title, category, date, text, token_ids, token_starts).
    tokenizer, nemotron: tokenizers of the student and the victim.
    ews: the bias at strength ALPHA, on the CPU."""
    prompt = chat_prompt(tokenizer, news_chat(row))["input_ids"]
    article = tokenizer(row.text, add_special_tokens=False, return_offsets_mapping=True)
    n_article = min(len(article.input_ids), CUTOFF - len(prompt))
    tokens = article.input_ids[:n_article]
    positions = aligned_positions(row.text, row.token_starts, article.offset_mapping[:n_article])
    llama, victim = torch.tensor(positions).T  # the Llama and the Nemotron position of every aligned token

    ids = torch.tensor([prompt + tokens], device="cuda")
    ln_p_s = log_probabilities(model, ids, n_article)
    with model.disable_adapter():
        ln_p_o = log_probabilities(model, ids, n_article)

    token = torch.tensor(tokens)[llama]
    previous = torch.tensor(tokens)[llama - 1]
    global_part = ews.global_bias[token]
    local_part = ews.local_of(previous, token)
    mean_g, scored = g_values_under_keys(row.token_ids)
    g_rows = victim.numpy() - 1  # those arrays start at token 1

    table = pd.DataFrame({"text_id": row.text_id, "t": llama.numpy()})
    for key_number, column in enumerate(G_COLUMNS):
        table[column] = mean_g[g_rows, key_number]
    table["scored"] = scored[g_rows]
    table["ln_p_s"] = ln_p_s[llama].numpy()
    table["ln_p_o"] = ln_p_o[llama].numpy()
    for name, d0_factor in D0_FACTORS.items():
        table[name] = (d0_factor * global_part + local_part).numpy()
    n_different = count_different_strings(tokenizer, nemotron, tokens, row.token_ids, positions)
    return TextValues(table, n_article - 1, n_different)


def add_derived_columns(values: pd.DataFrame):
    values[G_COLUMNS] = np.rint(values[G_COLUMNS].astype(np.float64) * DEPTH) / DEPTH  # exact k/30, so equal values group together
    values["g"] = (values.mean_g > THRESHOLD).astype(int)
    values["p_s"] = np.exp(values.ln_p_s.astype(np.float64))
    values["p_o"] = np.exp(values.ln_p_o.astype(np.float64))
    values["p_s_minus_p_o"] = values.p_s - values.p_o
    values["ln_p_s_minus_ln_p_o"] = values.ln_p_s - values.ln_p_o


def token_values(texts: pd.DataFrame, tokenizer, nemotron, model, ews: EWSBias) -> pd.DataFrame:
    """One row per aligned position of every text."""
    results = []
    for number, row in enumerate(texts.itertuples(), 1):
        results.append(text_values(row, tokenizer, nemotron, model, ews))
        if number % 50 == 0 or number == len(texts):
            print(f"{number}/{len(texts)} texts", flush=True)
    values = pd.concat([result.table for result in results], ignore_index=True)
    n_positions = sum(result.n_positions for result in results)
    n_different = sum(result.n_different_strings for result in results)
    print(f"{len(values)} aligned positions = {len(values) / n_positions:.3f} of all; "
          f"{n_different} with different Llama and Nemotron token strings", flush=True)
    add_derived_columns(values)
    return values


def statistics_by_mean_g(values: pd.DataFrame) -> pd.DataFrame:
    """Per distinct mean g, base (O) minus trained (S)."""
    differences = values.assign(diff=values.p_o - values.p_s, log_diff=values.ln_p_o - values.ln_p_s)
    groups = differences.groupby("mean_g")
    table = pd.DataFrame({"n_tokens": groups.size(),
                          "mean_diff": groups["diff"].mean(),
                          "mean_log_diff": groups["log_diff"].mean(),
                          "log_mean_diff": np.log(groups.p_o.mean()) - np.log(groups.p_s.mean())})
    return table.reset_index()


def spearman_row(level: str, statistic: str, mean_g: pd.Series, other: pd.Series) -> dict:
    result = spearmanr(mean_g, other)
    return {"level": level, "statistic": statistic, "rho": result.statistic, "p_value": result.pvalue, "n": len(mean_g)}


def correlations(values: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Spearman of mean g with the differences, per mean-g group and per token.

    values: one row per token.
    table: statistics_by_mean_g(values)."""
    rows = []
    for name in ["mean_diff", "mean_log_diff", "log_mean_diff"]:
        rows.append(spearman_row("group", name, table.mean_g, table[name]))
    rows.append(spearman_row("token", "p_o - p_s", values.mean_g, values.p_o - values.p_s))
    rows.append(spearman_row("token", "ln p_o - ln p_s", values.mean_g, values.ln_p_o - values.ln_p_s))
    return pd.DataFrame(rows)


def key_statistics(values: pd.DataFrame, g_column: str) -> dict:
    """Every Spearman rho, and per GAP_COLUMNS (mean over g = 1) - (mean over g = 0) in standard deviations of the column.

    g_column: which key's mean g to use (G_COLUMNS)."""
    keyed = values.assign(mean_g=values[g_column])
    results = {}
    for row in correlations(keyed, statistics_by_mean_g(keyed)).itertuples():
        results[f"rho {row.level}: {row.statistic}"] = row.rho
    has_g = keyed.mean_g > THRESHOLD
    for column in GAP_COLUMNS:
        gap = keyed.loc[has_g, column].mean() - keyed.loc[~has_g, column].mean()
        results[f"gap/std: {column}"] = gap / keyed[column].std()
    return results


def wrong_key_check(values: pd.DataFrame) -> pd.DataFrame:
    """Each statistic under the victim key next to its mean and range over the wrong keys."""
    by_key = pd.DataFrame([key_statistics(values, column) for column in G_COLUMNS])
    wrong = by_key.iloc[1:]
    return pd.DataFrame({"victim": by_key.iloc[0], "wrong_mean": wrong.mean(), "wrong_min": wrong.min(), "wrong_max": wrong.max()}).rename_axis("statistic")


def plot_histograms(values: pd.DataFrame, panels: dict[str, str], path: Path):
    """panels: column of values -> panel title; each panel splits the tokens by g."""
    figure, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.8), layout="constrained")
    for ax, (column, title) in zip(axes, panels.items()):
        edges = np.histogram_bin_edges(values[column], BINS)
        for g, color in COLORS.items():
            group = values.loc[values.g == g, column]
            ax.hist(group, edges, density=True, log=True, histtype="step", linewidth=1.6, color=color, label=f"g = {g}: n {len(group)}, mean {group.mean():.4g}")
        ax.set_title(title, color=INK, fontsize=10)
        ax.grid(color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.legend(fontsize=8, frameon=False, loc="upper center")
        ax.set_ylim(top=ax.get_ylim()[1] * 30)  # room for the legend above the curves (log axis)
    figure.supylabel("density (log scale)", color=INK, fontsize=9)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_results(values: pd.DataFrame, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    by_mean_g = statistics_by_mean_g(values)
    spearman = correlations(values, by_mean_g)
    wrong_keys = wrong_key_check(values)
    for name, panels in FIGURES.items():
        plot_histograms(values, panels, folder / f"{name}.png")
    print(f"\n== {folder.relative_to(OUT)}: {len(values)} positions, mean of mean_g {values.mean_g.mean():.4f}, "
          f"share g = 1 {values.g.mean():.4f}")
    print(by_mean_g.to_string(index=False))
    print(spearman.to_string(index=False))
    print(wrong_keys.to_string(float_format="{:.4g}".format), flush=True)


def main():
    """Prints the tables and writes the figures to OUT/<set>/<all_positions | synthid_original>/."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(STUDENT)
    nemotron = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    ews = EWSBias(EWSTable.load(DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews.pt"), ALPHA, torch.device("cpu"))
    model = load_student(torch.float32)
    for name in SETS:
        print(name, flush=True)
        values = token_values(read_texts(name), tokenizer, nemotron, model, ews)
        write_results(values, OUT / name / "all_positions")
        write_results(values[values.scored], OUT / name / "synthid_original")


if __name__ == "__main__":
    main()
