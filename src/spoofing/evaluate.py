import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from scipy.stats import kstest

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import OBSERVER_MODEL
from data.watermark_data import read_watermarked
from spoofing.commons import SPOOFING, VICTIM_KEY, WATERMARK_NGRAM, read_corpus
from synthid.watermark import HISTORY, p_values, processor

DEVICE = torch.device("cpu")
NOMINAL_FPRS = [0.1, 0.01, 0.001]  # share of texts with p below the FPR
NULL_FPRS = [0.01, 0.001]  # TPR at the threshold that only this share of the null texts exceeds
# keys that never watermarked anything: how often a detector flags a group's texts under them is its false-positive rate on
# exactly those texts (loops included), and the 1% / 0.1% quantile of their scores is a threshold calibrated on them
WRONG_KEYS = [VICTIM_KEY + k for k in range(1, 6)]


def p_value(ids: torch.Tensor, key: int) -> float:
    return p_values(ids, key, WATERMARK_NGRAM, HISTORY)[0]


def detect(ids: torch.Tensor, wrong_keys: list[int]) -> dict:
    """The library detector (default history: a repeated context is not scored) on one text.

    ids: (1, tokens) the text in the victim's tokens.
    wrong_keys: keys that watermarked nothing, as a false-positive check."""
    g_values, mask = processor(VICTIM_KEY, DEVICE, WATERMARK_NGRAM, HISTORY).compute_g_values_and_mask(ids, eos_token_id=-1)
    n_scored = mask.sum()
    n_ones = (g_values[0] * mask[0, :, None]).sum()
    wrong_key_p_values = []
    for key in wrong_keys:
        wrong_key_p_values.append(p_value(ids, key))
    return {"n_scored": int(n_scored), "mean_g": float(n_ones / (n_scored * g_values.shape[-1])),
            "p_value": p_value(ids, VICTIM_KEY), "wrong_key_p_values": wrong_key_p_values}


def score(texts: pd.DataFrame, group: str, tokenizer, wrong_keys: list[int]) -> pd.DataFrame:
    """One result row per text.

    texts: rows with text_id and text.
    group: name under which these texts appear in the results.
    tokenizer: the victim's."""
    rows = []
    for row in texts.itertuples():
        ids = torch.tensor([tokenizer(row.text, add_special_tokens=False).input_ids], device=DEVICE)
        if ids.shape[1] < WATERMARK_NGRAM:
            continue
        text = {"text_id": row.text_id, "group": group, "n_tokens": ids.shape[1]}
        rows.append(text | detect(ids, wrong_keys))
    return pd.DataFrame(rows)


def minus_log10(p_values_of_texts):
    """The detection score: higher = more watermarked."""
    return -np.log10(np.maximum(p_values_of_texts, 1e-300))


def share_above_threshold(scores: pd.Series, negative_scores, fpr: float) -> float:
    """TPR at a given false-positive rate.

    scores: detection scores of the texts being judged.
    negative_scores: scores of texts without the watermark; the threshold is the one only their share `fpr` exceeds."""
    threshold = np.quantile(negative_scores, 1 - fpr, method="higher")
    return (scores > threshold).mean()


def summary_row(group: str, texts: pd.DataFrame, null_scores: pd.Series) -> dict:
    """texts: the result rows (score) of this group.
    null_scores: detection scores of the null texts."""
    scores = minus_log10(texts.p_value)
    row = {"group": group, "n_texts": len(texts)}
    row["mean_tokens"] = texts.n_tokens.mean()
    row["scored_share"] = texts.n_scored.sum() / texts.n_tokens.sum()
    for fpr in NOMINAL_FPRS:
        row[f"p<{fpr:g}"] = (texts.p_value < fpr).mean()
    for fpr in NULL_FPRS:
        row[f"tpr_at_null_{fpr:g}"] = share_above_threshold(scores, null_scores, fpr)
    if group != "null":  # the null is scored under no wrong keys
        wrong_p_values = np.concatenate(texts.wrong_key_p_values.tolist())
        row["wrong_keys_p<0.01"] = (wrong_p_values < 0.01).mean()
        for fpr in NULL_FPRS:
            row[f"tpr_at_wrong_keys_{fpr:g}"] = share_above_threshold(scores, minus_log10(wrong_p_values), fpr)
    row["median_p"] = texts.p_value.median()
    return row


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    null_scores = minus_log10(results[results.group == "null"].p_value)
    rows = []
    for group, texts in results.groupby("group", sort=False):
        rows.append(summary_row(group, texts, null_scores))
    return pd.DataFrame(rows)


def main():
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    victim = read_corpus("victim", ["text_id", "text", "held_out"])
    scores = [score(victim[victim.held_out], "genuine", tokenizer, WRONG_KEYS)]
    for config, texts in pd.read_parquet(sorted((SPOOFING / "spoofed").glob("*.parquet"))).groupby("config", sort=False):
        scores.append(score(texts, config, tokenizer, WRONG_KEYS))
    # the null (30k texts) gets no wrong keys: under VICTIM_KEY it already is a wrong-key score of natural text
    scores.append(score(read_watermarked(["text_id", "text"]), "null", tokenizer, []))
    results = pd.concat(scores, ignore_index=True)
    results.to_parquet(SPOOFING / "detection.parquet")

    summary = summarize(results)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(summary.to_string(index=False))
    null = results[results.group == "null"]
    print(f"null p-values vs uniform: KS p {kstest(null.p_value, 'uniform').pvalue:.3g}")


if __name__ == "__main__":
    main()
