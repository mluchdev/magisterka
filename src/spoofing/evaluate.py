import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from scipy.stats import kstest

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA, OBSERVER_MODEL
from data.watermark_data import read_watermarked
from spoofing.commons import VICTIM_KEY, WATERMARK_NGRAM, read_victim
from synthid.watermark import HISTORY, p_values, processor

DEVICE = torch.device("cpu")
NOMINAL_FPRS = [0.1, 0.01, 0.001]  # the DITTO paper's "TPR@FPR": share of texts with p below the FPR
NULL_FPRS = [0.01, 0.001]  # TPR at the threshold that only this share of the null texts exceeds
MEAN_THRESHOLD = 0.52  # DITTO repo's mean detector: watermarked if the mean g-value is above this
# detector -> library context_history_size: repeats_skipped = library default (a context seen before is not scored);
# repeats_scored = every position, as the DITTO repo detects ("distortionary"): a text that loops counts the same pair again and again
DETECTORS = {"repeats_skipped": HISTORY, "repeats_scored": 0}
# keys that never watermarked anything: how often a detector flags a group's texts under them is its false-positive rate on
# exactly those texts (loops included), and the 1% / 0.1% quantile of their scores is a threshold calibrated on them
WRONG_KEYS = [VICTIM_KEY + k for k in range(1, 6)]


def p_value(ids: torch.Tensor, key: int, history: int) -> float:
    return p_values(ids, key, WATERMARK_NGRAM, history)[0]


def detect(ids: torch.Tensor, history: int, wrong_keys: list[int]) -> dict:
    """The library detector on one text.

    ids: (1, tokens) the text in the victim's tokens.
    history: a context seen among the last `history` contexts is not scored; 0 = every position is.
    wrong_keys: keys that watermarked nothing, as a false-positive check."""
    g_values, mask = processor(VICTIM_KEY, DEVICE, WATERMARK_NGRAM, history).compute_g_values_and_mask(ids, eos_token_id=-1)
    n_scored = mask.sum()
    n_ones = (g_values[0] * mask[0, :, None]).sum()
    wrong_key_p_values = []
    for key in wrong_keys:
        wrong_key_p_values.append(p_value(ids, key, history))
    return {"n_scored": int(n_scored), "mean_g": float(n_ones / (n_scored * g_values.shape[-1])),
            "p_value": p_value(ids, VICTIM_KEY, history), "wrong_key_p_values": wrong_key_p_values}


def score(texts: pd.DataFrame, group: str, tokenizer, wrong_keys: list[int]) -> pd.DataFrame:
    """One result row per text and detector.

    texts: rows with text_id and text.
    group: name under which these texts appear in the results.
    tokenizer: the victim's."""
    rows = []
    for row in texts.itertuples():
        ids = torch.tensor([tokenizer(row.text, add_special_tokens=False).input_ids], device=DEVICE)
        if ids.shape[1] < WATERMARK_NGRAM:
            continue
        for detector, history in DETECTORS.items():
            text = {"text_id": row.text_id, "group": group, "detector": detector, "n_tokens": ids.shape[1]}
            rows.append(text | detect(ids, history, wrong_keys))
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


def summary_row(detector: str, group: str, texts: pd.DataFrame, null_scores: pd.Series) -> dict:
    """texts: the result rows (score) of this detector and group.
    null_scores: detection scores of the null texts under the same detector."""
    scores = minus_log10(texts.p_value)
    row = {"detector": detector, "group": group, "n_texts": len(texts)}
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
    row[f"mean_g>{MEAN_THRESHOLD}"] = (texts.mean_g > MEAN_THRESHOLD).mean()
    row["median_p"] = texts.p_value.median()
    return row


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for detector, by_detector in results.groupby("detector", sort=False):
        null_scores = minus_log10(by_detector[by_detector.group == "null"].p_value)
        for group, texts in by_detector.groupby("group", sort=False):
            rows.append(summary_row(detector, group, texts, null_scores))
    return pd.DataFrame(rows)


def main():
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    victim = read_victim(["text_id", "text", "held_out"])
    scores = [score(victim[victim.held_out], "genuine", tokenizer, WRONG_KEYS)]
    for config, texts in pd.read_parquet(sorted((DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/spoofed").glob("*.parquet"))).groupby("config", sort=False):
        scores.append(score(texts, config, tokenizer, WRONG_KEYS))
    # the null (30k texts) gets no wrong keys: under VICTIM_KEY it already is a wrong-key score of natural text
    scores.append(score(read_watermarked(["text_id", "text"]), "null", tokenizer, []))
    results = pd.concat(scores, ignore_index=True)
    results.to_parquet(DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/detection.parquet")

    summary = summarize(results)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(summary.to_string(index=False))
    for detector, by_detector in results.groupby("detector", sort=False):
        null = by_detector[by_detector.group == "null"]
        ks_p_value = kstest(null.p_value, "uniform").pvalue
        print(f"{detector}: null p-values vs uniform: KS p {ks_p_value:.3g}")


if __name__ == "__main__":
    main()
