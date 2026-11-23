import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from scipy.stats import kstest

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import OBSERVER_MODEL
from data.spoof_data import SPOOFING, VICTIM_KEY, read_spoofed, read_victim
from data.watermark_data import read_watermarked
from synthid.watermark import NGRAM_LEN, p_values

DEVICE = torch.device("cpu")  # detection runs no model: it only hashes token ids (Threefry), so the CPU is enough
FPRS = [0.01, 0.001]


def score(texts: pd.DataFrame, group: str, tokenizer) -> pd.DataFrame:
    """Per text, re-tokenized with Nemotron's tokenizer: SynthID p-value with VICTIM_KEY (texts under NGRAM_LEN tokens left out)."""
    rows = []
    for row in texts.itertuples():
        ids = tokenizer(row.text, add_special_tokens=False).input_ids
        if len(ids) >= NGRAM_LEN:
            rows.append({"text_id": row.text_id, "group": group, "n_tokens": len(ids),
                         "p_value": p_values(torch.tensor([ids], device=DEVICE), VICTIM_KEY)[0]})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    null_scores = -np.log10(results[results.group == "null"].p_value.clip(lower=1e-300))
    thresholds = {fpr: np.quantile(null_scores, 1 - fpr, method="higher") for fpr in FPRS}
    summary = []
    for group, texts in results.groupby("group", sort=False):
        scores = -np.log10(texts.p_value.clip(lower=1e-300))
        summary.append({"group": group, "n_texts": len(texts), "mean_tokens": texts.n_tokens.mean(), "p<0.01": (texts.p_value < 0.01).mean(), "median_p": texts.p_value.median(), **{f"tpr_at_{fpr:.1%}fpr": (scores > threshold).mean() for fpr, threshold in thresholds.items()}})
    return pd.DataFrame(summary)


def main():
    """Score genuine (held-out victim texts), the student configurations and null (the news database: none carries VICTIM_KEY)
    with VICTIM_KEY -> data/spoofing/detection.parquet and summary.csv; printed."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    victim = read_victim(["text_id", "text", "held_out"])
    results = pd.concat([score(victim[victim.held_out], "genuine", tokenizer), *[score(texts, config, tokenizer) for config, texts in read_spoofed().groupby("config", sort=False)],
                         score(read_watermarked(["text_id", "text"]), "null", tokenizer)], ignore_index=True)
    results.to_parquet(SPOOFING / "detection.parquet")
    summary = summarize(results)
    summary.to_csv(SPOOFING / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.3g}".format):
        print(summary.to_string(index=False))
    print(f"null p-values vs uniform: KS p {kstest(results[results.group == 'null'].p_value, 'uniform').pvalue:.3g}")


if __name__ == "__main__":
    main()
