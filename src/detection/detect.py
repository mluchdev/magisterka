import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from attack.raid import ATTACKS
from common import OBSERVER_MODEL, auroc, tpr_at_fpr
from data.watermark_data import ATTACKED_RESULTS, RETRANSLATION, read_watermarked, surviving
from detection.attack_texts import OUT, RANDOM_NAMES, STACK_NAMES
from synthid.watermark import p_values

MIN_TOKENS = 100  # the per-temperature table only counts watermarked texts at least this long (originally)


def detect(attacked: pd.DataFrame, originals: pd.DataFrame, tokenizer, device) -> pd.DataFrame:
    """Per attacked text: its tokens (re-tokenized), SynthID p-value with the original's key, share of surviving watermarked 5-grams."""
    rows = []
    for row in attacked.merge(originals, on="text_id").itertuples():
        ids = tokenizer(row.text, add_special_tokens=False).input_ids
        rows.append({"text_id": row.text_id, "prompt_id": row.prompt_id, "source": row.source, "watermarked": row.watermarked, "temperature": row.temperature, "n_edits": row.n_edits, "original_tokens": len(row.token_ids), "n_tokens": len(ids), "p_value": p_values(torch.tensor([ids], device=device), int(row.key))[0], "surviving": surviving(row, ids)})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One row per attack: watermarked texts (positives) vs twins under the same attack (negatives), score = -log10 p; human texts (with the pair's key) only give their own false-positive share."""
    summary = []
    for name, attacked in results.groupby("attack", sort=False):
        group, humans = attacked[attacked.source != "human"], attacked[attacked.source == "human"]
        is_watermarked = group.watermarked.to_numpy().astype(int)
        score = -np.log10(group.p_value.clip(lower=1e-300).to_numpy())
        watermarked, twins = group[group.watermarked], group[~group.watermarked]
        has_twins = len(twins) > 0  # retranslation_zh holds only watermarked texts: no negatives for AUROC/TPR, they stay NaN
        summary.append({"attack": name, "auroc": auroc(is_watermarked, score) if has_twins else np.nan,
                        "tpr_at_1%fpr": tpr_at_fpr(is_watermarked, score, 0.01) if has_twins else np.nan,
                        "tpr_at_0.1%fpr": tpr_at_fpr(is_watermarked, score, 0.001) if has_twins else np.nan,
                        "watermarked_p<0.01": (watermarked.p_value < 0.01).mean(), "twins_p<0.01": (twins.p_value < 0.01).mean(),
                        "humans_p<0.01": (humans.p_value < 0.01).mean(),
                        "watermarked_median_p": watermarked.p_value.median(), "watermarked_surviving": watermarked.surviving.mean(),
                        "mean_edits": group.n_edits.mean()})
    return pd.DataFrame(summary)


def main():
    """Detect the watermark in every attacked text of OUT -> detection.parquet + summary CSVs, printed."""
    device = torch.device("cuda")
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    originals = read_watermarked(["text_id", "prompt_id", "source", "watermarked", "temperature", "key", "token_ids", "scored"])
    originals = originals[originals.scored.map(len) > 0]  # texts under 5 tokens: nothing the detector can score, survival undefined
    results = pd.concat([detect(pd.read_parquet(OUT / f"{name}.parquet"), originals, tokenizer, device).assign(attack=name)
                         for name in [*ATTACKS, RETRANSLATION, *STACK_NAMES, *RANDOM_NAMES] if (OUT / f"{name}.parquet").exists()])
    results.to_parquet(OUT / "detection.parquet")
    summary = summarize(results)
    long_watermarked = results[results.watermarked & (results.original_tokens >= MIN_TOKENS)]
    by_temperature = long_watermarked.groupby(["attack", "temperature"], sort=False).p_value.agg(
        detected=lambda p: (p < 0.01).mean(), median_p="median").unstack().sort_index(axis=1)
    ATTACKED_RESULTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(ATTACKED_RESULTS / "summary.csv", index=False)
    by_temperature.to_csv(ATTACKED_RESULTS / "summary_temperature.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.3g}".format):
        print(summary.to_string(index=False), f"\n\nwatermarked texts >= {MIN_TOKENS} tokens, p < 0.01 share and median p:\n", by_temperature)


if __name__ == "__main__":
    main()
