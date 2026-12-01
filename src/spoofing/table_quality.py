import sys
from pathlib import Path

import pandas as pd
import torch
import transformers
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from spoofing.commons import STUDENT
from spoofing.ews import EWSTable
from spoofing.oracle import TrueSignal

TABLES = {"ditto (M_S vs M_O)": DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews.pt", "counts (victim texts vs M_O)": DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews_counts.pt"}
DEVICE = torch.device("cuda")


def compare(name: str, table: EWSTable, signal: TrueSignal) -> dict:
    """How well the local entries d1(u, v) of a table predict the true mean g of (u, v).

    name: label of the table in the output."""
    previous = table.prefixes.repeat_interleave(table.tokens.shape[1])  # every u once for each of its 50 tokens v
    following = table.tokens.flatten()
    values, known = signal.pairs(previous.to(DEVICE), following.to(DEVICE))
    values, known = values.cpu(), known.cpu()
    d1 = table.values.flatten()[known]
    mean_g = values[known] + 0.5
    boosted = d1 > 0
    boosted_g, other_g = mean_g[boosted], mean_g[~boosted]
    return {"table": name,
            "entries": known.numel(),
            "known_share": known.float().mean().item(),
            "boosted": int(boosted.sum()),
            "mean_g_boosted": boosted_g.mean().item(),
            "mean_g_not_boosted": other_g.mean().item(),
            "boosted_share_g_above_half": (boosted_g > 0.5).float().mean().item(),
            "not_boosted_share_g_above_half": (other_g > 0.5).float().mean().item(),
            "spearman_d1_mean_g": spearmanr(d1.numpy(), mean_g.numpy()).statistic}


def main():
    tokenizer = transformers.AutoTokenizer.from_pretrained(STUDENT)
    vocab = len(EWSTable.load(TABLES["ditto (M_S vs M_O)"]).d0)  # the student's vocabulary size
    signal = TrueSignal(tokenizer, vocab, DEVICE)
    rows = []
    for name, path in TABLES.items():
        rows.append(compare(name, EWSTable.load(path), signal))
    print(pd.DataFrame(rows).T.to_string(header=False))


if __name__ == "__main__":
    main()
