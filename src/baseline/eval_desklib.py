import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from baseline.desklib import MODEL_ID, detect
from common import DATA, RESULTS, auroc, tpr_at_fpr
from data.observer_data import read_index, select_texts
from model.train import BALANCED, CLASSES

SCORES = DATA / "desklib_scores.csv"  # delete to rescore
SUMMARY = RESULTS / "desklib_summary.csv"
THRESHOLD = 0.5
BATCH = 8  # 16 texts of 1024 tokens run out of memory in the fp32 attention (8 GB)


def score_all(index):
    scores = []
    for start in range(0, len(index), BATCH):
        scores += detect(index.text.iloc[start:start + BATCH])
        print(f"{len(scores)}/{len(index)} texts scored", end="\r")
    print()
    return index[["text_id", "group"]].assign(score=scores)


def test_scores():
    """Scores of the Mamba classifier's test texts (same selection as model/train.py); scores them if SCORES is missing."""
    test = select_texts(read_index(CLASSES, text=True), "test", BALANCED)
    if not SCORES.exists():
        score_all(test).to_csv(SCORES, index=False)
    scores = test[["text_id", "group", "url"]].merge(pd.read_csv(SCORES)[["text_id", "group", "score"]], on=["text_id", "group"])
    assert len(scores) == len(test), f"{SCORES} lacks some test texts: delete it to rescore"
    return scores


def report(scores):
    """Per generator and all machine pooled vs human, printed and written to SUMMARY."""
    rows = []
    for generator in [*CLASSES[1:], "all machine"]:
        y = (scores.group != "human") if generator == "all machine" else (scores.group == generator)
        texts = y | (scores.group == "human")
        y, s = y[texts].to_numpy().astype(int), scores.score[texts].to_numpy()
        rows.append(dict(machine=generator, n_machine=y.sum(), n_human=(1 - y).sum(), auroc=auroc(y, s),
                         tpr_at_1pct_fpr=tpr_at_fpr(y, s, 0.01), tpr_at_01pct_fpr=tpr_at_fpr(y, s, 0.001),
                         tpr_at_threshold=(s[y == 1] >= THRESHOLD).mean(), fpr_at_threshold=(s[y == 0] >= THRESHOLD).mean()))
    summary = pd.DataFrame(rows)
    print(f"\ntest texts, machine vs human (threshold {THRESHOLD}):")
    print(summary.round(4).to_string(index=False))
    summary.to_csv(SUMMARY, index=False)
    print(SUMMARY)


def main():
    scores = test_scores()
    print(MODEL_ID)
    for group, group_scores in scores.groupby("group").score:
        print(f"  {group:9s} score median {group_scores.median():.4f}, 1st-99th percentile {np.quantile(group_scores, 0.01):.4f} - {np.quantile(group_scores, 0.99):.4f}")
    report(scores)


if __name__ == "__main__":
    main()
