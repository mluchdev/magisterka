import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from baseline.binoculars import OBSERVER, PERFORMER, binoculars_scores
from common import DATA, RESULTS, auroc, tpr_at_fpr
from data.observer_data import data_names, eval_sets, read_index, select_texts
from model.train import BALANCED, CLASSES

SCORES = DATA / "binoculars_scores.csv"  # delete to rescore
SUMMARY = RESULTS / "binoculars_summary.csv"


def score_all(index):
    """One text per forward pass: in a padded batch the scores shift by ~1e-4 (bf16)."""
    scores = []
    for text in index.text:
        scores += binoculars_scores([text])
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
    return scores.assign(data=data_names(scores))


def report(scores):
    """Per generator and all machine pooled vs human (machine score = -binoculars), printed and written to SUMMARY."""
    rows = []
    for data, subset in eval_sets(scores).items():
        generators = [name for name in CLASSES[1:] if name in set(subset.group)]  # topics has no Opus
        for generator in [*generators, "all machine"]:
            y = (subset.group != "human") if generator == "all machine" else (subset.group == generator)
            texts = y | (subset.group == "human")
            y, s = y[texts].to_numpy().astype(int), -subset.score[texts].to_numpy()
            rows.append(dict(data=data, machine=generator, n_machine=y.sum(), n_human=(1 - y).sum(), auroc=auroc(y, s),
                             tpr_at_1pct_fpr=tpr_at_fpr(y, s, 0.01), tpr_at_01pct_fpr=tpr_at_fpr(y, s, 0.001)))
    summary = pd.DataFrame(rows)
    print("\ntest texts, machine vs human:")
    print(summary.round(4).to_string(index=False))
    summary.to_csv(SUMMARY, index=False)
    print(SUMMARY)


def main():
    scores = test_scores()
    print(f"observer {OBSERVER}, performer {PERFORMER}")
    for (data, group), group_scores in scores.groupby(["data", "group"]).score:
        print(f"  {data:8s} {group:9s} binoculars median {group_scores.median():.4f}, 1st-99th percentile {group_scores.quantile(0.01):.4f} - {group_scores.quantile(0.99):.4f}")
    report(scores)


if __name__ == "__main__":
    main()
