import sys
from pathlib import Path

import numpy as np
import pandas as pd

# must precede the kev imports (kev_finetune.py relies on it too)
sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
sys.path.insert(0, str(Path(__file__).parent / "kev"))  # the Kev repo, imported as `kev`
from common import RESULTS, auroc, tpr_at_fpr
from data.observer_data import data_names, eval_sets, read_index, select_texts
from kev.model import training_context, user_tokens
from kev.predictors import LocalPredictor
from model.train import BALANCED, CLASSES

# released checkpoint or a fine-tuned run directory, e.g. "data/models/kev_origin"
RUN = "data/models/kev_origin_news_mt_bench"
MACHINE_QUESTION = "Was this text written by an AI language model rather than a human?"
AUTHOR_QUESTION = "Which model (or human) wrote this text?"
# class -> option shown to Kev
AUTHORS = {"human": "Human", "Sol": "ChatGPT-6.2 Sol", "DeepSeek": "DeepSeek-V4.1-1017", "Opus": "Claude Opus 5.5"}
MAX_TOKENS = 1024
# extra room for re-tokenization drift after the cut
CONTEXT = training_context(MAX_TOKENS + 64)
SUMMARY = RESULTS / f"kev_{Path(RUN).name}_summary.csv"


def record(tok, text, group):
    """Kev request for the first MAX_TOKENS tokens of a text, with both questions labelled."""
    text = tok.decode(user_tokens(tok, text)[:MAX_TOKENS])
    machine = {"type": "noul", "instructions": MACHINE_QUESTION,
               "label": group != "human", "src": "origin_noul"}
    options = {name: None for name in AUTHORS.values()}
    author = {"type": "choice", "instructions": AUTHOR_QUESTION, "criteria": options,
              "label": AUTHORS[group], "src": "origin_author"}
    return {"state": text, "questions": {"machine": machine, "author": author}}


def score_all(predictor, index):
    """Per text: machine_score = log P(yes) - log P(no); author_score = log P(any generator) - log P(Human);
    author = the class with the highest author logit."""
    rows = []
    for text, group in zip(index.text, index.group):
        logits = predictor(record(predictor.tok, text, group))["logits"]

        machine_score = logits["machine"]["true"] - logits["machine"]["false"]

        author_logits = {author: logits["author"][name] for author, name in AUTHORS.items()}
        generator_logits = [logit for author, logit in author_logits.items() if author != "human"]
        author_score = np.logaddexp.reduce(generator_logits) - author_logits["human"]
        author = max(author_logits, key=author_logits.get)

        rows.append({"machine_score": machine_score, "author_score": author_score, "author": author})
        print(f"{len(rows)}/{len(index)} texts scored", end="\r")
    print()
    return index[["text_id", "group"]].assign(data=data_names(index)).join(pd.DataFrame(rows, index=index.index))


def report(scores):
    """Per data set and question: each generator and all machine pooled vs human (threshold score 0 = P(machine) 0.5),
    printed and written to SUMMARY; then the author question's confusion matrix per data set."""
    rows = []
    for data, subset in eval_sets(scores).items():
        for question in ["machine", "author"]:
            generators = [name for name in CLASSES[1:] if name in set(subset.group)]  # topics has no Opus
            for generator in [*generators, "all machine"]:
                if generator == "all machine":
                    is_machine = subset.group != "human"
                else:
                    is_machine = subset.group == generator
                compared = is_machine | (subset.group == "human")
                is_machine = is_machine[compared].to_numpy().astype(int)
                score = subset[f"{question}_score"][compared].to_numpy()
                rows.append({"data": data, "question": question, "machine": generator,
                             "n_machine": is_machine.sum(), "n_human": (1 - is_machine).sum(),
                             "auroc": auroc(is_machine, score),
                             "tpr_at_1pct_fpr": tpr_at_fpr(is_machine, score, 0.01),
                             "tpr_at_01pct_fpr": tpr_at_fpr(is_machine, score, 0.001),
                             "tpr_at_threshold": (score[is_machine == 1] >= 0).mean(),
                             "fpr_at_threshold": (score[is_machine == 0] >= 0).mean()})
    summary = pd.DataFrame(rows)
    print("\ntest texts, machine vs human (threshold P(machine) 0.5):")
    print(summary.round(4).to_string(index=False))
    summary.to_csv(SUMMARY, index=False)
    print(SUMMARY)

    for data, subset in scores.groupby("data"):
        print(f"\n{data}: author question, rows = true class, columns = argmax answer:")
        print(pd.crosstab(subset.group, subset.author).to_string())
        print(f"accuracy {(subset.group == subset.author).mean():.4f}")


def main():
    test = select_texts(read_index(CLASSES, text=True), "test", BALANCED)
    predictor = LocalPredictor(RUN, "cuda", context=CONTEXT)
    scores = score_all(predictor, test)
    print(RUN)
    for question in ["machine", "author"]:
        for (data, group), group_scores in scores.groupby(["data", "group"])[f"{question}_score"]:
            low, high = np.quantile(group_scores, [0.01, 0.99])
            print(f"  {question:7s} {data:8s} {group:9s} median {group_scores.median():.4f}, 1st-99th percentile {low:.4f} - {high:.4f}")
    report(scores)


if __name__ == "__main__":
    main()
