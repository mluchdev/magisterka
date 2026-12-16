import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# must precede the kev imports (kev_finetune.py relies on it too)
sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
sys.path.insert(0, str(Path(__file__).parent / "kev"))  # the Kev repo, imported as `kev`
from common import RESULTS, auroc, roc, tpr_at_fpr
from data.observer_data import data_names, eval_sets, read_index, select_texts
from kev.model import training_context, user_tokens
from kev.predictors import LocalPredictor
from model.train import BALANCED, CLASSES

# released checkpoint or a fine-tuned run directory, e.g. "data/models/kev_origin"
RUN = "data/models/kev_origin_long_sol"
MACHINE_QUESTION = "Was this text written by an AI language model rather than a human?"
AUTHOR_QUESTION = "Which model (or human) wrote this text?"
# class -> option shown to Kev
AUTHORS = {"human": "Human", "Sol": "ChatGPT-6.2 Sol", "DeepSeek": "DeepSeek-V4.1-1017", "Opus": "Claude Opus 5.5"}
MAX_TOKENS = 1024
# extra room for re-tokenization drift after the cut
CONTEXT = training_context(MAX_TOKENS + 64)
SUMMARY = RESULTS / "kev_summary_test.csv"
ROC_PATH = RESULTS / "kev_roc_test.png"
CONFUSION_PATH = RESULTS / "kev_confusion_matrix_test.png"
FIGURE_SETS = {"papers": "Papers", "rest": "Rest (no Opus)", "mix": "Mix"}  # set name -> panel title
COLORS = {"human": "#2a78d6", "DeepSeek": "#eb6834", "Sol": "#2f9e6e", "Opus": "#8a5cc7"}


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
    """Per text: log P(class) of the author question (softmax over the AUTHORS options) and the argmax class."""
    rows = []
    for text, group in zip(index.text, index.group):
        author_logits = predictor(record(predictor.tok, text, group))["logits"]["author"]
        logits = np.array([author_logits[AUTHORS[name]] for name in CLASSES])
        log_probabilities = logits - np.logaddexp.reduce(logits)
        row = {f"logp_{name}": value for name, value in zip(CLASSES, log_probabilities)}
        row["predicted"] = CLASSES[int(np.argmax(logits))]
        rows.append(row)
        print(f"{len(rows)}/{len(index)} texts scored", end="\r")
    print()
    return index[["text_id", "group"]].assign(data=data_names(index)).join(pd.DataFrame(rows, index=index.index))


def one_vs_rest(subset, name):
    """Class `name` against every other text (human and the other generators); score = log P(name)."""
    is_class = (subset.group == name).to_numpy().astype(int)
    score = subset[f"logp_{name}"].to_numpy()
    assigned = (subset.predicted == name).to_numpy()
    return is_class, score, assigned


def report(scores):
    """Per data set: one-vs-rest metrics per class -> SUMMARY, confusion matrix (count, % of the true class's texts)."""
    rows = []
    for data, subset in eval_sets(scores).items():
        for name in [name for name in CLASSES if name in set(subset.group)]:  # rest has no Opus texts
            is_class, score, assigned = one_vs_rest(subset, name)
            rows.append({"data": data, "class": name, "n_class": is_class.sum(), "n_rest": (1 - is_class).sum(),
                         "auroc": auroc(is_class, score),
                         "tpr_at_1pct_fpr": tpr_at_fpr(is_class, score, 0.01),
                         "tpr_at_01pct_fpr": tpr_at_fpr(is_class, score, 0.001),
                         "tpr_at_argmax": assigned[is_class == 1].mean(),
                         "fpr_at_argmax": assigned[is_class == 0].mean()})
    summary = pd.DataFrame(rows)
    print("\ntest texts, each class vs all other texts (score log P(class); argmax = assigned class):")
    print(summary.round(4).to_string(index=False))
    summary.to_csv(SUMMARY, index=False)
    print(SUMMARY)

    for data, subset in eval_sets(scores).items():
        counts, percents = confusion(subset)
        print(f"\n{data}: rows = true class, columns = assigned class, count (% of the true class's texts)")
        print(counts.astype(str).add(percents.map(lambda value: f" ({value:.1f}%)")).to_string())
        recalls = [percents.loc[name, name] / 100 for name in percents.index]
        print(f"accuracy {(subset.group == subset.predicted).mean():.4f}, balanced accuracy {np.mean(recalls):.4f}")


def confusion(subset):
    true_classes = [name for name in CLASSES if name in set(subset.group)]
    counts = pd.crosstab(subset.group, subset.predicted).reindex(index=true_classes, columns=CLASSES, fill_value=0)
    return counts, counts.div(counts.sum(axis=1), axis=0) * 100


def plot(scores):
    sets = eval_sets(scores)
    mix = sets["mix"]
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    for name in [name for name in CLASSES if name in set(mix.group)]:
        is_class, score, _ = one_vs_rest(mix, name)
        fpr, tpr = roc(is_class, score)
        label = f"{name} (AUROC {auroc(is_class, score):.3f}, TPR@1% {tpr_at_fpr(is_class, score, 0.01):.3f})"
        axis.plot(fpr, tpr, color=COLORS[name], label=label)
    axis.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
    axis.set(title="Kev ROC, Mix test set", xlabel="FPR (other texts assigned to the class)", ylabel="TPR")
    axis.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(ROC_PATH, dpi=150)

    figure, axes = plt.subplots(1, len(FIGURE_SETS), figsize=(5.5 * len(FIGURE_SETS), 4.8))
    for (data, title), axis in zip(FIGURE_SETS.items(), axes):
        subset = sets[data]
        counts, percents = confusion(subset)
        axis.imshow(percents.to_numpy(), cmap="Blues", vmin=0, vmax=100)
        for row, true_class in enumerate(counts.index):
            for column, assigned_class in enumerate(counts.columns):
                percent = percents.loc[true_class, assigned_class]
                axis.text(column, row, f"{counts.loc[true_class, assigned_class]}\n{percent:.1f}%", ha="center",
                          va="center", fontsize=9, color="white" if percent > 60 else "black")
        axis.set_xticks(range(len(CLASSES)), CLASSES)
        axis.set_yticks(range(len(counts.index)), counts.index)
        axis.set_xlabel("assigned class")
        axis.set_ylabel("true class")
        axis.set_title(f"{title} (accuracy {(subset.group == subset.predicted).mean():.3f})")
        axis.grid(False)
    figure.suptitle(f"Kev {Path(RUN).name}, test texts")
    figure.tight_layout()
    figure.savefig(CONFUSION_PATH, dpi=150)
    print(ROC_PATH, CONFUSION_PATH)


def main():
    test = select_texts(read_index(CLASSES, text=True), "test", BALANCED)
    predictor = LocalPredictor(RUN, "cuda", context=CONTEXT)
    scores = score_all(predictor, test)
    print(RUN)
    report(scores)
    plot(scores)


if __name__ == "__main__":
    main()
