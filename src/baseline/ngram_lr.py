import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import auroc, tpr_at_fpr
from data.observer_data import data_names, eval_sets, read_index, select_texts
from model.train import BALANCED, CLASSES

FEATURES = {
    "word 1-2-grams": dict(analyzer="word", ngram_range=(1, 2)),
    "char 1-4-grams": dict(analyzer="char", ngram_range=(1, 4)),
}
MAX_FEATURES = 500_000
C = 10  # inverse L2 strength


def without_header(texts):
    """News texts start with "title\n\ndate\n\n"; the other texts have no header."""
    return [text.split("\n\n", 2)[2] if data == "otb" else text for text, data in zip(texts.text, data_names(texts))]


def report(test, log_probabilities, predicted):
    scores = test.assign(predicted=predicted, data=data_names(test))
    for name, subset in eval_sets(scores).items():
        print(f"\n{name}: one-vs-rest (score log P(class))")
        rows = []
        for group in [group for group in CLASSES if group in set(subset.group)]:
            is_class = (subset.group == group).to_numpy().astype(int)
            score = log_probabilities.loc[subset.index, group].to_numpy()
            rows.append({"class": group, "n": is_class.sum(), "auroc": auroc(is_class, score),
                         "tpr@1%": tpr_at_fpr(is_class, score, 0.01), "tpr@0.1%": tpr_at_fpr(is_class, score, 0.001),
                         "recall": (subset.predicted[is_class == 1] == group).mean()})
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        counts = pd.crosstab(subset.group, subset.predicted).reindex(index=[g for g in CLASSES if g in set(subset.group)], columns=CLASSES, fill_value=0)
        percents = counts.div(counts.sum(axis=1), axis=0) * 100
        print("rows = true class, columns = assigned class, count (% of the true class's texts)")
        print(counts.astype(str).add(percents.map(lambda value: f" ({value:.1f}%)")).to_string())
        recalls = [percents.loc[group, group] / 100 for group in percents.index]
        print(f"accuracy {(subset.group == subset.predicted).mean():.4f}, balanced accuracy {np.mean(recalls):.4f}")


def main():
    train = select_texts(read_index(CLASSES, text=True), "train", BALANCED)
    test = select_texts(read_index(CLASSES, text=True), "test", BALANCED)
    train_texts, test_texts = without_header(train), without_header(test)
    for name, settings in FEATURES.items():
        vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=MAX_FEATURES, lowercase=False, dtype=np.float32, **settings)
        model = LogisticRegression(C=C, max_iter=300).fit(vectorizer.fit_transform(train_texts), train.group)
        log_probabilities = pd.DataFrame(model.predict_log_proba(vectorizer.transform(test_texts)), columns=model.classes_, index=test.index)
        print(f"\n===== {name}: {len(train)} train texts, {len(test)} test texts =====")
        report(test, log_probabilities, log_probabilities.idxmax(axis=1))


if __name__ == "__main__":
    main()
