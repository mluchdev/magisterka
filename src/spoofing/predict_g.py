import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import auroc
from spoofing.commons import (ATTACKER, CORPORA, VICTIM_TEMPERATURE, WATERMARK_HISTORY, WATERMARK_NGRAM, read_corpus, texts_folder,
                              tokens_folder, training_texts)
from spoofing.victim_texts import g_bits, victim_ids_of_llama_tokens
from synthid.watermark import DEPTH, TOP_K, processor

LLAMA_VOCAB = 128_256
LEARN_CORPUS = "known"  # the constants (the model) are learned here, with labels under the attacker's own key
APPLY_CORPUS = "victim"  # and applied here unchanged; the victim key only labels the evaluation
WRONG_KEY = CORPORA[APPLY_CORPUS].key + 1  # control: made none of the texts
POSITION_SHARE = 0.05  # positions whose top-40 candidates become rows (all positions would give ~200M rows)
TEST_PERCENT = 20  # distinct pairs of the learning corpus held out for the same-key evaluation
SEED = 0
TOP_SHARE = 0.1
G_CHUNK = 200_000
CLIP = 2  # Jovanović et al. 2024: score = min(ratio, c) / c with c = 2
MIN_COUNT = 5  # Jovanović et al. discard pairs seen "a very small number" of times; the paper gives no number
MODEL = {"max_iter": 200, "learning_rate": 0.1, "min_samples_leaf": 200, "early_stopping": False, "random_state": 0}
POSITION_FEATURES = ["logprob", "p", "rank", "entropy", "top1"]
PAIR_FEATURES = ["pair_count", "prefix_count", "expected", "enrichment", "mean_pair_p"]
GLOBAL_FEATURES = ["token_count", "token_expected", "token_enrichment"]
FEATURES = POSITION_FEATURES + PAIR_FEATURES + GLOBAL_FEATURES
# the same model trained on parts of the features: how much of g each part explains
FEATURE_SETS = {"N(u,v), E(u,v)": ["pair_count", "expected"],
                "pair features": PAIR_FEATURES,
                "pair + global features": PAIR_FEATURES + GLOBAL_FEATURES,
                "Llama p at the position": POSITION_FEATURES,
                "all": FEATURES}
PAIR_COUNT_BINS = [0, 1, 2, 5, 20, 100, np.inf]  # N(u, v) ranges for the breakdown; 0 = a candidate never seen after u


@dataclass
class Statistics:
    """Key-free counts of a corpus in Llama tokens: u = previous token, v = next token, h = the text before v."""
    pairs: pd.Index  # pair_key(u, v) of every pair seen in the texts or among Llama's top-40 after u
    pair_count: np.ndarray  # N(u, v), per entry of pairs
    expected: np.ndarray  # E(u, v) = sum of Llama's p(v | h) over the positions after u, per entry of pairs
    prefix_count: np.ndarray  # (LLAMA_VOCAB,) N(u): how often u is followed by anything
    token_count: np.ndarray  # (LLAMA_VOCAB,) N(v): how often v follows anything
    token_expected: np.ndarray  # (LLAMA_VOCAB,) E(v) = sum of p(v | h) over all positions


def shards(corpus: str) -> list[Path]:
    return sorted(tokens_folder(corpus).glob("shard_*.parquet"))


def wanted_texts(corpus: str) -> set[str]:
    return set(training_texts(read_corpus(corpus, ["text_id", "text", "held_out", "finish_reason"])).text_id)


def pair_key(previous: np.ndarray, token: np.ndarray) -> np.ndarray:
    return previous.astype(np.int64) * LLAMA_VOCAB + token


def sampling_probabilities(top_logprobs: np.ndarray) -> np.ndarray:
    """Llama's top-40 at VICTIM_TEMPERATURE, renormalised: (positions, TOP_K)."""
    scaled = top_logprobs.reshape(-1, TOP_K).astype(np.float64) / VICTIM_TEMPERATURE
    return np.exp(scaled - np.logaddexp.reduce(scaled, axis=1, keepdims=True))


def corpus_statistics(corpus: str) -> Statistics:
    wanted = wanted_texts(corpus)
    observed, expected_parts = [], []
    prefix_count = np.zeros(LLAMA_VOCAB)
    token_count = np.zeros(LLAMA_VOCAB)
    token_expected = np.zeros(LLAMA_VOCAB)
    for shard in shards(corpus):
        texts = pd.read_parquet(shard, columns=["text_id", "llama_ids", "top_ids", "top_logprobs"])
        texts = texts[texts.text_id.isin(wanted)]
        if texts.empty:  # a shard of held-out texts only
            continue
        keys, values = [], []
        for text in texts.itertuples():
            ids = text.llama_ids.astype(np.int64)
            top_ids = text.top_ids.reshape(-1, TOP_K)[1:]  # position 0 has no previous article token
            probabilities = sampling_probabilities(text.top_logprobs)[1:]
            observed.append(pair_key(ids[:-1], ids[1:]))
            keys.append(pair_key(ids[:-1, None], top_ids).ravel())
            values.append(probabilities.ravel())
            prefix_count += np.bincount(ids[:-1], minlength=LLAMA_VOCAB)
            token_count += np.bincount(ids[1:], minlength=LLAMA_VOCAB)
            token_expected += np.bincount(top_ids.ravel(), weights=probabilities.ravel(), minlength=LLAMA_VOCAB)
        expected_parts.append(pd.Series(np.concatenate(values)).groupby(np.concatenate(keys)).sum())
    expected = pd.concat(expected_parts).groupby(level=0).sum()
    pair_count = pd.Series(np.concatenate(observed)).value_counts()
    pairs = expected.index.union(pair_count.index)
    print(f"{corpus}: {len(wanted)} texts, {int(prefix_count.sum())} positions, {len(pairs)} pairs "
          f"({len(pair_count)} seen in the texts)", flush=True)
    return Statistics(pairs, pair_count.reindex(pairs, fill_value=0).to_numpy(), expected.reindex(pairs, fill_value=0).to_numpy(),
                      prefix_count, token_count, token_expected)


def candidate_features(statistics: Statistics, previous: np.ndarray, top_ids: np.ndarray, top_logprobs: np.ndarray) -> pd.DataFrame:
    """One row per (position, candidate), positions major; the same function serves training rows and generation.

    previous: (n,) the Llama token before each position.
    top_ids, top_logprobs: (n, TOP_K) Llama's top-40 at each position (full-vocabulary log-softmax at T 1), best first."""
    probabilities = sampling_probabilities(top_logprobs)
    keys = pair_key(previous[:, None], top_ids).ravel()
    found = statistics.pairs.get_indexer(keys)
    pair_count = np.where(found >= 0, statistics.pair_count[found], 0)
    expected = np.where(found >= 0, statistics.expected[found], 0)
    prefix_count = np.repeat(statistics.prefix_count[previous], TOP_K)
    candidates = top_ids.ravel()
    token_count = statistics.token_count[candidates]
    token_expected = statistics.token_expected[candidates]
    return pd.DataFrame({
        "pair": keys,
        "logprob": top_logprobs.ravel(),
        "p": probabilities.ravel(),
        "rank": np.tile(np.arange(TOP_K), len(previous)),
        "entropy": np.repeat(-(probabilities * np.log(probabilities)).sum(1), TOP_K),
        "top1": np.repeat(probabilities[:, 0], TOP_K),
        "pair_count": pair_count,
        "prefix_count": prefix_count,
        "expected": expected,
        "enrichment": np.log((pair_count + 1) / (expected + 1)),
        "mean_pair_p": expected / np.maximum(prefix_count, 1),
        "token_count": token_count,
        "token_expected": token_expected,
        "token_enrichment": np.log((token_count + 1) / (token_expected + 1)),
    })


def jovanovic_score(features: pd.DataFrame) -> np.ndarray:
    """s(v, {u}) of Jovanović et al. 2024 with the base from the attacker's model (their B0 setting): p_w = N(u,v)/N(u),
    p_b = E(u,v)/N(u); min(p_w/p_b, CLIP)/CLIP where p_w >= p_b and N(u,v) >= MIN_COUNT, else 0."""
    ratio = features.pair_count.to_numpy() / np.maximum(features.expected.to_numpy(), 1e-9)
    score = np.minimum(ratio, CLIP) / CLIP
    return np.where((ratio >= 1) & (features.pair_count.to_numpy() >= MIN_COUNT), score, 0)


def candidate_rows(corpus: str, statistics: Statistics, llama_to_victim: np.ndarray) -> pd.DataFrame:
    """Every top-40 candidate at a random POSITION_SHARE of the positions whose Nemotron pair is known; label g = mean of the 30
    g-bits under the corpus' own key; victim_previous / victim_token = the Nemotron pair, for labels under other keys."""
    wanted = wanted_texts(corpus)
    rng = np.random.default_rng(SEED)
    rows = []
    for shard in shards(corpus):
        texts = pd.read_parquet(shard, columns=["text_id", "llama_ids", "top_ids", "top_logprobs", "previous_position", "top_g"])
        victim = pd.read_parquet(texts_folder(corpus) / shard.name, columns=["token_ids"])  # same row order
        keep = texts.text_id.isin(wanted).to_numpy()
        for text, victim_tokens in zip(texts[keep].itertuples(), victim.token_ids[keep]):
            positions = np.nonzero(rng.random(len(text.llama_ids)) < POSITION_SHARE)[0]
            positions = positions[positions >= 1]
            top_ids = text.top_ids.reshape(-1, TOP_K)[positions]
            features = candidate_features(statistics, text.llama_ids[positions - 1].astype(np.int64), top_ids,
                                          text.top_logprobs.reshape(-1, TOP_K)[positions])
            bits = text.top_g.reshape(-1, TOP_K)[positions].ravel()
            features["g"] = np.bitwise_count(np.maximum(bits, 0)) / DEPTH
            features["victim_previous"] = np.repeat(victim_tokens.astype(np.int64)[np.maximum(text.previous_position[positions], 0)], TOP_K)
            features["victim_token"] = llama_to_victim[top_ids.ravel()]
            rows.append(features[bits >= 0])  # -1: previous token not aligned or no identical Nemotron token
    rows = pd.concat(rows, ignore_index=True)
    print(f"{corpus}: {len(rows)} candidate rows, {rows.pair.nunique()} distinct pairs", flush=True)
    return rows


def g_under(key: int, rows: pd.DataFrame) -> np.ndarray:
    """Mean g of every row's Nemotron pair under another key."""
    watermark = processor(key, torch.device("cpu"), WATERMARK_NGRAM, WATERMARK_HISTORY)
    previous = rows.victim_previous.to_numpy()
    tokens = rows.victim_token.to_numpy()
    bits = []
    for start in range(0, len(rows), G_CHUNK):
        chunk = slice(start, start + G_CHUNK)
        bits.append(g_bits(watermark, torch.from_numpy(previous[chunk]), torch.from_numpy(tokens[chunk])).numpy())
    return np.bitwise_count(np.concatenate(bits)) / DEPTH


def llama_to_victim_ids() -> np.ndarray:
    tokenizer = transformers.AutoTokenizer.from_pretrained(ATTACKER)
    return victim_ids_of_llama_tokens(tokenizer, LLAMA_VOCAB).numpy()


def fit(rows: pd.DataFrame, features: list[str]) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**MODEL).fit(rows[features], rows.g)


def learned_model() -> HistGradientBoostingRegressor:
    """The constants the spoofer copies to any key: FEATURES -> predicted g, fitted on all candidate rows of LEARN_CORPUS."""
    rows = candidate_rows(LEARN_CORPUS, corpus_statistics(LEARN_CORPUS), llama_to_victim_ids())
    return fit(rows, FEATURES)


def per_pair(score: np.ndarray, g: np.ndarray, pair: np.ndarray) -> pd.DataFrame:
    # over positions a frequent pair repeats one g, and a few pairs would decide the result
    return pd.DataFrame({"score": score, "g": g, "pair": pair}).groupby("pair").mean()


def evaluate(score: np.ndarray, g: np.ndarray, pair: np.ndarray, is_prediction: bool) -> dict:
    """is_prediction: the score is on the scale of g (a model's output), so r2 is computed; nan otherwise."""
    by_pair = per_pair(score, g, pair)
    top = by_pair.score >= np.quantile(by_pair.score, 1 - TOP_SHARE)
    explained = 1 - ((by_pair.g - by_pair.score) ** 2).sum() / ((by_pair.g - by_pair.g.mean()) ** 2).sum()
    return {"pairs": len(by_pair),
            "spearman": stats.spearmanr(by_pair.score, by_pair.g).statistic,
            "r2": explained if is_prediction else np.nan,
            "auroc_g>0.5": auroc((by_pair.g > 0.5).to_numpy().astype(int), by_pair.score.to_numpy()),
            "top_g": by_pair.g[top].mean(),
            "mean_g": by_pair.g.mean()}


def by_pair_count(scores: dict[str, np.ndarray], rows: pd.DataFrame) -> pd.DataFrame:
    """Spearman per distinct pair within each N(u, v) range of PAIR_COUNT_BINS."""
    ranges = pd.cut(rows.pair_count, PAIR_COUNT_BINS, right=False)
    table = {}
    for count_range in ranges.cat.categories:
        inside = (ranges == count_range).to_numpy()
        column = {"pairs": rows.pair[inside].nunique()}
        for name, score in scores.items():
            by_pair = per_pair(score[inside], rows.g.to_numpy()[inside], rows.pair.to_numpy()[inside])
            column[name] = stats.spearmanr(by_pair.score, by_pair.g).statistic
        table[str(count_range)] = column
    return pd.DataFrame(table)


def main():
    llama_to_victim = llama_to_victim_ids()
    learn_rows = candidate_rows(LEARN_CORPUS, corpus_statistics(LEARN_CORPUS), llama_to_victim)
    apply_rows = candidate_rows(APPLY_CORPUS, corpus_statistics(APPLY_CORPUS), llama_to_victim)
    apply_rows["g_wrong_key"] = g_under(WRONG_KEY, apply_rows)
    held_out = pd.util.hash_array(learn_rows.pair.to_numpy()) % 100 < TEST_PERCENT  # by pair: a pair's g is the same everywhere
    train_rows, test_rows = learn_rows[~held_out], learn_rows[held_out]

    results = {}
    scores = {"low Llama p (-p)": -apply_rows.p.to_numpy(),
              "enrichment": apply_rows.enrichment.to_numpy(),
              "Jovanović s(v, {u})": jovanovic_score(apply_rows)}
    for name, score in scores.items():  # key-free and nothing learned: the same on every key
        results[("victim key", name)] = evaluate(score, apply_rows.g.to_numpy(), apply_rows.pair.to_numpy(), False)
        results[("wrong key", name)] = evaluate(score, apply_rows.g_wrong_key.to_numpy(), apply_rows.pair.to_numpy(), False)
    for name, features in FEATURE_SETS.items():
        model = fit(train_rows, features)
        print(f"model on {name} trained", flush=True)
        prediction = model.predict(apply_rows[features])
        scores[f"model: {name}"] = prediction
        results[("known key, held-out pairs", f"model: {name}")] = evaluate(model.predict(test_rows[features]), test_rows.g.to_numpy(),
                                                                          test_rows.pair.to_numpy(), True)
        results[("victim key", f"model: {name}")] = evaluate(prediction, apply_rows.g.to_numpy(), apply_rows.pair.to_numpy(), True)
        results[("wrong key", f"model: {name}")] = evaluate(prediction, apply_rows.g_wrong_key.to_numpy(), apply_rows.pair.to_numpy(),
                                                          True)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.4f}".format):
        print(pd.DataFrame(results).T.sort_index(level=0, sort_remaining=False))
        print(f"\nSpearman per distinct pair, victim key ({APPLY_CORPUS} rows), by how often the pair occurs, N(u, v):")
        print(by_pair_count(scores, apply_rows))


if __name__ == "__main__":
    main()
