from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common import DATA

SPOOFING = DATA / "spoofing_counts"  # corpora, spoofed texts, detection results

# the victim's watermark (shared by generation and detection); the attacker never uses VICTIM_KEY, only the detector does
VICTIM_KEY = 20261122  # the one key of the victim; unrelated to the per-pair keys of data/watermarked_news
KNOWN_KEY = 314159265  # a key the attacker owns: learned constants come from texts watermarked with it
WATERMARK_NGRAM = 2  # SynthID ngram_len: a token's g-values depend on it and the 1 token before
WATERMARK_HISTORY = 0  # library context_history_size at generation: 0 = every position watermarked
VICTIM_TEMPERATURE = 0.7  # sampling temperature of the victim; the attacker samples with it too

ATTACKER = "unsloth/Llama-3.2-1B-Instruct"  # the attacker's model; open mirror of the gated meta-llama repo
CHAT_DATE = "1 Jan 2026"  # Llama's template prints today's date in the system turn; fixed so every run sees the same prompt
END_OF_TURN = "<|eot_id|>"  # ends an assistant turn in the attacker's chat template
REFUSALS = ("I'm sorry", "I’m sorry", "I can't", "I can’t", "I cannot")  # how Nemotron's refusals start

# the count tables of extract_counts.py: one table per pair of these settings
COUNT_BEFORES = ["model", "texts"]  # "before": mean probability under the attacker's model, or counts in unwatermarked Nemotron texts
MIN_PAIR_COUNTS = [1, 5]  # a pair gets a local bias only if the victim's texts hold it at least this often


@dataclass
class Corpus:
    key: int  # the key that watermarked its texts
    positions: range  # positions of watermarked_texts.load_pairs (urls) it was written for


# both written by Nemotron with the same settings; urls disjoint from each other and from data/watermarked_news (0..9999)
CORPORA = {"victim": Corpus(VICTIM_KEY, range(10_000, 20_500)),
           "known": Corpus(KNOWN_KEY, range(20_500, 31_000))}


def texts_folder(corpus: str) -> Path:
    return SPOOFING / corpus


def tokens_folder(corpus: str) -> Path:
    """Llama's view of the corpus texts (victim_texts.token_features)."""
    return SPOOFING / f"{corpus}_tokens"


def read_corpus(corpus: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(texts_folder(corpus), columns=columns)


def training_texts(texts: pd.DataFrame) -> pd.DataFrame:
    """The texts the attacker learns from: not held out, ended at EOS (not cut), not a refusal."""
    ended = texts.finish_reason == "eos"
    refusal = texts.text.str.lstrip().str.startswith(REFUSALS)
    return texts[~texts.held_out & ended & ~refusal]
