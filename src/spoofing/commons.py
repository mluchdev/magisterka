import pandas as pd

from common import DATA

# the victim's watermark (shared by generation, oracle and detection)
VICTIM_KEY = 20261122  # the one key of the victim; unrelated to the per-pair keys of data/watermarked_news
WATERMARK_NGRAM = 2  # DITTO repo's SynthID ngram_len: a token's g-values depend on it and the 1 token before
WATERMARK_HISTORY = 0  # library context_history_size: 0 = every position watermarked, as the repo's "distortionary" mode
VICTIM_TEMPERATURE = 0.7  # sampling temperature of the victim (DITTO repo's setting); the student samples with it too

STUDENT = "unsloth/Llama-3.2-1B-Instruct"  # student / attacker model (LoRA-trained on the victim's texts); open mirror of the gated meta-llama repo
CHAT_DATE = "1 Jan 2026"  # Llama's template prints today's date in the system turn; fixed so training and generation see the same prompt
END_OF_TURN = "<|eot_id|>"  # ends an assistant turn in the student's chat template
REFUSALS = ("I'm sorry", "I’m sorry", "I can't", "I can’t", "I cannot")  # how Nemotron's refusals start

# the count tables of extract_counts.py: one table per pair of these settings
COUNT_BEFORES = ["model", "texts"]  # "before": mean probability under M_O, or counts in unwatermarked Nemotron texts
MIN_PAIR_COUNTS = [1, 5]  # a pair gets a local bias only if the victim's texts hold it at least this often


def read_victim(columns: list[str] | None = None) -> pd.DataFrame:
    """The victim's texts (victim_texts.py)."""
    return pd.read_parquet(DATA / "ditto_all_contexts/victim", columns=columns)


def training_texts(victim: pd.DataFrame) -> pd.DataFrame:
    """The victim texts the student is trained on: not held out, ended at EOS (not cut), not a refusal."""
    ended = victim.finish_reason == "eos"
    refusal = victim.text.str.lstrip().str.startswith(REFUSALS)
    return victim[~victim.held_out & ended & ~refusal]
