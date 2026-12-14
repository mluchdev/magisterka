import pandas as pd
from common import DATA, RESULTS


WATERMARKED = DATA / "watermarked_news"  # the watermarked database: shard_*.parquet, plus the results made from it in the subfolders below
ATTACKED = WATERMARKED / "attacks"  # its attacked versions + detection results
WATERMARKED_RESULTS = RESULTS / WATERMARKED.name  # its figures
ATTACKED_RESULTS = WATERMARKED_RESULTS / ATTACKED.name  # summary tables of the detection results
RETRANSLATION = "retranslation_zh"  # attack name of EN -> ZH -> EN (detection/retranslate.py, runs under .venv-vllm)
NGRAM_LEN = 5  # a token's watermark depends on it and the 4 tokens before it (library default)


def read_watermarked(columns: list[str] | None = None) -> pd.DataFrame:
    """All texts of WATERMARKED (one row per text; token_ids, token_starts, scored, g_mean are numpy arrays)."""
    return pd.read_parquet(sorted(WATERMARKED.glob("shard_*.parquet")), columns=columns)


def watermarked_tokens(row) -> dict[str, list[int]]:
    """{token text: [positions]} of the scored (watermarked) positions of one row."""
    ends = [*row.token_starts[1:], len(row.text)]
    tokens = {}
    for position in row.scored:
        tokens.setdefault(row.text[row.token_starts[position]:ends[position]], []).append(int(position))
    return tokens


def surviving(row, attacked_ids: list[int]) -> float:
    """Fraction of the row's scored positions whose 5-gram (token + 4 before) still occurs in the attacked token ids."""
    attacked = {tuple(attacked_ids[i - NGRAM_LEN + 1:i + 1]) for i in range(NGRAM_LEN - 1, len(attacked_ids))}
    ids = row.token_ids.tolist()
    return sum(tuple(ids[i - NGRAM_LEN + 1:i + 1]) in attacked for i in row.scored) / len(row.scored)
