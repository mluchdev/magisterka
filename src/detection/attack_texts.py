import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from attack.raid import ATTACKS
from common import DATA
from data.watermark_data import read_watermarked

OUT = DATA / "watermarked_attacks"
ATTACK_NAMES = list(ATTACKS)  # single attacks to run; an attack whose OUT/<attack>.parquet already exists is skipped
# Stacked attacks: stack_<k> = the first k attacks of STACK applied one on top of the other, in this order. Synonym (the
# slowest) comes first, so stack 1 is simply the single synonym attack and is never recomputed.
STACK = ["synonym", "misspelling", "alternative_spelling", "article_deletion", "number", "glue", "insert_paragraphs", "whitespace"]
STACK_NAMES = [f"stack_{k}" for k in range(2, len(STACK) + 1)]
# Random stacks: every pair (watermarked text + twin) gets its own random order of the STACK attacks, saved per text in the
# column `order`; random_<k> = the text after the first k attacks of its order (random_8 = all 8, each pair in its own order).
RANDOM_NAMES = [f"random_{k}" for k in range(1, len(STACK) + 1)]


def attack_texts(texts: pd.DataFrame, name: str) -> pd.DataFrame:
    """Every text attacked with ATTACKS[name], after random.seed(42) as in raid.py -> DataFrame text_id, text, n_edits."""
    attack, rate = ATTACKS[name]
    random.seed(42)
    rows, started = [], time.monotonic()
    for k, (text_id, text) in enumerate(zip(texts.text_id, texts.text), 1):
        attacked, n_edits = attack(text, rate)
        rows.append({"text_id": text_id, "text": attacked, "n_edits": n_edits})
        if k % 100 == 0:
            print(f"{name}: {k}/{len(texts)} texts, {k / ((time.monotonic() - started) / 60):.0f} texts/min", flush=True)
    return pd.DataFrame(rows)


def random_order(prompt_id: int) -> list[str]:
    """The pair's random order of the STACK attacks (seeded by prompt id: the same for the watermarked text and its twin)."""
    return random.Random(prompt_id).sample(STACK, len(STACK))


def random_step(previous: pd.DataFrame, k: int) -> pd.DataFrame:
    """Apply to every text the k-th attack of its own order (all texts of one attack together) -> text_id, text, n_edits, order."""
    attack_names = previous.order.map(lambda order: order[k - 1])
    parts = []
    for name, group in previous.groupby(attack_names):
        attacked = attack_texts(group, name)
        attacked["n_edits"] += group.n_edits.to_numpy()  # edits of all attacks so far
        parts.append(attacked.assign(order=group.order.to_numpy()))
    return pd.concat(parts).sort_values("text_id", ignore_index=True)


def save(frame: pd.DataFrame, path: Path):
    """Write a parquet file atomically: a stopped run never leaves half a file."""
    frame.to_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    print("wrote", path, flush=True)


def main():
    """Attack every text of data/watermarked/ (watermarked and twins) with each single attack, the fixed stack and the random
    stacks -> data/watermarked_attacks/<attack>.parquet, stack_<k>.parquet, random_<k>.parquet; only missing files are made."""
    OUT.mkdir(parents=True, exist_ok=True)
    texts = read_watermarked(["text_id", "prompt_id", "text"]).sort_values("text_id", ignore_index=True)  # fixed order: reproducible
    for name in [name for name in ATTACK_NAMES if not (OUT / f"{name}.parquet").exists()]:
        save(attack_texts(texts, name), OUT / f"{name}.parquet")
    stack_files = [OUT / f"{STACK[0]}.parquet"] + [OUT / f"{name}.parquet" for name in STACK_NAMES]
    for k in [k for k in range(1, len(STACK)) if not stack_files[k].exists()]:
        previous = pd.read_parquet(stack_files[k - 1])  # the text after the first k attacks
        stacked = attack_texts(previous, STACK[k])
        stacked["n_edits"] += previous.n_edits.to_numpy()  # edits of all attacks so far
        save(stacked, stack_files[k])
    unattacked = texts.assign(n_edits=0, order=texts.prompt_id.map(random_order))[["text_id", "text", "n_edits", "order"]]
    random_files = [OUT / f"{name}.parquet" for name in RANDOM_NAMES]
    for k in [k for k in range(1, len(STACK) + 1) if not random_files[k - 1].exists()]:
        save(random_step(pd.read_parquet(random_files[k - 2]) if k > 1 else unattacked, k), random_files[k - 1])


if __name__ == "__main__":
    main()
