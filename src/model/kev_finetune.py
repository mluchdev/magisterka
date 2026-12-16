import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import DATA
from data.observer_data import data_names, read_index, select_texts
from model.kev_detect import CONTEXT, record
from model.train import BALANCED, CLASSES

from kev import train  # importable after model.kev_detect put the Kev repo on sys.path
from kev.model import load_tokenizer, user_tokens

INIT_FROM = "jaredpalmer/kev-0.8b"  # Kev-4B does not fit 8 GB
BASE = "Qwen/Qwen3.5-0.8B-Base"
BASE_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"  # the base commit Kev-0.8B was trained on
OUT = DATA / "models" / "kev_origin_long_sol"
CROP_SHARE = 0.8  # crop length = CROP_SHARE * shortest text of its group
MIN_TEXT_TOKENS = 160  # shorter texts are left out, so every crop has at least 0.8 * 160 = 128 tokens
DRAWS = 1  # times every text is put into a new random group with a new crop
EPOCHS = 1
LEARNING_RATE = 2e-5  # Kev README's value for fine-tuning from a released checkpoint
ACCUMULATION = 8  # records per optimizer step (batch 1)
SEED = 0


def without_header(text, data):
    """News texts start with "title\n\ndate\n\n"; the MT-Bench answers and the test texts have no header."""
    return text.split("\n\n", 2)[2] if data == "otb" else text


def crop_group(members, random):
    """Same window for one text of every class: equal length and equal distance from the start (or, half of the time, the end)."""
    shortest = min(len(member.tokens) for member in members)
    length = int(CROP_SHARE * shortest)
    offset = random.integers(shortest - length + 1)
    from_end = random.random() < 0.5
    crops = []
    for member in members:
        start = len(member.tokens) - length - offset if from_end else offset
        crops.append((member.group, member.tokens[start:start + length]))
    return crops


def equal_length_crops(texts):
    """[(class, crop token ids)]: groups of one text per class with the same length rank, news (4 classes) and MT-Bench (no human) apart."""
    random = np.random.default_rng(SEED)
    texts = texts[texts.tokens.str.len() >= MIN_TEXT_TOKENS]
    crops = []
    for _ in range(DRAWS):
        for _, source in texts.groupby("data"):
            classes = [of_class for _, of_class in source.groupby("group")]
            smallest = min(len(of_class) for of_class in classes)
            by_length = [
                of_class.sample(smallest, random_state=random).sort_values("tokens", key=lambda tokens: tokens.str.len())
                for of_class in classes
            ]
            for members in zip(*(of_class.itertuples() for of_class in by_length)):
                crops += crop_group(members, random)
    return crops


def write_requests(path):
    """Equal-length crops of the train texts (news + MT-Bench, same selection as model/train.py), one request per line."""
    texts = select_texts(read_index(CLASSES, text=True), "train", BALANCED)
    tok = load_tokenizer(BASE, revision=BASE_REVISION)
    texts["data"] = data_names(texts)
    texts["tokens"] = [user_tokens(tok, without_header(text, data)) for text, data in zip(texts.text, texts.data)]
    crops = equal_length_crops(texts)
    with open(path, "w") as file:
        for group, tokens in crops:
            file.write(json.dumps(record(tok, tok.decode(tokens).strip(), group)) + "\n")
    lengths = [len(tokens) for _, tokens in crops]
    print(f"{len(crops)} crops of {len(texts)} training texts, tokens 5/50/95%: {np.quantile(lengths, [0.05, 0.5, 0.95])}")


def main():
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as requests:
        write_requests(requests.name)
        sys.argv = ["kev.train", "--data", requests.name, "--base", BASE, "--base_revision", BASE_REVISION, "--init_from", INIT_FROM, "--max_state", str(CONTEXT["max_state"]), "--epochs", str(EPOCHS), "--lr", str(LEARNING_RATE), "--batch", "1", "--accum", str(ACCUMULATION), "--dtype", "bf16", "--checkpointing", "1", "--device", "cuda", "--seed", str(SEED), "--out", str(OUT)]
        train.main()


if __name__ == "__main__":
    main()
