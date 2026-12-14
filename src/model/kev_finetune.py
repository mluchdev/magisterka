import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import DATA
from data.observer_data import read_index, select_texts
from model.kev_detect import CONTEXT, record
from model.train import BALANCED, CLASSES

from kev import train  # importable after model.kev_detect put the Kev repo on sys.path
from kev.model import load_tokenizer

INIT_FROM = "jaredpalmer/kev-0.8b"  # Kev-4B does not fit 8 GB
BASE = "Qwen/Qwen3.5-0.8B-Base"
BASE_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"  # the base commit Kev-0.8B was trained on
OUT = DATA / "models" / "kev_origin_news_mt_bench"
EPOCHS = 1
LEARNING_RATE = 2e-5  # Kev README's value for fine-tuning from a released checkpoint
ACCUMULATION = 8  # records per optimizer step (batch 1)
SEED = 0


def write_requests(path):
    """Mamba classifier's train texts (news + MT-Bench, same selection as model/train.py), first MAX_TOKENS tokens, one request per line."""
    texts = select_texts(read_index(CLASSES, text=True), "train", BALANCED)
    tok = load_tokenizer(BASE, revision=BASE_REVISION)
    with open(path, "w") as file:
        for text, group in zip(texts.text, texts.group):
            file.write(json.dumps(record(tok, text, group)) + "\n")
    print(f"{len(texts)} training texts: {texts.group.value_counts().to_dict()}")


def main():
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as requests:
        write_requests(requests.name)
        sys.argv = ["kev.train", "--data", requests.name, "--base", BASE, "--base_revision", BASE_REVISION, "--init_from", INIT_FROM, "--max_state", str(CONTEXT["max_state"]), "--epochs", str(EPOCHS), "--lr", str(LEARNING_RATE), "--batch", "1", "--accum", str(ACCUMULATION), "--dtype", "bf16", "--checkpointing", "1", "--device", "cuda", "--seed", str(SEED), "--out", str(OUT)]
        train.main()


if __name__ == "__main__":
    main()
