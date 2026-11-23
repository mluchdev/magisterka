import os
import signal
import sys
import time
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import OBSERVER_MODEL
from data.spoof_data import HELD_OUT, VICTIM, VICTIM_KEY, VICTIM_POSITIONS, VICTIM_TEMPERATURE
from data_generation.watermarked_texts import USER, describe, load_pairs, save_shard
from encoding_experiments.nemotron_fp8 import load_nemotron
from synthid.watermark import Job, generate

BATCH_ROWS = 12  # rows generated at once (continuous batching); 8 GB GPU
SHARD_TEXTS = 32  # finished texts per parquet shard
MAX_TOKENS = 1024  # = the student's training cutoff; Nemotron news articles are ~740 tokens on average
SEED = 0


def done_texts() -> set[int]:
    """Prompt ids already saved."""
    return set(pd.read_parquet(VICTIM, columns=["prompt_id"]).prompt_id) if any(VICTIM.glob("*.parquet")) else set()


def victim_record(n: int, pair: dict, tokens: list[int], job: Job, tokenizer) -> dict:
    """The row of text victim_<n>: watermarked with VICTIM_KEY, held out if among the last HELD_OUT positions."""
    return {"text_id": f"victim_{n}", "prompt_id": n, **{field: pair[field] for field in ["url", "split", "title", "category", "date"]},
            "prompt": tokenizer.decode(job.prompt_ids), "temperature": job.temperature, "key": job.key,
            "held_out": n >= VICTIM_POSITIONS.stop - HELD_OUT, "finish_reason": "eos" if len(tokens) < MAX_TOKENS else "length",
            **describe(tokens, job.key, tokenizer)}


def main():
    """Generate a watermarked news article (key VICTIM_KEY) for every position of VICTIM_POSITIONS not yet in data/spoofing/victim/,
    one shard per SHARD_TEXTS finished texts. Ctrl+C saves the texts finished so far (texts still being generated are lost)."""
    VICTIM.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    pairs, done = dict(zip(VICTIM_POSITIONS, load_pairs(VICTIM_POSITIONS))), done_texts()
    jobs = []
    for n, pair in pairs.items():
        if n in done:
            continue
        chat = [{"role": "user", "content": USER.format(**pair)}]
        prompt_ids = tokenizer.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False, return_dict=True)["input_ids"]
        jobs.append(Job(n, True, prompt_ids, VICTIM_KEY, VICTIM_TEMPERATURE))
    print(f"{len(done)} texts done, {len(jobs)} to generate", flush=True)
    model = load_nemotron(torch.device("cuda"))
    torch.manual_seed(SEED + len(done))
    records, n_shards, n_saved = [], len(list(VICTIM.glob("*.parquet"))), 0
    n_tokens, started = 0, time.monotonic()
    try:
        for job, tokens in generate(model, jobs, MAX_TOKENS, tokenizer.eos_token_id, BATCH_ROWS):
            records.append(victim_record(job.pair, pairs[job.pair], tokens, job, tokenizer))
            n_tokens += len(tokens)
            if len(records) == SHARD_TEXTS:
                save_shard(records, VICTIM, n_shards)
                n_shards, records, n_saved = n_shards + 1, [], n_saved + SHARD_TEXTS
                minutes = (time.monotonic() - started) / 60
                print(f"{n_saved}/{len(jobs)} texts of this run saved: {n_saved / minutes:.1f} texts/min, {n_tokens / minutes / 60:.0f} tokens/s", flush=True)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # uv forwards Ctrl+C once more: a second one must not cut the save short
        print("Ctrl+C: saving the finished texts; the rows in flight are dropped", flush=True)
    if records:  # the texts finished since the last full shard
        save_shard(records, VICTIM, n_shards)
    print(f"{n_saved + len(records)} texts saved in this run, {len(done) + n_saved + len(records)} in total", flush=True)


if __name__ == "__main__":
    main()
