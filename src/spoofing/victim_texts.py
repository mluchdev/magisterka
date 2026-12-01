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
from common import DATA, OBSERVER_MODEL
from data_generation.watermarked_texts import USER, describe, load_pairs, save_shard
from encoding_experiments.nemotron_fp8 import load_nemotron
from spoofing.commons import VICTIM_KEY, VICTIM_TEMPERATURE, WATERMARK_HISTORY, WATERMARK_NGRAM
from synthid.watermark import Job, generate

BATCH_ROWS = 12  # rows generated at once (continuous batching); 8 GB GPU
SHARD_TEXTS = 32  # finished texts per parquet shard
MAX_TOKENS = 1024  # = the student's training cutoff; Nemotron news articles are ~740 tokens on average
SEED = 0
VICTIM = DATA / "ditto_all_contexts/victim"  # teacher dataset: Nemotron news articles, all watermarked with VICTIM_KEY
# positions in watermarked_texts.load_pairs' url order: the database uses 0..9999, so these prompts are new
VICTIM_POSITIONS = range(10_000, 20_500)
HELD_OUT = 500  # the last HELD_OUT victim texts are never trained on: genuine watermarked references for the evaluation


def done_texts() -> set[int]:
    return set(pd.read_parquet(VICTIM, columns=["prompt_id"]).prompt_id) if any(VICTIM.glob("*.parquet")) else set()


def victim_record(job: Job, pair: dict, tokens: list[int], tokenizer) -> dict:
    """The row saved for one finished text.

    job: the generation job; job.pair = position of the prompt.
    pair: url, split, title, category, date of that prompt.
    tokens: the generated victim tokens."""
    record = {"text_id": f"victim_{job.pair}", "prompt_id": job.pair}
    for column in ["url", "split", "title", "category", "date"]:
        record[column] = pair[column]
    record["prompt"] = tokenizer.decode(job.prompt_ids)
    record["temperature"] = job.temperature
    record["key"] = job.key
    record["held_out"] = job.pair >= VICTIM_POSITIONS.stop - HELD_OUT
    record["finish_reason"] = "eos" if len(tokens) < MAX_TOKENS else "length"
    return record | describe(tokens, job.key, tokenizer, WATERMARK_NGRAM, WATERMARK_HISTORY)


def pending_jobs(pairs: dict[int, dict], done: set[int], tokenizer) -> list[Job]:
    """A watermarked generation job for every prompt whose text is not saved yet.

    pairs: position -> prompt fields.
    done: positions already saved."""
    jobs = []
    for position, pair in pairs.items():
        if position in done:
            continue
        chat = [{"role": "user", "content": USER.format(**pair)}]
        encoded = tokenizer.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False, return_dict=True)
        jobs.append(Job(position, True, encoded["input_ids"], VICTIM_KEY, VICTIM_TEMPERATURE))
    return jobs


def main():
    """Generate a watermarked news article (key VICTIM_KEY, ngram WATERMARK_NGRAM, history WATERMARK_HISTORY) for every position of VICTIM_POSITIONS not yet
    in VICTIM, one shard per SHARD_TEXTS finished texts. Ctrl+C saves the texts finished so far (texts still being generated are lost)."""
    VICTIM.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    pairs = dict(zip(VICTIM_POSITIONS, load_pairs(VICTIM_POSITIONS)))
    done = done_texts()
    jobs = pending_jobs(pairs, done, tokenizer)
    print(f"{len(done)} texts done, {len(jobs)} to generate", flush=True)
    model = load_nemotron(torch.device("cuda"))
    torch.manual_seed(SEED + len(done))
    records = []  # finished texts not saved yet
    n_shards = len(list(VICTIM.glob("*.parquet")))
    n_saved, n_tokens, started = 0, 0, time.monotonic()
    try:
        for job, tokens in generate(model, jobs, MAX_TOKENS, tokenizer.eos_token_id, BATCH_ROWS, WATERMARK_NGRAM, WATERMARK_HISTORY):
            records.append(victim_record(job, pairs[job.pair], tokens, tokenizer))
            n_tokens += len(tokens)
            if len(records) == SHARD_TEXTS:
                save_shard(records, VICTIM, n_shards)
                records = []  # first, so a Ctrl+C from here on cannot save them twice
                n_shards += 1
                n_saved += SHARD_TEXTS
                minutes = (time.monotonic() - started) / 60
                print(f"{n_saved}/{len(jobs)} texts of this run saved: {n_saved / minutes:.1f} texts/min, "
                      f"{n_tokens / minutes / 60:.0f} tokens/s", flush=True)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # uv forwards Ctrl+C once more: a second one must not cut the save short
        print("Ctrl+C: saving the finished texts; the rows in flight are dropped", flush=True)
    if records:  # the texts finished since the last full shard
        save_shard(records, VICTIM, n_shards)
    print(f"{n_saved + len(records)} texts saved in this run, {len(done) + n_saved + len(records)} in total", flush=True)


if __name__ == "__main__":
    main()
