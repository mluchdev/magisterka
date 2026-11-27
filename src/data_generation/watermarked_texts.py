import json
import os
import random
import signal
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch
import transformers
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import OBSERVER_MODEL, SPLITS
from data.watermark_data import WATERMARKED
from data_generation.openturingbench import HUMAN_DIR, clean_text
from encoding_experiments.nemotron_fp8 import load_nemotron
from synthid.watermark import HISTORY, NGRAM_LEN, Job, generate, p_values, processor

N_PAIRS = 10_000  # OTB urls; each gives 3 texts: watermarked, twin, human. Raising it later keeps the pairs already made
BATCH_ROWS = 12  # rows generated at once (continuous batching); 8 GB GPU
SHARD_PAIRS = 32  # finished pairs per parquet shard
MAX_TOKENS = 1600
TEMPERATURES = [0.5, 0.7, 1.0]  # the SynthID-Text paper samples the temperature of each text from these
SEED = 0
CATEGORIES = "heegyu/news-category-dataset"  # HuffPost News Category dataset (OTB's source): headline, category, date per link
# OpenTuringBench's news prompt (La Cava et al., Appendix B, Figure 1), user turn only: no system message
USER = ("Please, generate an article starting from the following information:\n"
        "- News headline: {title}\n- News category: {category}\n- News date: {date}")


def load_pairs(positions: range) -> list[dict]:
    """The urls at `positions` of a fixed random order (seed SEED) of all OTB urls with a human text (train, val, test together, so
    the splits keep OTB's ~80/10/10 mix and a larger N_PAIRS only adds pairs), with their split, headline, category, date and
    cleaned human text. Pair id = position in the full order (the database uses range(N_PAIRS))."""
    news = load_dataset(CATEGORIES, split="train")
    info = {Path(urlparse(link).path).name: {"title": title, "category": category, "date": f"{date:%B} {date.day}, {date.year}"}
            for link, title, category, date in zip(news["link"], news["headline"], news["category"], news["date"])}
    humans = [{**json.loads(line), "split": split} for split in SPLITS for line in (HUMAN_DIR / f"human_{split}.jsonl").read_text().splitlines()]
    order = random.Random(SEED).sample(humans, len(humans))
    return [{"url": order[n]["url"], "split": order[n]["split"], **info[order[n]["url"]], "human_text": clean_text(order[n]["content"])}
            for n in positions]


def done_pairs() -> set[int]:
    """Pair ids already saved."""
    return set(pd.read_parquet(sorted(WATERMARKED.glob("shard_*.parquet")), columns=["prompt_id"]).prompt_id) if any(WATERMARKED.glob("shard_*.parquet")) else set()


def describe(token_ids: list[int], key: int, tokenizer, ngram_len: int = NGRAM_LEN, history: int = HISTORY) -> dict:
    """Text, token start offsets and the watermark view (g-values, scored positions, p-value with the pair's key) of one text."""
    ids = torch.tensor([token_ids], device="cuda")
    g_values, mask = processor(key, ids.device, ngram_len, history).compute_g_values_and_mask(ids, eos_token_id=-1)  # positions ngram_len-1 ... n-1
    g_mean = np.full(len(token_ids), np.nan, dtype=np.float16)  # the first ngram_len-1 tokens have no full n-gram
    g_mean[ngram_len - 1:] = g_values[0].mean(-1).cpu().numpy()
    prefixes = tokenizer.batch_decode([token_ids[:i] for i in range(len(token_ids))])  # token i starts where tokens 0..i-1 end
    return {"text": tokenizer.decode(token_ids), "token_ids": np.array(token_ids, dtype=np.int32),
            "token_starts": np.array([len(prefix) for prefix in prefixes], dtype=np.int32),
            "scored": (mask[0].nonzero()[:, 0] + ngram_len - 1).cpu().numpy().astype(np.int32), "g_mean": g_mean,
            "p_value": p_values(ids, key, ngram_len, history)[0]}


def pair_records(n: int, pair: dict, rows: dict[bool, list[int]], job: Job, tokenizer) -> list[dict]:
    """The 3 texts of pair n: news_<n>_0 watermarked, news_<n>_1 its unwatermarked twin, news_<n>_2 the human text."""
    common = {"prompt_id": n, **{field: pair[field] for field in ["url", "split", "title", "category", "date"]},
              "prompt": tokenizer.decode(job.prompt_ids), "temperature": job.temperature, "key": job.key}
    records = [{"text_id": f"news_{n}_{int(not watermarked)}", **common, "source": "watermarked" if watermarked else "twin",
                "watermarked": watermarked, "finish_reason": "eos" if len(rows[watermarked]) < MAX_TOKENS else "length",
                **describe(rows[watermarked], job.key, tokenizer)} for watermarked in (True, False)]
    human_ids = tokenizer(pair["human_text"], add_special_tokens=False).input_ids
    records.append({"text_id": f"news_{n}_2", **common, "source": "human", "watermarked": False, "finish_reason": "human",
                    **describe(human_ids, job.key, tokenizer)})
    return records


def save_shard(records: list[dict], folder: Path, number: int):
    """Write one parquet shard into folder atomically: a crash never leaves half a shard."""
    shard = folder / f"shard_{number:05d}.parquet"
    pd.DataFrame(records).to_parquet(shard.with_suffix(".tmp"))
    shard.with_suffix(".tmp").rename(shard)


def main():
    """Generate the watermarked + twin news articles of every pair not yet in data/watermarked_news/ (continuous batching), one
    shard per SHARD_PAIRS finished pairs, each pair saved together with the human text of its url. Ctrl+C saves the pairs
    finished so far (texts still being generated are lost)."""
    WATERMARKED.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    pairs, done = load_pairs(range(N_PAIRS)), done_pairs()
    jobs = []
    for n, pair in enumerate(pairs):
        if n in done:
            continue
        chat = [{"role": "user", "content": USER.format(**pair)}]
        prompt_ids = tokenizer.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False, return_dict=True)["input_ids"]
        key, temperature = random.Random(n).randrange(2**63), random.Random(n).choice(TEMPERATURES)
        jobs += [Job(n, watermarked, prompt_ids, key, temperature) for watermarked in (True, False)]
    print(f"{len(done)} pairs done, {len(jobs) // 2} to generate", flush=True)
    model = load_nemotron(torch.device("cuda"))
    torch.manual_seed(SEED + len(done))
    finished, records, n_shards, n_saved = {}, [], len(list(WATERMARKED.glob("shard_*.parquet"))), 0
    n_texts, n_tokens, started = 0, 0, time.monotonic()
    try:
        for job, tokens in generate(model, jobs, MAX_TOKENS, tokenizer.eos_token_id, BATCH_ROWS):
            finished.setdefault(job.pair, {})[job.watermarked] = tokens
            n_texts, n_tokens = n_texts + 1, n_tokens + len(tokens)
            if len(finished[job.pair]) == 2:
                records += pair_records(job.pair, pairs[job.pair], finished.pop(job.pair), job, tokenizer)
            if len(records) == 3 * SHARD_PAIRS:
                save_shard(records, WATERMARKED, n_shards)
                n_shards, records, n_saved = n_shards + 1, [], n_saved + SHARD_PAIRS
                minutes = (time.monotonic() - started) / 60
                print(f"{n_saved}/{len(jobs) // 2} pairs of this run saved: {n_texts / minutes:.1f} texts/min, "
                      f"{n_tokens / minutes / 60:.0f} tokens/s, mean {n_tokens / n_texts:.0f} tokens per text", flush=True)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # uv forwards Ctrl+C once more: a second one must not cut the save short
        print(f"Ctrl+C: saving the finished pairs; {len(finished)} half-finished pairs and the rows in flight are dropped", flush=True)
    if records:  # the pairs finished since the last full shard
        save_shard(records, WATERMARKED, n_shards)
    print(f"{n_saved + len(records) // 3} pairs saved in this run, {len(done) + n_saved + len(records) // 3} in total", flush=True)


if __name__ == "__main__":
    main()
