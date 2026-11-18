import os
import random
import re
import sys
import time
from pathlib import Path

# The KV cache grows by one token per step; without this the freed old copies fragment GPU memory until allocations fail and retry.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch
import transformers
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA, OBSERVER_MODEL
from encoding_experiments.nemotron_fp8 import load_nemotron
from synthid.watermark import NoWatermark, generate, p_values, processor

OUT = DATA / "watermarked"
N_PROMPTS = 1000  # each prompt gives 2 texts: watermarked + unwatermarked twin
BATCH_PROMPTS = 4  # prompts per batch (2 rows each); 8 GB GPU: 8 rows with 512-token prompts and 1600 new tokens peak 6.9 GB
MAX_TOKENS = 1600
MAX_PROMPT_TOKENS = 512  # longer prompts are skipped (1888 of 2624 fit; the longest have 37k tokens and do not fit the GPU)
TEMPERATURES = [0.5, 0.7, 1.0]  # the SynthID-Text paper samples the temperature of each text from these
NGRAM_LEN = 5  # the library default used by synthid.watermark.processor: a token's g-values depend on it and the 4 tokens before
SUFFIX = "\n\nWrite a long, detailed response (at least 800 words)."  # many prompts are short role-play stubs
SLOT = re.compile(r"\$\{([^:}]*)(?::([^}]*))?\}")  # template slot ${Name:default} in prompts.chat


def load_prompts() -> list[dict]:
    """Text prompts of fka/prompts.chat (slots filled with their defaults, SUFFIX appended), shuffled with seed 0."""
    rows = [row for row in load_dataset("fka/prompts.chat", split="train") if row["type"] == "TEXT" and row["prompt"].strip()]
    prompts = [{"act": row["act"], "prompt": SLOT.sub(lambda m: m[2] or m[1], row["prompt"]).strip() + SUFFIX}
               for row in rows]
    return random.Random(0).sample(prompts, len(prompts))


def done_prompts() -> set[int]:
    """Prompt ids already saved in data/watermarked/."""
    return set(pd.read_parquet(OUT, columns=["prompt_id"]).prompt_id) if any(OUT.glob("*.parquet")) else set()


def left_pad(rows: list[list[int]], device) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Token id lists -> (ids, attention_mask), both (n_rows, longest), padded on the left with 0."""
    longest = max(map(len, rows))
    ids = torch.tensor([[0] * (longest - len(row)) + row for row in rows], device=device)
    mask = torch.tensor([[0] * (longest - len(row)) + [1] * len(row) for row in rows], device=device)
    return ids, mask


def describe(token_ids: torch.LongTensor, key: int, tokenizer) -> dict:
    """Text, token start offsets and the watermark view of one generated row, using the pair's key."""
    ids = token_ids[None]
    g_values, mask = processor(key, ids.device).compute_g_values_and_mask(ids, eos_token_id=-1)  # positions NGRAM_LEN-1 ... n-1
    g_mean = np.full(len(token_ids), np.nan, dtype=np.float16)  # the first 4 tokens have no full 5-gram
    g_mean[NGRAM_LEN - 1:] = g_values[0].mean(-1).cpu().numpy()
    ids_list = token_ids.tolist()
    prefixes = tokenizer.batch_decode([ids_list[:i] for i in range(len(ids_list))])  # token i starts where the text of tokens 0..i-1 ends
    return {"text": tokenizer.decode(ids_list), "token_ids": np.array(ids_list, dtype=np.int32),
            "token_starts": np.array([len(prefix) for prefix in prefixes], dtype=np.int32),
            "scored": (mask[0].nonzero()[:, 0] + NGRAM_LEN - 1).cpu().numpy().astype(np.int32), "g_mean": g_mean,
            "p_value": p_values(ids, key)[0]}


def main():
    """Generate watermarked + unwatermarked text pairs for the prompts not yet in data/watermarked/, one parquet shard per batch."""
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    model = load_nemotron(device)
    prompts = load_prompts()  # prompt id = position in this list
    chats = {i: tokenizer.apply_chat_template([{"role": "user", "content": prompt["prompt"]}], add_generation_prompt=True,
                                              enable_thinking=False, return_dict=True)["input_ids"] for i, prompt in enumerate(prompts)}
    chosen = [i for i in chats if len(chats[i]) <= MAX_PROMPT_TOKENS][:N_PROMPTS]
    # Batches hold prompts of about the same length: padding changes the model's output slightly (numerically), so keep it minimal.
    done = done_prompts()
    todo = [i for i in sorted(chosen, key=lambda i: (len(chats[i]), i)) if i not in done]
    n_shards, started = len(list(OUT.glob("*.parquet"))), time.monotonic()
    for batch_start in range(0, len(todo), BATCH_PROMPTS):
        prompt_ids = todo[batch_start:batch_start + BATCH_PROMPTS]
        keys = {i: random.Random(i).randrange(2**63) for i in prompt_ids}  # fixed per prompt, so a resumed run makes the same choices
        temperatures = {i: random.Random(i).choice(TEMPERATURES) for i in prompt_ids}
        ids, mask = left_pad([chats[i] for i in prompt_ids for _ in range(2)], device)  # rows: prompt watermarked, its twin, next prompt ...
        torch.manual_seed(prompt_ids[0])
        rows = generate(model, ids, mask, [watermark for i in prompt_ids for watermark in (processor(keys[i], device), NoWatermark())],
                        [temperatures[i] for i in prompt_ids for _ in range(2)], MAX_TOKENS, tokenizer.eos_token_id)
        records = []
        for row_number, token_ids in enumerate(rows):
            i, watermarked = prompt_ids[row_number // 2], row_number % 2 == 0
            records.append({"text_id": f"wm_{i}_{int(not watermarked)}", "prompt_id": i, **prompts[i], "temperature": temperatures[i],
                            "key": keys[i], "watermarked": watermarked, "finish_reason": "eos" if len(token_ids) < MAX_TOKENS else "length",
                            **describe(token_ids, keys[i], tokenizer)})
        shard = OUT / f"shard_{n_shards:05d}.parquet"
        pd.DataFrame(records).to_parquet(shard.with_suffix(".tmp"))
        shard.with_suffix(".tmp").rename(shard)  # atomic: a crash never leaves half a shard
        n_shards += 1
        finished = batch_start + len(prompt_ids)
        print(f"{finished}/{len(todo)} prompts of this run saved (prompt length {len(chats[prompt_ids[-1]])} tokens): "
              f"{sum(map(len, rows))} new tokens, {finished * 2 / ((time.monotonic() - started) / 60):.1f} texts/min", flush=True)


if __name__ == "__main__":
    main()
