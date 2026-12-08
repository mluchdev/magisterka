import os
import signal
import sys
import time
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import OBSERVER_MODEL
from data_generation.watermarked_texts import USER, describe, load_pairs, save_shard
from encoding_experiments.nemotron_fp8 import load_nemotron
from spoofing.commons import (ATTACKER, CHAT_DATE, CORPORA, VICTIM_TEMPERATURE, WATERMARK_HISTORY, WATERMARK_NGRAM, texts_folder,
                              tokens_folder)
from synthid.watermark import DEPTH, TOP_K, Job, generate, processor

BATCH_ROWS = 12  # rows generated at once (continuous batching); 8 GB GPU
SHARD_TEXTS = 32  # finished texts per parquet shard
MAX_TOKENS = 1024  # Nemotron news articles are ~740 tokens on average
SEED = 0
CORPUS = "known"  # which corpus of commons.CORPORA to write: "victim" (attacked key) or "known" (the attacker's own key)
HELD_OUT = 500  # the last HELD_OUT texts of a corpus are never used by the attacker: genuine watermarked references for the evaluation
LOGIT_CHUNK = 200  # positions turned into log-probabilities at once: 200 x 128k vocabulary in float32 = 0.1 GB


def done_texts(folder: Path) -> set[int]:
    return set(pd.read_parquet(folder, columns=["prompt_id"]).prompt_id) if any(folder.glob("*.parquet")) else set()


def text_record(job: Job, pair: dict, tokens: list[int], tokenizer) -> dict:
    record = {"text_id": f"{CORPUS}_{job.pair}", "prompt_id": job.pair}
    for column in ["url", "split", "title", "category", "date"]:
        record[column] = pair[column]
    record["prompt"] = tokenizer.decode(job.prompt_ids)
    record["temperature"] = job.temperature
    record["key"] = job.key
    record["held_out"] = job.pair >= CORPORA[CORPUS].positions.stop - HELD_OUT
    record["finish_reason"] = "eos" if len(tokens) < MAX_TOKENS else "length"
    return record | describe(tokens, job.key, tokenizer, WATERMARK_NGRAM, WATERMARK_HISTORY)


def news_chat(row) -> list[dict]:
    """The user turn the victim got for this row."""
    return [{"role": "user", "content": USER.format(title=row.title, category=row.category, date=row.date)}]


def pending_jobs(pairs: dict[int, dict], done: set[int], tokenizer) -> list[Job]:
    jobs = []
    for position, pair in pairs.items():
        if position in done:
            continue
        chat = [{"role": "user", "content": USER.format(**pair)}]
        encoded = tokenizer.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False, return_dict=True)
        jobs.append(Job(position, True, encoded["input_ids"], CORPORA[CORPUS].key, VICTIM_TEMPERATURE))
    return jobs


def generate_texts():
    folder = texts_folder(CORPUS)
    positions = CORPORA[CORPUS].positions
    folder.mkdir(parents=True, exist_ok=True)
    done = done_texts(folder)
    print(f"{CORPUS}: {len(done)} of {len(positions)} texts done", flush=True)
    if len(done) == len(positions):  # generate() cannot start without a job
        return
    tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    pairs = dict(zip(positions, load_pairs(positions)))
    jobs = pending_jobs(pairs, done, tokenizer)
    model = load_nemotron(torch.device("cuda"))
    torch.manual_seed(SEED + len(done))
    records = []  # finished texts not saved yet
    n_shards = len(list(folder.glob("*.parquet")))
    n_saved, n_tokens, started = 0, 0, time.monotonic()
    try:
        for job, tokens in generate(model, jobs, MAX_TOKENS, tokenizer.eos_token_id, BATCH_ROWS, WATERMARK_NGRAM, WATERMARK_HISTORY):
            records.append(text_record(job, pairs[job.pair], tokens, tokenizer))
            n_tokens += len(tokens)
            if len(records) == SHARD_TEXTS:
                save_shard(records, folder, n_shards)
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
        save_shard(records, folder, n_shards)
    print(f"{n_saved + len(records)} texts saved in this run, {len(done) + n_saved + len(records)} in total", flush=True)


def victim_ids_of_llama_tokens(llama_tokenizer, vocab: int) -> torch.Tensor:
    """Llama token id -> Nemotron token id with the same text, -1 if there is none."""
    victim_tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    special = set(llama_tokenizer.all_special_ids) | set(llama_tokenizer.added_tokens_decoder)
    tokens = [token for token in range(vocab) if token not in special]
    texts = llama_tokenizer.batch_decode([[token] for token in tokens])
    encodings = victim_tokenizer(texts, add_special_tokens=False).input_ids
    victim_ids = torch.full((vocab,), -1)
    for token, text, encoding in zip(tokens, texts, encodings):
        if len(encoding) == 1 and "\ufffd" not in text:
            victim_ids[token] = encoding[0]
    return victim_ids


def g_bits(watermark, previous: torch.Tensor, following: torch.Tensor) -> torch.Tensor:
    """Returns the g-values of each pair packed into an int: bit l = layer l."""
    pairs = torch.stack([previous, following], dim=-1)[None]  # the library wants (batch, pairs, ngram_len)
    g_values = watermark.compute_g_values_from_ngrams(pairs)[0]  # (k, DEPTH) of 0.0 / 1.0
    layers = torch.arange(DEPTH, device=g_values.device)
    return (g_values.long() << layers).sum(-1).int()


def same_characters(llama_offsets: list[tuple[int, int]], victim_starts: np.ndarray, text_length: int) -> np.ndarray:
    victim_ends = list(victim_starts[1:]) + [text_length]
    positions = {(int(start), int(end)): i for i, (start, end) in enumerate(zip(victim_starts, victim_ends))}
    return np.array([positions.get(tuple(offset), -1) for offset in llama_offsets])


@torch.no_grad()
def text_features(model, tokenizer, row, victim_ids: torch.Tensor, watermark) -> dict:
    prompt = tokenizer.apply_chat_template(news_chat(row), add_generation_prompt=True, date_string=CHAT_DATE, return_dict=True)["input_ids"]
    encoded = tokenizer(row.text, add_special_tokens=False, return_offsets_mapping=True)
    article = torch.tensor(encoded.input_ids, device="cuda")
    ids = torch.cat([torch.tensor(prompt, device="cuda"), article])
    # the last prompt token predicts article token 0 # might be changed
    hidden = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, len(prompt) - 1:-1]
    top_ids, top_logprobs, actual_logprob, actual_rank = [], [], [], []
    for start in range(0, len(article), LOGIT_CHUNK):
        logprobs = model.lm_head(hidden[start:start + LOGIT_CHUNK]).float().log_softmax(-1)
        actual = logprobs.gather(1, article[start:start + LOGIT_CHUNK, None])
        best = logprobs.topk(TOP_K)
        top_ids.append(best.indices)
        top_logprobs.append(best.values)
        actual_logprob.append(actual[:, 0])
        actual_rank.append((logprobs > actual).sum(-1))
    top_ids = torch.cat(top_ids)

    same = same_characters(encoded.offset_mapping, row.token_starts, len(row.text))
    previous = np.concatenate([[-1], same[:-1]])
    nemotron_position = np.where((previous >= 0) & (same == previous + 1), same, -1)
    victim_tokens = torch.tensor(row.token_ids, dtype=torch.long, device="cuda")

    actual_g = torch.full((len(article),), -1, dtype=torch.int32, device="cuda")
    aligned = torch.tensor(nemotron_position, device="cuda")
    has_pair = aligned >= 0
    actual_g[has_pair] = g_bits(watermark, victim_tokens[aligned[has_pair] - 1], victim_tokens[aligned[has_pair]])

    candidates = victim_ids[top_ids]  # (m, TOP_K) victim ids, -1 = no identical victim token
    previous_positions = torch.tensor(previous, device="cuda")
    previous_tokens = victim_tokens[previous_positions.clamp(min=0)][:, None].expand_as(candidates)
    known = (previous_positions >= 0)[:, None] & (candidates >= 0)
    top_g = torch.full(candidates.shape, -1, dtype=torch.int32, device="cuda")
    top_g[known] = g_bits(watermark, previous_tokens[known], candidates[known])

    return {"text_id": row.text_id, "llama_ids": np.array(encoded.input_ids, dtype=np.int32),
            "top_ids": top_ids.int().flatten().cpu().numpy(), "top_logprobs": torch.cat(top_logprobs).flatten().cpu().numpy(),
            "actual_logprob": torch.cat(actual_logprob).cpu().numpy(), "actual_rank": torch.cat(actual_rank).int().cpu().numpy(),
            "nemotron_position": nemotron_position.astype(np.int32), "previous_position": previous.astype(np.int32),
            "actual_g": actual_g.cpu().numpy(), "top_g": top_g.flatten().cpu().numpy()}


def token_features():
    """g-values (actual_g, top_g) are under the corpus' own key: labels for learning (known) or for evaluation only (victim)."""
    out = tokens_folder(CORPUS)
    out.mkdir(exist_ok=True)
    shards = [shard for shard in sorted(texts_folder(CORPUS).glob("shard_*.parquet")) if not (out / shard.name).exists()]
    print(f"token features: {len(shards)} {CORPUS} shards to do", flush=True)
    if not shards:
        return
    torch.cuda.empty_cache()  # Nemotron of the generation phase
    tokenizer = transformers.AutoTokenizer.from_pretrained(ATTACKER)
    model = transformers.AutoModelForCausalLM.from_pretrained(ATTACKER, dtype=torch.float32, device_map="cuda").eval()
    victim_ids = victim_ids_of_llama_tokens(tokenizer, model.config.vocab_size).cuda()
    watermark = processor(CORPORA[CORPUS].key, torch.device("cuda"), WATERMARK_NGRAM, WATERMARK_HISTORY)
    columns = ["text_id", "title", "category", "date", "text", "token_ids", "token_starts"]
    started = time.monotonic()
    for done, shard in enumerate(shards, start=1):
        texts = pd.read_parquet(shard, columns=columns)
        records = [text_features(model, tokenizer, row, victim_ids, watermark) for row in texts.itertuples()]
        save_shard(records, out, int(shard.stem.removeprefix("shard_")))
        minutes = (time.monotonic() - started) / 60
        print(f"{done}/{len(shards)} shards: {done * SHARD_TEXTS / minutes:.0f} texts/min", flush=True)


def main():
    generate_texts()
    token_features()


if __name__ == "__main__":
    main()
