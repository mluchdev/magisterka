import csv
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import numpy as np
from datasets import load_dataset
from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import DATA, OBSERVER_MODEL

OUT = DATA / "synthid"
N_TEXTS = 5000  # total size of the database; a run continues until index.csv has this many texts
MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
TEMPERATURES = [0.5, 0.7, 1.0]  # the SynthID-Text paper samples the temperature of each text from these
TOP_K = 20  # the API refuses more than 20 candidates per position
MAX_TOKENS, SHARD_TEXTS = 1000, 32
WORKERS = 5  # the API runs about 5 requests of this key at once and answers 429 to the rest, more threads only add errors
SAMPLES = 4  # texts per request (API parameter n): 4 texts take as long as 1
SUFFIX = "\n\nWrite a long, detailed response (at least 800 words)."  # many prompts are short role-play stubs
SLOT = re.compile(r"\$\{([^:}]*)(?::([^}]*))?\}")  # template slot ${Name:default} in prompts.chat

stop = threading.Event()
key = re.search(r'NVIDIA_API_KEY="?([^"\s]+)', (Path.home() / ".zshrc").read_text())[1]
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=key, timeout=600, max_retries=0)  # request() retries itself
prompts = [r for r in load_dataset("fka/prompts.chat", split="train") if r["type"] == "TEXT" and r["prompt"].strip()]
random.Random(0).shuffle(prompts)


@dataclass
class Text:
    n: int  # text number
    seed: int  # API seed = number of the first text of its request (texts with one seed share prompt and temperature)
    act: str
    prompt: str
    text: str
    finish_reason: str
    token_ids: np.ndarray  # (length,) int32, the generated tokens
    chosen_logprob: np.ndarray  # (length,) float32, log-prob of each generated token
    top_ids: np.ndarray  # (length, TOP_K) int32, most likely tokens per position, column 0 = top-1
    top_logprobs: np.ndarray  # (length, TOP_K) float32
    temperature: float
    seconds: float  # its share of the time its request took in a thread, retries included


def request(prompt, seed, temperature, samples):
    """One API request = `samples` completions of one prompt with log-probs. On API errors or an incomplete reply it waits and retries until Ctrl+C."""
    for attempt in count():
        try:
            reply = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=MAX_TOKENS, temperature=temperature, top_p=1, seed=seed,
                n=samples, logprobs=True, top_logprobs=TOP_K, extra_body={"return_tokens_as_token_ids": True, "chat_template_kwargs": {"enable_thinking": False}})
            positions = [position for choice in reply.choices for position in choice.logprobs.content]
            assert len(reply.choices) == samples and len(positions) == reply.usage.completion_tokens
            assert all(len(position.top_logprobs) >= TOP_K for position in positions)
            return reply.choices
        except (RateLimitError, InternalServerError, APIConnectionError, AssertionError, AttributeError, TypeError) as error:
            wait = min(2 * 1.5 ** attempt, 15) * random.uniform(0.5, 1.5)  # short, so a thread is back as soon as the API has room
            print(f"text {seed}: {type(error).__name__}, try {attempt + 1} failed, waiting {wait:.0f} s", flush=True)
            if stop.wait(wait):
                raise KeyboardInterrupt


def generate(numbers):
    """Generate the texts with these numbers in one request: same prompt and temperature, independent samples. Returns a list of Text."""
    started = time.monotonic()
    row = prompts[numbers[0] % len(prompts)]
    prompt = SLOT.sub(lambda m: m[2] if m[2] is not None else m[1], row["prompt"]).strip() + SUFFIX  # slots get their defaults
    temperature = random.Random(numbers[0]).choice(TEMPERATURES)  # fixed per request, so a resumed run picks the same
    choices = request(prompt, numbers[0], temperature, len(numbers))
    seconds = time.monotonic() - started
    print(f"texts {numbers[0]}-{numbers[-1]} done (temperature {temperature}): "
          f"{'+'.join(str(len(choice.logprobs.content)) for choice in choices)} tokens in {seconds:.0f} s", flush=True)
    to_id = lambda token: int(token.removeprefix("token_id:"))  # the API returns "token_id:1784" instead of the string
    texts = []
    for n, choice in zip(numbers, choices):
        positions = choice.logprobs.content
        # the API lists the sampled token first, then the rest by rank, and adds it as a 21st entry when it is outside the top 20
        top = [sorted(p.top_logprobs, key=lambda t: -t.logprob)[:TOP_K] for p in positions]
        texts.append(Text(n, numbers[0], row["act"], prompt, choice.message.content, choice.finish_reason,
                          np.array([to_id(p.token) for p in positions], dtype=np.int32), np.array([p.logprob for p in positions], dtype=np.float32),
                          np.array([[to_id(t.token) for t in p] for p in top], dtype=np.int32).reshape(-1, TOP_K),
                          np.array([[t.logprob for t in p] for p in top], dtype=np.float32).reshape(-1, TOP_K), temperature, seconds / len(numbers)))
    return texts


def save(texts, vocab, tokenizer):
    """Write one shard (arrays of these texts), append their rows to index.csv, add the strings of new token ids to vocab.json."""
    stack = lambda field: np.concatenate([getattr(t, field) for t in texts])
    lengths = [len(t.token_ids) for t in texts]
    np.savez(OUT / f"shard_{texts[0].n:06d}.npz", offsets=np.cumsum([0] + lengths), token_ids=stack("token_ids"),
             chosen_logprob=stack("chosen_logprob"), top_ids=stack("top_ids"), top_logprobs=stack("top_logprobs"))
    new_file = not (OUT / "index.csv").exists()
    with (OUT / "index.csv").open("a", newline="") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["text_id", "act", "prompt", "text", "finish_reason", "n_tokens", "seed", "temperature"])
        writer.writerows([f"synthid_{t.n}", t.act, t.prompt, t.text, t.finish_reason, length, t.seed, t.temperature] for t, length in zip(texts, lengths))
    seen = np.unique(np.concatenate([stack("token_ids"), stack("top_ids").ravel()])).tolist()
    new_ids = [i for i in seen if str(i) not in vocab]
    vocab.update(zip(map(str, new_ids), tokenizer.batch_decode([[i] for i in new_ids])))  # a lone byte of a character decodes to "�"
    (OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))


def main():
    """Generate the texts missing from data/synthid/index.csv, saving every SHARD_TEXTS in order. Ctrl+C drops the unsaved texts."""
    OUT.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(sys.maxsize)
    done = sum(1 for _ in csv.reader((OUT / "index.csv").open(newline=""))) - 1 if (OUT / "index.csv").exists() else 0  # minus the header
    vocab = json.loads((OUT / "vocab.json").read_text()) if (OUT / "vocab.json").exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(OBSERVER_MODEL, local_files_only=True)  # same vocabulary as Ultra; the cache is enough
    pool = ThreadPoolExecutor(WORKERS)
    shard, saved, busy, started = [], 0, 0.0, time.monotonic()  # busy = seconds the saved texts spent in their threads
    try:
        # all requests are queued at once and come back in order, so one slow request never leaves the other threads idle
        requests = [range(first, min(first + SAMPLES, N_TEXTS)) for first in range(done, N_TEXTS, SAMPLES)]
        for texts in pool.map(generate, requests):
            shard += texts
            if len(shard) >= SHARD_TEXTS or shard[-1].n == N_TEXTS - 1:
                save(shard, vocab, tokenizer)
                saved, busy, shard = saved + len(shard), busy + sum(t.seconds for t in shard), []
                wall = time.monotonic() - started
                print(f"{done + saved}/{N_TEXTS} saved | this run: {saved / wall * 60:.1f} texts/min | one thread would take {busy:.0f} s, "
                      f"{wall:.0f} s with {WORKERS} threads = x{busy / wall:.1f} faster (at most x{WORKERS})", flush=True)
    except KeyboardInterrupt:
        stop.set()
        print("stopped, the unsaved texts are dropped; run again to resume")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)  # also after a crash, else the queued texts would keep running


if __name__ == "__main__":
    main()
