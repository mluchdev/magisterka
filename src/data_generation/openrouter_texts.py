import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path

import pandas as pd
import requests
from openai import APIConnectionError, APIStatusError, OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from data.watermark_data import read_watermarked
from data_generation.watermarked_texts import MAX_TOKENS, USER, save_shard

MODEL = "openai/gpt-6.2-sol"
OUT = DATA / "openrouter" / "gpt-6.2-sol"
# Sol cannot turn thinking off (400 "Reasoning is mandatory"); at "low" it used 0 thinking tokens on a news prompt.
# Sol ignores temperature (T 1.9 gave the same text as 0.7): the `temperature` column is what was asked, not what was used.
OPTIONS = {"reasoning": {"effort": "low"}}
REPLY_TOKENS = MAX_TOKENS + 400  # max_tokens also covers thinking; the batch's cost estimate counts every request at this
# DeepSeek run: MODEL = "deepseek/deepseek-v4.1-flash-1017", OUT = DATA / "openrouter" / "deepseek-v4.1-flash", BATCH = False,
# OPTIONS = {"provider": {"only": ["sail-research/fp4/us"], "allow_fallbacks": False}, "reasoning": {"enabled": False}},
# REPLY_TOKENS = MAX_TOKENS
BATCH = True  # OpenRouter's batch API: half price, one batch of BATCH_TEXTS articles at a time; False = WORKERS requests at once
N_TEXTS = 10_000  # the pairs 0 .. N_TEXTS-1 of data/watermarked_news: same urls, prompts and temperatures as Nemotron's texts
WORKERS = 16
SHARD_TEXTS = 64  # without BATCH
BATCH_TEXTS = 512  # with BATCH: one batch = one shard
POLL_SECONDS = 30
PENDING = OUT / "pending_batches.json"  # submitted batches not yet saved: a new run collects them instead of paying again
REWRITE_SHARE = 0.2  # share of pairs whose saved text is the model's rewrite of its own article (OTB task E3)
# OTB's self-rewriting prompt (La Cava et al. App. B, Fig. 2)
REWRITE_SYSTEM = ("You are an expert in rewriting text. You are given a text and you are required to rewrite it in a more human way. Make it a bit more creative. You are allowed to change the structure, style, and tone of the text, as well as the words. You are required to ensure that the original meaning is preserved.")
REWRITE_USER = "Please, rewrite the following text in a more coherent and human-alike way: {text}"

stop = threading.Event()
key = re.search(r'OPENROUTER_API_KEY="?([^"\s]+)', (Path.home() / ".zshrc").read_text())[1]
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=600, max_retries=0)  # complete() retries itself


class OutOfCredits(Exception):
    pass


def pause(seconds: float):
    """Waits; Ctrl+C (sets `stop`) ends the wait at once and raises KeyboardInterrupt."""
    if stop.wait(seconds):
        raise KeyboardInterrupt


def wait_before_retry(attempt: int, what: str, problem: str, longest: float):
    wait = min(2 * 1.5 ** attempt, longest) * random.uniform(0.5, 1.5)
    print(f"{what}: {problem}, try {attempt + 1} failed, waiting {wait:.0f} s", flush=True)
    pause(wait)


def news_messages(pair) -> list[dict]:
    """OTB's news prompt, no system message."""
    return [{"role": "user", "content": USER.format(title=pair.title, category=pair.category, date=pair.date)}]


def rewrite_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": REWRITE_USER.format(text=text)}]


def is_rewritten(prompt_id: int) -> bool:
    # own seed string: random.Random(prompt_id) already drew the pair's key and temperature
    return random.Random(f"rewrite {prompt_id}").random() < REWRITE_SHARE


def content(reply: dict) -> str:
    return reply["choices"][0]["message"]["content"] or ""


def usable(reply: dict) -> bool:
    return reply["choices"][0]["finish_reason"] in ("stop", "length") and content(reply).strip() != ""


def row(pair, first: dict, reply: dict) -> dict:
    """first: the reply to the news prompt; reply: the rewrite of it, or `first` again for a pair that is not rewritten
    (chat completions as dicts)."""
    return {"text_id": f"{OUT.name}_{pair.prompt_id}", "prompt_id": pair.prompt_id, "url": pair.url, "split": pair.split, "title": pair.title,
            "category": pair.category, "date": pair.date, "temperature": pair.temperature, "model": MODEL,
            "rewritten": is_rewritten(pair.prompt_id), "text": content(reply), "finish_reason": reply["choices"][0]["finish_reason"],
            "completion_tokens": reply["usage"]["completion_tokens"],
            "reasoning_tokens": reply["usage"]["completion_tokens_details"]["reasoning_tokens"],
            "first_text": content(first), "first_finish_reason": first["choices"][0]["finish_reason"]}


def save(rows: list[dict]):
    save_shard(rows, OUT, len(list(OUT.glob("shard_*.parquet"))))


# ---- one request at a time (BATCH = False) ----

def complete(messages: list[dict], temperature: float, prompt_id: int) -> dict:
    for attempt in count():
        try:
            reply = client.chat.completions.create(model=MODEL, messages=messages, max_tokens=REPLY_TOKENS, temperature=temperature,
                                                   extra_body=OPTIONS).model_dump()
            assert usable(reply)
            return reply
        except (APIStatusError, APIConnectionError, AssertionError, TypeError, IndexError) as error:  # OpenRouter sends errors also inside a 200
            wait_before_retry(attempt, f"pair {prompt_id}", f"{type(error).__name__} {str(error)[:200]}", longest=30)


def request(pair) -> dict:
    """One article for one database pair, at the pair's temperature; for a rewritten pair the model then rewrites it (E3)."""
    first = complete(news_messages(pair), pair.temperature, pair.prompt_id)
    reply = complete(rewrite_messages(content(first)), pair.temperature, pair.prompt_id) if is_rewritten(pair.prompt_id) else first
    return row(pair, first, reply)


def generate_one_by_one(pairs: pd.DataFrame, n_done: int):
    """WORKERS requests at once, saved in order every SHARD_TEXTS texts. Ctrl+C saves the texts finished in order."""
    pool = ThreadPoolExecutor(WORKERS)
    rows, saved, tokens = [], 0, 0
    try:
        for finished in pool.map(request, pairs.itertuples()):  # all queued at once, results come back in order
            rows.append(finished)
            tokens += finished["completion_tokens"]
            if len(rows) == SHARD_TEXTS:
                save(rows)
                saved, rows = saved + len(rows), []
                print(f"{n_done + saved}/{n_done + len(pairs)} saved, mean {tokens / saved:.0f} tokens per text", flush=True)
    except KeyboardInterrupt:
        stop.set()
        print("Ctrl+C: saving the texts finished in order, the rest are dropped", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if rows:
        save(rows)
    print(f"{saved + len(rows)} texts saved in this run", flush=True)


# ---- batch API (BATCH = True) ----

def api(method: str, path: str, **kwargs) -> requests.Response:
    """One call to OpenRouter's API; retries connection errors, 429 and 5xx, returns every other answer."""
    for attempt in count():
        try:
            response = requests.request(method, f"https://openrouter.ai/api/v1/{path}", headers={"Authorization": f"Bearer {key}"},
                                        timeout=120, **kwargs)
            if response.status_code != 429 and response.status_code < 500:
                return response
            problem = f"{response.status_code} {response.text[:200]}"
        except requests.RequestException as error:
            problem = f"{type(error).__name__} {str(error)[:200]}"
        wait_before_retry(attempt, f"{method} {path}", problem, longest=60)


def submit(conversations: dict[int, tuple[list[dict], float]]) -> str:
    """conversations: prompt_id -> (messages, temperature). Returns the batch id.
    OpenRouter checks the batch's cost estimate (every request at REPLY_TOKENS) against the balance: 402 = OutOfCredits."""
    batch_requests = [{"custom_id": str(prompt_id), "body": {"model": MODEL, "messages": messages, "max_tokens": REPLY_TOKENS,
                                                        "temperature": temperature, **OPTIONS}}
                      for prompt_id, (messages, temperature) in conversations.items()]
    # endpoint and model must come before requests: OpenRouter streams the body
    response = api("POST", "batches", json={"endpoint": "/v1/chat/completions", "model": MODEL, "requests": batch_requests})
    if response.status_code == 402:
        raise OutOfCredits(response.text[:300])
    response.raise_for_status()
    return response.json()["id"]


def collect(batch_id: str) -> dict[int, dict]:
    """Waits until the batch ends. Returns prompt_id -> chat completion of every request that came back with text; failed
    requests are printed and left out (their pairs are made again by a later batch)."""
    while True:
        response = api("GET", f"batches/{batch_id}")
        if response.status_code == 402:  # finished, but the results are withheld until its cost is paid
            raise OutOfCredits(response.text[:300])
        if response.status_code == 404:  # seen for a few seconds right after submitting
            print(f"batch {batch_id}: not visible yet", flush=True)
        else:
            response.raise_for_status()
            batch = response.json()
            counts = batch["request_counts"]
            print(f"batch {batch_id}: {batch['status']}, {counts['completed']} done, {counts['failed']} failed of {counts['total']}", flush=True)
            if batch["status"] in ("completed", "failed", "cancelled", "expired"):
                break
        pause(POLL_SECONDS)
    if batch["error"]:
        print(f"batch {batch_id}: {batch['error']['message']}", flush=True)
    if batch["usage"]:
        print(f"batch {batch_id}: cost ${batch['usage']['cost']:.3f}, {batch['usage']['completion_tokens']} completion tokens", flush=True)
    replies = {}
    for result in batch["results"] or []:  # a failed batch has no results
        if result["error"] is None and usable(result["response"]["body"]):
            replies[int(result["custom_id"])] = result["response"]["body"]
        else:
            print(f"pair {result['custom_id']} failed: {str(result['error'] or result['response']['body'])[:300]}", flush=True)
    return replies


def write_pending(pending: list[dict]):
    PENDING.with_suffix(".tmp").write_text(json.dumps(pending, indent=1))
    PENDING.with_suffix(".tmp").rename(PENDING)


def finish(pending: list[dict], pairs: dict[int, tuple]) -> list[dict]:
    """pending[0] = {"first": batch id of the news prompts, "rewrite": batch id of the rewrites (once submitted), "prompt_ids"}.
    Collects the first batch, submits (recorded in PENDING) and collects the rewrites of the pairs that are rewritten.
    Returns the finished rows; a rewritten pair whose rewrite failed is left out. OutOfCredits for the rewrites leaves the
    entry in PENDING without "rewrite": the next run collects the first batch again and submits only the rewrites."""
    entry = pending[0]
    firsts = collect(entry["first"])
    wanted = [prompt_id for prompt_id in firsts if is_rewritten(prompt_id)]
    rewrites = {}
    if wanted:
        if "rewrite" not in entry:
            entry["rewrite"] = submit({prompt_id: (rewrite_messages(content(firsts[prompt_id])), pairs[prompt_id].temperature)
                                       for prompt_id in wanted})
            write_pending(pending)
        rewrites = collect(entry["rewrite"])
    return [row(pairs[prompt_id], first, rewrites.get(prompt_id, first)) for prompt_id, first in firsts.items()
            if not is_rewritten(prompt_id) or prompt_id in rewrites]


def generate_in_batches(pairs: pd.DataFrame, n_done: int):
    """One batch of BATCH_TEXTS news prompts at a time (plus one batch of its rewrites) -> one shard, until every pair is done or
    the credits run out (the batch is halved after a 402, down to one text). Ctrl+C keeps the submitted batches in PENDING."""
    pending = json.loads(PENDING.read_text()) if PENDING.exists() else []
    waiting = {prompt_id for entry in pending for prompt_id in entry["prompt_ids"]}
    by_id = {pair.prompt_id: pair for pair in pairs.itertuples()}
    todo = [prompt_id for prompt_id in by_id if prompt_id not in waiting]
    size, saved = BATCH_TEXTS, 0
    try:
        while pending or todo:
            if not pending:
                chunk = todo[:size]
                try:
                    batch_id = submit({prompt_id: (news_messages(by_id[prompt_id]), by_id[prompt_id].temperature) for prompt_id in chunk})
                except OutOfCredits as error:
                    if size == 1:
                        print(f"out of credits: {error}", flush=True)
                        break
                    size //= 2
                    print(f"402 for the batch's cost estimate, trying {size} texts", flush=True)
                    continue
                todo = todo[size:]
                pending.append({"first": batch_id, "prompt_ids": chunk})
                write_pending(pending)
            rows = finish(pending, by_id)
            if rows:
                save(rows)
            pending.pop(0)
            write_pending(pending)
            saved += len(rows)
            print(f"{n_done + saved}/{n_done + len(pairs)} saved", flush=True)
    except KeyboardInterrupt:
        print(f"Ctrl+C: {len(pending)} submitted batches stay in {PENDING.name}, the next run collects them", flush=True)
    except OutOfCredits as error:
        print(f"out of credits (submitted batches stay in {PENDING.name}, the next run collects them): {error}", flush=True)
    print(f"{saved} texts saved in this run", flush=True)


def main():
    """Generate the texts of every pair not yet in OUT."""
    OUT.mkdir(parents=True, exist_ok=True)
    shards = sorted(OUT.glob("shard_*.parquet"))
    done = set(pd.read_parquet(shards, columns=["prompt_id"]).prompt_id) if shards else set()
    pairs = read_watermarked(["prompt_id", "source", "url", "split", "title", "category", "date", "temperature"])
    pairs = pairs[(pairs.source == "watermarked") & (pairs.prompt_id < N_TEXTS) & ~pairs.prompt_id.isin(done)].sort_values("prompt_id")
    print(f"{len(done)} texts done, {len(pairs)} to generate", flush=True)
    if BATCH:
        generate_in_batches(pairs, len(done))
    else:
        generate_one_by_one(pairs, len(done))


if __name__ == "__main__":
    main()
