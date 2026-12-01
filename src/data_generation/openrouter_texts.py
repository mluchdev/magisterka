import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path

import pandas as pd
from openai import APIConnectionError, APIStatusError, OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from data.watermark_data import read_watermarked
from data_generation.watermarked_texts import MAX_TOKENS, USER

MODEL = "deepseek/deepseek-v4.1-flash-1017"
PROVIDER = {"only": ["sail-research/fp4/us"], "allow_fallbacks": False}
OUT = DATA / "openrouter" / "deepseek-v4.1-flash"
N_TEXTS = 10_000  # the pairs 0 .. N_TEXTS-1 of data/watermarked_news: same urls, prompts and temperatures as Nemotron's texts
WORKERS = 16
SHARD_TEXTS = 64
REWRITE_SHARE = 0.2  # share of pairs whose saved text is DeepSeek's rewrite of its own article (OTB task E3)
# OTB's self-rewriting prompt (La Cava et al. App. B, Fig. 2)
REWRITE_SYSTEM = ("You are an expert in rewriting text. You are given a text and you are required to rewrite it in a more human way. Make it a bit more creative. You are allowed to change the structure, style, and tone of the text, as well as the words. You are required to ensure that the original meaning is preserved.")
REWRITE_USER = "Please, rewrite the following text in a more coherent and human-alike way: {text}"

stop = threading.Event()
key = re.search(r'OPENROUTER_API_KEY="?([^"\s]+)', (Path.home() / ".zshrc").read_text())[1]
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=600, max_retries=0)  # request() retries itself


def complete(messages: list[dict], temperature: float, prompt_id: int):
    for attempt in count():
        try:
            reply = client.chat.completions.create(
                model=MODEL, messages=messages, max_tokens=MAX_TOKENS, temperature=temperature,
                extra_body={"provider": PROVIDER, "reasoning": {"enabled": False}})
            choice = reply.choices[0]
            assert choice.finish_reason in ("stop", "length") and choice.message.content.strip()
            return reply
        except (APIStatusError, APIConnectionError, AssertionError, TypeError, IndexError) as error:  # OpenRouter sends errors also inside a 200
            wait = min(2 * 1.5 ** attempt, 30) * random.uniform(0.5, 1.5)
            print(f"pair {prompt_id}: {type(error).__name__} {str(error)[:200]}, try {attempt + 1} failed, waiting {wait:.0f} s", flush=True)
            if stop.wait(wait):
                raise KeyboardInterrupt


def is_rewritten(prompt_id: int) -> bool:
    # own seed string: random.Random(prompt_id) already drew the pair's key and temperature
    return random.Random(f"rewrite {prompt_id}").random() < REWRITE_SHARE


def request(pair) -> dict:
    """One article for one database pair: OTB's news prompt (no system message), the pair's temperature.
    For a rewritten pair, DeepSeek then rewrites that article with OTB's self-rewriting prompt (E3) and `text` is the rewrite."""
    news = [{"role": "user", "content": USER.format(title=pair.title, category=pair.category, date=pair.date)}]
    first = complete(news, pair.temperature, pair.prompt_id)
    reply = first
    rewritten = is_rewritten(pair.prompt_id)
    if rewritten:
        rewrite = [{"role": "system", "content": REWRITE_SYSTEM},
                   {"role": "user", "content": REWRITE_USER.format(text=first.choices[0].message.content)}]
        reply = complete(rewrite, pair.temperature, pair.prompt_id)
    return {"text_id": f"{OUT.name}_{pair.prompt_id}", "prompt_id": pair.prompt_id, "url": pair.url, "split": pair.split, "title": pair.title,
            "category": pair.category, "date": pair.date, "temperature": pair.temperature, "model": MODEL, "rewritten": rewritten,
            "text": reply.choices[0].message.content, "finish_reason": reply.choices[0].finish_reason,
            "completion_tokens": reply.usage.completion_tokens, "reasoning_tokens": reply.usage.completion_tokens_details.reasoning_tokens,
            "first_text": first.choices[0].message.content, "first_finish_reason": first.choices[0].finish_reason}


def save(rows: list[dict], number: int):
    shard = OUT / f"shard_{number:05d}.parquet"
    pd.DataFrame(rows).to_parquet(shard.with_suffix(".tmp"))
    shard.with_suffix(".tmp").rename(shard)


def main():
    """Generate the texts of every pair not yet in OUT, WORKERS requests at once, saved in order every SHARD_TEXTS texts.
    Ctrl+C saves the texts finished in order; the rest are dropped and made again on the next run."""
    OUT.mkdir(parents=True, exist_ok=True)
    shards = sorted(OUT.glob("shard_*.parquet"))
    done = set(pd.read_parquet(shards, columns=["prompt_id"]).prompt_id) if shards else set()
    pairs = read_watermarked(["prompt_id", "source", "url", "split", "title", "category", "date", "temperature"])
    pairs = pairs[(pairs.source == "watermarked") & (pairs.prompt_id < N_TEXTS) & ~pairs.prompt_id.isin(done)].sort_values("prompt_id")
    print(f"{len(done)} texts done, {len(pairs)} to generate", flush=True)
    pool = ThreadPoolExecutor(WORKERS)
    rows, n_shards, saved, tokens = [], len(shards), 0, 0
    try:
        for row in pool.map(request, pairs.itertuples()):  # all queued at once, results come back in order
            rows.append(row)
            tokens += row["completion_tokens"]
            if len(rows) == SHARD_TEXTS:
                save(rows, n_shards)
                n_shards, saved, rows = n_shards + 1, saved + len(rows), []
                print(f"{len(done) + saved}/{len(done) + len(pairs)} saved, mean {tokens / saved:.0f} tokens per text", flush=True)
    except KeyboardInterrupt:
        stop.set()
        print("Ctrl+C: saving the texts finished in order, the rest are dropped", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if rows:
        save(rows, n_shards)
    print(f"{saved + len(rows)} texts saved in this run", flush=True)


if __name__ == "__main__":
    main()
