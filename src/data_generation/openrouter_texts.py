import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from data.watermark_data import read_watermarked
from data_generation.watermarked_texts import MAX_TOKENS, USER, save_shard

DATASET = "news"  # "mt_bench" / "mix" (MT_MODELS, plain OpenRouter) or "news" (the settings from BACKEND on)
# folder -> (model, OPTIONS)
MT_MODELS = {"deepseek-v4.1-flash": ("deepseek/deepseek-v4.1-flash-1017",
                                     {"provider": {"only": ["sail-research/fp4/us"], "allow_fallbacks": False}, "reasoning": {"enabled": False}}),
             "gpt-6.2-sol": ("openai/gpt-6.2-sol", {"reasoning": {"effort": "low"}})}
MT_QUESTIONS = DATA / "mt_bench" / "question.jsonl"
MT_TEMPERATURE = 0.7  # Sol ignores it
MT_REPLY_TOKENS = 4096
MIX_PROMPTS = DATA / "openrouter" / "mix_prompts.parquet"  # observer.py, TASK = "mix_prompts"
# mix_prompts kind -> instruction; words = the summarised text's word count
MIX_INSTRUCTIONS = {"opus": "Write a section of a machine learning research paper based on this summary. About {words} words. Reply with the text only, without a title.\n\nSummary: {summary}",
                    "human_topic": "Write a text based on this summary. About {words} words. Reply with the text only, without a title.\n\nSummary: {summary}"}
BACKEND = "claude_cli"  # "claude_cli" (subscription), "batch" (OpenRouter, half price) or "requests" (OpenRouter)
MODEL = "claude-opus-5-5"
OUT = DATA / "openrouter" / "claude-opus-5-5"
OPTIONS = {"reasoning": {"effort": "medium"}}  # OpenRouter only; Opus' thinking cannot be turned off
REPLY_TOKENS = 4096  # OpenRouter only; includes thinking
# Opus on the subscription: BACKEND = "claude_cli", MODEL = "claude-opus-5-5"
# Sol run: BACKEND = "batch", MODEL = "openai/gpt-6.2-sol", OUT = DATA / "openrouter" / "gpt-6.2-sol", N_TEXTS = 10_000,
# OPTIONS = {"reasoning": {"effort": "low"}} (thinking cannot be turned off), REPLY_TOKENS = MAX_TOKENS + 400
# DeepSeek run: BACKEND = "requests", MODEL = "deepseek/deepseek-v4.1-flash-1017", OUT = DATA / "openrouter" / "deepseek-v4.1-flash",
# OPTIONS = {"provider": {"only": ["sail-research/fp4/us"], "allow_fallbacks": False}, "reasoning": {"enabled": False}},
# REPLY_TOKENS = MAX_TOKENS, N_TEXTS = 10_000, WORKERS = 16
# The `temperature` column is not what was used for Opus (no such setting) and Sol (ignores it).
CLI_OPTIONS = ["--model", MODEL, "--effort", "medium", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
CLI_FOLDER = Path("/tmp/workspace")  # empty working directory (Claude Code tells the model its path)
CLI_FINISH = {"end_turn": "stop", "max_tokens": "length"}  # CLI stop_reason -> OpenRouter finish_reason
SESSION_SHARE = 0.8  # pause at this share of the account's 5-hour limit until it resets
N_TEXTS = 2377  # the pairs 0 .. N_TEXTS-1 of data/watermarked_news: same urls, prompts and temperatures as Nemotron's texts
WORKERS = 4
SHARD_TEXTS = 64  # without "batch"
BATCH_TEXTS = 512  # with "batch": one batch = one shard
POLL_SECONDS = 30
PENDING = OUT / "pending_batches.json"  # submitted batches not yet saved: a new run collects them instead of paying again

stop = threading.Event()
resume_at = 0.0  # epoch seconds: no new `claude -p` call before this
key = re.search(r'OPENROUTER_API_KEY="?([^"\s]+)', (Path.home() / ".zshrc").read_text())[1]
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=600, max_retries=0)


def pause(seconds: float):
    """Waits; Ctrl+C (sets `stop`) ends the wait at once and raises KeyboardInterrupt."""
    if stop.wait(seconds):
        raise KeyboardInterrupt


def news_prompt(pair) -> str:
    """OTB's news prompt."""
    return USER.format(title=pair.title, category=pair.category, date=pair.date)


def content(reply: dict) -> str:
    return reply["choices"][0]["message"]["content"]


def usable(reply: dict) -> bool:
    return reply["choices"][0]["finish_reason"] in ("stop", "length") and bool(content(reply))


def row(pair, reply: dict) -> dict:
    return {"text_id": f"{OUT.name}_{pair.prompt_id}", "prompt_id": pair.prompt_id, "url": pair.url, "split": pair.split, "title": pair.title,
            "category": pair.category, "date": pair.date, "temperature": pair.temperature, "model": MODEL,
            "text": content(reply), "finish_reason": reply["choices"][0]["finish_reason"],
            "completion_tokens": reply["usage"]["completion_tokens"],
            "reasoning_tokens": reply["usage"]["completion_tokens_details"]["reasoning_tokens"]}


def save(rows: list[dict]):
    save_shard(rows, OUT, len(list(OUT.glob("shard_*.parquet"))))


# ---- one request at a time (BACKEND = "claude_cli" or "requests") ----

def wait_for_session():
    while time.time() < resume_at:  # wall clock in short steps: also right after the computer was suspended
        pause(30)


def watch_session(window: dict):
    """window: the CLI's report on the 5-hour limit. Sets resume_at when SESSION_SHARE of it is used."""
    global resume_at
    if window["utilization"] >= SESSION_SHARE and window["resetsAt"] > resume_at:
        resume_at = window["resetsAt"]
        print(f"{window['utilization']:.0%} of the 5-hour limit used, pausing until {time.strftime('%H:%M', time.localtime(resume_at))}", flush=True)


def ask_claude(prompt: str) -> dict:
    """One `claude -p` call. Returns its answer as an OpenRouter chat completion."""
    wait_for_session()
    process = subprocess.run(["claude", "-p", *CLI_OPTIONS, "--system-prompt", ""], input=prompt,
                             cwd=CLI_FOLDER, capture_output=True, text=True, timeout=600)
    if process.returncode != 0:
        raise RuntimeError(f"claude -p failed: {process.stdout} {process.stderr}")
    events = [json.loads(line) for line in process.stdout.splitlines()]
    limits = [event["rate_limit_info"] for event in events if event["type"] == "rate_limit_event"]
    watch_session(limits[-1]["unifiedWindows"]["five_hour"])
    answer = events[-1]
    if answer["is_error"] or list(answer["modelUsage"]) != [MODEL]:  # a fallback model may have answered
        raise RuntimeError(f"claude -p: {answer}")
    usage = answer["usage"]
    return {"choices": [{"message": {"content": answer["result"]}, "finish_reason": CLI_FINISH[answer["stop_reason"]]}],
            "usage": {"completion_tokens": usage["output_tokens"],
                      "completion_tokens_details": {"reasoning_tokens": usage["output_tokens_details"]["thinking_tokens"]}}}


def ask_openrouter(prompt: str, temperature: float) -> dict:
    return client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=REPLY_TOKENS,
                                          temperature=temperature, extra_body=OPTIONS).model_dump()


def request(pair) -> dict:
    """One article for one database pair."""
    prompt = news_prompt(pair)
    reply = ask_claude(prompt) if BACKEND == "claude_cli" else ask_openrouter(prompt, pair.temperature)
    if not usable(reply):
        raise RuntimeError(f"unusable reply: {reply}")
    return row(pair, reply)


def generate_one_by_one(pairs: pd.DataFrame, n_done: int):
    """WORKERS requests at once, saved every SHARD_TEXTS finished texts. A failed pair is printed and skipped; Ctrl+C saves the finished texts."""
    pool = ThreadPoolExecutor(WORKERS)
    rows, saved, tokens = [], 0, 0
    try:
        futures = {pool.submit(request, pair): pair.prompt_id for pair in pairs.itertuples()}
        for future in as_completed(futures):
            try:
                finished = future.result()
            except Exception as error:
                print(f"pair {futures[future]} failed: {error!r}", flush=True)
                continue
            rows.append(finished)
            tokens += finished["completion_tokens"]
            if len(rows) == SHARD_TEXTS:
                save(rows)
                saved, rows = saved + len(rows), []
                print(f"{n_done + saved}/{n_done + len(pairs)} saved, mean {tokens / saved:.0f} tokens per text", flush=True)
    finally:
        stop.set()  # workers that are waiting quit
        pool.shutdown(wait=False, cancel_futures=True)
        if rows:
            save(rows)
    print(f"{saved + len(rows)} texts saved in this run", flush=True)


# ---- MT-Bench (DATASET = "mt_bench") ----

def ask_mt_question(model: str, options: dict, name: str, question: dict) -> list[dict]:
    """Both turns of one question as one conversation -> one row per answer."""
    messages, rows = [], []
    for turn, prompt in enumerate(question["turns"]):
        messages.append({"role": "user", "content": prompt})
        reply = client.chat.completions.create(model=model, messages=messages, max_tokens=MT_REPLY_TOKENS,
                                               temperature=MT_TEMPERATURE, extra_body=options).model_dump()
        if not usable(reply):
            raise RuntimeError(f"unusable reply: {reply}")
        messages.append({"role": "assistant", "content": content(reply)})
        prompt_id = question["question_id"] * 10 + turn
        rows.append({"text_id": f"{name}_mt_bench_{prompt_id}", "prompt_id": prompt_id, "url": f"mt_bench/{question['question_id']}",
                     "category": question["category"], "model": model, "text": content(reply),
                     "finish_reason": reply["choices"][0]["finish_reason"]})
    return rows


def generate_mt_bench():
    """MT-Bench answers of every MT_MODELS model -> data/openrouter/<name>_mt_bench; a failed question is printed and skipped."""
    questions = [json.loads(line) for line in MT_QUESTIONS.read_text().splitlines()]
    for name, (model, options) in MT_MODELS.items():
        out = DATA / "openrouter" / f"{name}_mt_bench"
        out.mkdir(parents=True, exist_ok=True)
        shards = sorted(out.glob("shard_*.parquet"))
        done = set(pd.read_parquet(shards, columns=["url"]).url) if shards else set()
        todo = [question for question in questions if f"mt_bench/{question['question_id']}" not in done]
        print(f"{name}: {len(done)} questions done, {len(todo)} to generate", flush=True)
        pool, rows = ThreadPoolExecutor(WORKERS), []
        try:
            futures = {pool.submit(ask_mt_question, model, options, name, question): question["question_id"] for question in todo}
            for future in as_completed(futures):
                try:
                    rows += future.result()
                except Exception as error:
                    print(f"question {futures[future]} failed: {error!r}", flush=True)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            if rows:
                save_shard(rows, out, len(shards))
            print(f"{name}: {len(rows)} answers saved", flush=True)


# ---- mix database (DATASET = "mix") ----

def ask_mix(model: str, options: dict, name: str, prompt_row) -> dict:
    """One text written from the summary of one mix database text (same url, so it lands in the same val/test part)."""
    prompt = MIX_INSTRUCTIONS[prompt_row.kind].format(words=prompt_row.words, summary=prompt_row.summary)
    reply = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=MT_REPLY_TOKENS,
                                           temperature=MT_TEMPERATURE, extra_body=options).model_dump()
    if not usable(reply):
        raise RuntimeError(f"unusable reply: {reply}")
    return {"text_id": f"{name}_mix_{prompt_row.id}", "id": prompt_row.id, "url": prompt_row.url, "kind": prompt_row.kind,
            "source": prompt_row.source, "model": model, "prompt": prompt, "text": content(reply),
            "finish_reason": reply["choices"][0]["finish_reason"], "completion_tokens": reply["usage"]["completion_tokens"]}


def generate_mix():
    """A text per MIX_PROMPTS row from every MT_MODELS model -> data/openrouter/<name>_mix, saved every SHARD_TEXTS texts;
    a failed prompt is printed and skipped (rerun to retry)."""
    prompts = pd.read_parquet(MIX_PROMPTS)
    for name, (model, options) in MT_MODELS.items():
        out = DATA / "openrouter" / f"{name}_mix"
        out.mkdir(parents=True, exist_ok=True)
        shards = sorted(out.glob("shard_*.parquet"))
        done = set(pd.read_parquet(shards, columns=["id"]).id) if shards else set()
        todo = prompts[~prompts.id.isin(done)]
        print(f"{name}: {len(done)} texts done, {len(todo)} to generate", flush=True)
        pool, rows, n_shards = ThreadPoolExecutor(WORKERS), [], len(shards)
        try:
            futures = {pool.submit(ask_mix, model, options, name, prompt_row): prompt_row.id for prompt_row in todo.itertuples()}
            for future in as_completed(futures):
                try:
                    rows.append(future.result())
                except Exception as error:
                    print(f"{name} {futures[future]} failed: {error!r}", flush=True)
                    continue
                if len(rows) == SHARD_TEXTS:
                    save_shard(rows, out, n_shards)
                    n_shards, rows = n_shards + 1, []
                    print(f"{name}: shard {n_shards} saved", flush=True)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            if rows:
                save_shard(rows, out, n_shards)
            print(f"{name}: run finished", flush=True)


# ---- batch API (BACKEND = "batch") ----

def api(method: str, path: str, **kwargs) -> dict:
    response = requests.request(method, f"https://openrouter.ai/api/v1/{path}", headers={"Authorization": f"Bearer {key}"}, timeout=120, **kwargs)
    if not response.ok:
        raise RuntimeError(f"{method} {path}: {response.status_code} {response.text}")
    return response.json()


def submit(pairs: list) -> str:
    """Returns the batch id."""
    batch_requests = [{"custom_id": str(pair.prompt_id),
                       "body": {"model": MODEL, "messages": [{"role": "user", "content": news_prompt(pair)}], "max_tokens": REPLY_TOKENS,
                                "temperature": pair.temperature, **OPTIONS}}
                      for pair in pairs]
    # endpoint and model must come before requests: OpenRouter streams the body
    return api("POST", "batches", json={"endpoint": "/v1/chat/completions", "model": MODEL, "requests": batch_requests})["id"]


def collect(batch_id: str) -> dict[int, dict]:
    """Waits until the batch ends. Returns prompt_id -> chat completion of every request that came back with text."""
    status = ""
    while status not in ("completed", "failed", "cancelled", "expired"):
        pause(POLL_SECONDS)  # before the first look too: a new batch is not visible for a few seconds
        batch = api("GET", f"batches/{batch_id}")
        status, counts = batch["status"], batch["request_counts"]
        print(f"batch {batch_id}: {status}, {counts['completed']} done, {counts['failed']} failed of {counts['total']}", flush=True)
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


def generate_in_batches(pairs: pd.DataFrame, n_done: int):
    """One batch of BATCH_TEXTS news prompts at a time -> one shard. Failed pairs are printed;
    an API error or Ctrl+C ends the run; submitted batches stay in PENDING and the next run collects them."""
    pending = json.loads(PENDING.read_text()) if PENDING.exists() else []
    waiting = {prompt_id for entry in pending for prompt_id in entry["prompt_ids"]}
    by_id = {pair.prompt_id: pair for pair in pairs.itertuples()}
    todo = [prompt_id for prompt_id in by_id if prompt_id not in waiting]
    saved = 0
    while pending or todo:
        if not pending:
            chunk, todo = todo[:BATCH_TEXTS], todo[BATCH_TEXTS:]
            batch_id = submit([by_id[prompt_id] for prompt_id in chunk])
            pending.append({"batch_id": batch_id, "prompt_ids": chunk})
            write_pending(pending)
        replies = collect(pending[0]["batch_id"])
        rows = [row(by_id[prompt_id], reply) for prompt_id, reply in replies.items()]
        if rows:
            save(rows)
        entry = pending.pop(0)
        write_pending(pending)
        saved += len(rows)
        print(f"{n_done + saved}/{n_done + len(pairs)} saved", flush=True)
        failed = set(entry["prompt_ids"]) - {finished["prompt_id"] for finished in rows}
        if failed:
            print(f"failed pairs (the next run makes them again): {sorted(failed)}", flush=True)


def main():
    """Generate the texts of every MT-Bench question, mix prompt or news pair not yet saved."""
    if DATASET == "mt_bench":
        generate_mt_bench()
        return
    if DATASET == "mix":
        generate_mix()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    CLI_FOLDER.mkdir(exist_ok=True)
    shards = sorted(OUT.glob("shard_*.parquet"))
    done = set(pd.read_parquet(shards, columns=["prompt_id"]).prompt_id) if shards else set()
    pairs = read_watermarked(["prompt_id", "source", "url", "split", "title", "category", "date", "temperature"])
    pairs = pairs[(pairs.source == "watermarked") & (pairs.prompt_id < N_TEXTS) & ~pairs.prompt_id.isin(done)].sort_values("prompt_id")
    print(f"{len(done)} texts done, {len(pairs)} to generate", flush=True)
    if BACKEND == "batch":
        generate_in_batches(pairs, len(done))
    else:
        generate_one_by_one(pairs, len(done))


if __name__ == "__main__":
    main()
