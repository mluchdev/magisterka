import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pandas as pd
import requests
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from data.watermark_data import read_watermarked
from data_generation.watermarked_texts import MAX_TOKENS, USER, save_shard

DATASET = "news"  # "mt_bench" (MT_BENCH_MODELS), "mix" (MT_MODELS, plain OpenRouter) or "news" (RUN)
CLAUDE = "claude-opus-5-5"
# folder -> (model, options)
MT_MODELS = {"deepseek-v4.1-flash": ("deepseek/deepseek-v4.1-flash-1017",
                                     {"provider": {"only": ["sail-research/fp4/us"], "allow_fallbacks": False}, "reasoning": {"enabled": False}}),
             "gpt-6.2-sol": ("openai/gpt-6.2-sol", {"reasoning": {"effort": "low"}})}
MT_BENCH_MODELS = ["deepseek-v4.1-flash", "gpt-6.2-sol", CLAUDE]  # MT_MODELS folders, or CLAUDE via `claude -p`
MT_QUESTIONS = DATA / "mt_bench" / "question.jsonl"
MT_TEMPERATURE = 0.7  # Sol ignores it
MT_REPLY_TOKENS = 4096
MIX_PROMPTS = DATA / "openrouter" / "mix_prompts.parquet"  # observer.py, TASK = "mix_prompts"
# mix_prompts kind -> instruction; words = the summarised text's word count
MIX_INSTRUCTIONS = {"opus": "Write a section of a machine learning research paper based on this summary. About {words} words. Reply with the text only, without a title.\n\nSummary: {summary}",
                    "human_topic": "Write a text based on this summary. About {words} words. Reply with the text only, without a title.\n\nSummary: {summary}"}


@dataclass
class NewsRun:
    backend: str  # "codex_cli" (ChatGPT subscription), "claude_cli" (Claude subscription), "batch" (OpenRouter, half price), "requests" (OpenRouter)
    model: str
    folder: str  # data/openrouter/<folder>
    n_texts: int = 2377  # the pairs 0 .. n_texts-1 of data/watermarked_news: same urls, prompts and temperatures as Nemotron's texts
    length_request: str = ""  # appended to the news prompt; words = word count of the LENGTHS_FROM text of the same pair
    options: dict = field(default_factory=dict)  # OpenRouter only, as reply_tokens
    reply_tokens: int = MAX_TOKENS  # includes thinking


# the `temperature` column is not what was used for Opus, Sol by Codex (no such setting) and Sol by OpenRouter (ignores it)
NEWS_RUNS = {"sol_codex": NewsRun("codex_cli", "gpt-6.2-sol", "gpt-6.2-sol", length_request=" About {words} words."),
             "sol_batch": NewsRun("batch", MT_MODELS["gpt-6.2-sol"][0], "gpt-6.2-sol_batch", options=MT_MODELS["gpt-6.2-sol"][1], reply_tokens=MAX_TOKENS + 400),
             "opus": NewsRun("claude_cli", CLAUDE, CLAUDE),
             "deepseek": NewsRun("requests", MT_MODELS["deepseek-v4.1-flash"][0], "deepseek-v4.1-flash", 10_000, options=MT_MODELS["deepseek-v4.1-flash"][1])}
RUN = NEWS_RUNS["sol_codex"]
OUT = DATA / "openrouter" / RUN.folder
LENGTHS_FROM = DATA / "openrouter" / CLAUDE
CLAUDE_OPTIONS = ["--model", CLAUDE, "--effort", "medium", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                  "--output-format", "stream-json", "--verbose"]
CLI_FOLDER = Path("/tmp/workspace")  # empty working directory (Claude Code tells the model its path)
CLI_FINISH = {"end_turn": "stop", "max_tokens": "length"}  # CLI stop_reason -> OpenRouter finish_reason
CODEX_CATALOG = Path("/tmp/codex_catalog.json")  # the model's entry of Codex's model list without its tools (write_codex_catalog)
CODEX_MODELS = Path.home() / ".codex" / "models_cache.json"
# no system prompt, tools, web, skills or environment text; medium effort = Opus' setting, medium verbosity = the API's default
CODEX_SETTINGS = ['model_reasoning_effort="medium"', 'model_verbosity="medium"', 'instructions=""', 'web_search="disabled"',
                  'approval_policy="never"', "include_permissions_instructions=false", "include_environment_context=false",
                  "skills.include_instructions=false", "features.apps=false", "features.plugins=false", "features.multi_agent=false",
                  "features.goals=false", "features.image_generation=false", "features.view_image=false",
                  f'model_catalog_json="{CODEX_CATALOG}"']
CODEX_OPTIONS = ["--model", RUN.model, "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
                 "--sandbox", "read-only", "--json"]
for setting in CODEX_SETTINGS:
    CODEX_OPTIONS += ["-c", setting]
LIMIT_CHECK_SECONDS = 120  # Codex usage limits are read at most this often
SESSION_SHARE = 0.95  # pause at this share of the account's usage limit (5 hours; Codex: also the week) until it resets
WORKERS = 4
SHARD_TEXTS = 64  # without backend "batch"
BATCH_TEXTS = 512  # with backend "batch": one batch = one shard
POLL_SECONDS = 30
PENDING = OUT / "pending_batches.json"  # submitted batches not yet saved: a new run collects them instead of paying again

stop = threading.Event()
resume_at = 0.0  # epoch seconds: no new CLI call before this
limits_read_at = 0.0
limits_lock = threading.Lock()
key = re.search(r'OPENROUTER_API_KEY="?([^"\s]+)', (Path.home() / ".zshrc").read_text())[1]
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=600, max_retries=0)


def pause(seconds: float):
    """Waits; Ctrl+C (sets `stop`) ends the wait at once and raises KeyboardInterrupt."""
    if stop.wait(seconds):
        raise KeyboardInterrupt


def news_prompt(pair) -> str:
    """OTB's news prompt + RUN.length_request."""
    return USER.format(title=pair.title, category=pair.category, date=pair.date) + RUN.length_request.format(words=pair.words)


def add_prompts(pairs: pd.DataFrame) -> pd.DataFrame:
    """+ `words` (word count of the pair's LENGTHS_FROM text) and `prompt`; with a length_request, pairs without such a text are dropped."""
    texts = pd.read_parquet(sorted(LENGTHS_FROM.glob("shard_*.parquet")), columns=["prompt_id", "text"]).set_index("prompt_id")
    words = texts.text.str.split().str.len().rename("words")
    pairs = pairs.join(words, on="prompt_id", how="inner" if RUN.length_request else "left")
    return pairs.assign(prompt=[news_prompt(pair) for pair in pairs.itertuples()])


def content(reply: dict) -> str:
    return reply["choices"][0]["message"]["content"]


def usable(reply: dict) -> bool:
    return reply["choices"][0]["finish_reason"] in ("stop", "length") and bool(content(reply))


def checked(reply: dict) -> dict:
    if not usable(reply):
        raise RuntimeError(f"unusable reply: {reply}")
    return reply


def as_completion(text: str, finish_reason: str, output_tokens: int, reasoning_tokens: int) -> dict:
    """A CLI answer in the form of an OpenRouter chat completion."""
    return {"choices": [{"message": {"content": text}, "finish_reason": finish_reason}],
            "usage": {"completion_tokens": output_tokens, "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}}


def row(pair, reply: dict) -> dict:
    return {"text_id": f"{OUT.name}_{pair.prompt_id}", "prompt_id": pair.prompt_id, "url": pair.url, "split": pair.split, "title": pair.title,
            "category": pair.category, "date": pair.date, "temperature": pair.temperature, "model": RUN.model, "prompt": pair.prompt,
            "text": content(reply), "finish_reason": reply["choices"][0]["finish_reason"],
            "completion_tokens": reply["usage"]["completion_tokens"],
            "reasoning_tokens": reply["usage"]["completion_tokens_details"]["reasoning_tokens"]}


def save(rows: list[dict], out: Path):
    save_shard(rows, out, len(list(out.glob("shard_*.parquet"))))


def saved_ids(out: Path, column: str) -> set:
    shards = sorted(out.glob("shard_*.parquet"))
    return set(pd.read_parquet(shards, columns=[column])[column]) if shards else set()


def generate(ask, jobs: dict, out: Path):
    """jobs: id -> argument of `ask`, which returns rows. WORKERS calls at once, saved every SHARD_TEXTS rows.
    A failed job is printed and skipped (rerun to retry); Ctrl+C saves the finished rows."""
    pool, rows, n_saved = ThreadPoolExecutor(WORKERS), [], 0
    try:
        futures = {pool.submit(ask, job): job_id for job_id, job in jobs.items()}
        for future in as_completed(futures):
            try:
                rows += future.result()
            except Exception as error:
                print(f"{out.name} {futures[future]} failed: {error!r}", flush=True)
                continue
            if len(rows) >= SHARD_TEXTS:
                save(rows, out)
                n_saved, rows = n_saved + len(rows), []
                print(f"{out.name}: {n_saved} texts saved, {len(jobs)} jobs in this run", flush=True)
    except KeyboardInterrupt:
        stop.set()  # workers that are waiting quit
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        if rows:
            save(rows, out)
        print(f"{out.name}: run finished, {n_saved + len(rows)} texts saved", flush=True)


# ---- backends ----

def wait_for_session():
    while time.time() < resume_at:  # wall clock in short steps: also right after the computer was suspended
        pause(30)


def watch_session(used_share: float, resets_at: float):
    """Sets resume_at when SESSION_SHARE of a usage limit is used."""
    global resume_at
    if used_share >= SESSION_SHARE and resets_at > resume_at:
        resume_at = resets_at
        print(f"{used_share:.0%} of a usage limit used, pausing until {time.strftime('%d.%m %H:%M', time.localtime(resume_at))}", flush=True)


def run_cli(command: list[str], prompt: str) -> list[dict]:
    """The JSON events a CLI prints."""
    process = subprocess.run(command, input=prompt, cwd=CLI_FOLDER, capture_output=True, text=True, timeout=600)
    if process.returncode != 0:
        raise RuntimeError(f"{command[0]} failed: {process.stdout[-1000:]} {process.stderr[-1000:]}")
    return [json.loads(line) for line in process.stdout.splitlines() if line.startswith("{")]


def ask_claude(prompt: str, session: list[str] = ["--no-session-persistence"]) -> dict:
    """One `claude -p` call (session: CLI options, e.g. ["--resume", id]). Returns its answer as an OpenRouter chat completion,
    plus its session_id."""
    wait_for_session()
    events = run_cli(["claude", "-p", *CLAUDE_OPTIONS, *session, "--system-prompt", ""], prompt)
    limits = [event["rate_limit_info"] for event in events if event["type"] == "rate_limit_event"]
    window = limits[-1]["unifiedWindows"]["five_hour"]
    watch_session(window["utilization"], window["resetsAt"])
    answer = events[-1]
    if answer["is_error"] or list(answer["modelUsage"]) != [CLAUDE]:  # a fallback model may have answered
        raise RuntimeError(f"claude -p: {answer}")
    usage = answer["usage"]
    completion = as_completion(answer["result"], CLI_FINISH[answer["stop_reason"]], usage["output_tokens"],
                               usage["output_tokens_details"]["thinking_tokens"])
    return completion | {"session_id": answer["session_id"]}


def write_codex_catalog():
    models = json.loads(CODEX_MODELS.read_text())["models"]
    model = next(model for model in models if model["slug"] == RUN.model)
    model |= {"tool_mode": "direct", "shell_type": "disabled", "apply_patch_tool_type": None, "experimental_supported_tools": [],
              "supports_search_tool": False, "multi_agent_version": None}
    CODEX_CATALOG.write_text(json.dumps({"models": [model]}))


def read_codex_limits() -> list[dict]:
    """The account's usage windows (5 hours, week): usedPercent, resetsAt."""
    requests_in = [{"id": 0, "method": "initialize", "params": {"clientInfo": {"name": "limits", "version": "0"}}},
                   {"id": 1, "method": "account/rateLimits/read", "params": None}]
    with subprocess.Popen(["codex", "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as server:
        for message in requests_in:
            server.stdin.write(json.dumps(message) + "\n")
            server.stdin.flush()
            reply = next(reply for reply in map(json.loads, server.stdout) if reply.get("id") == message["id"])
        server.terminate()
    limits = reply["result"]["rateLimits"]
    return [limits[name] for name in ("primary", "secondary") if limits[name]]


def watch_codex_limits():
    global limits_read_at
    with limits_lock:
        if time.time() - limits_read_at > LIMIT_CHECK_SECONDS:
            for window in read_codex_limits():
                watch_session(window["usedPercent"] / 100, window["resetsAt"])
            limits_read_at = time.time()


def ask_codex(prompt: str) -> dict:
    """One `codex exec` call."""
    watch_codex_limits()
    wait_for_session()
    events = run_cli(["codex", "exec", *CODEX_OPTIONS, "-"], prompt)
    items = [event["item"] for event in events if event["type"] == "item.completed"]
    if [item["type"] for item in items] != ["agent_message"]:  # an error, a tool call or several messages
        raise RuntimeError(f"codex exec: {events}")
    usage = events[-1]["usage"]
    return as_completion(items[0]["text"], "stop", usage["output_tokens"], usage["reasoning_output_tokens"])


def ask_openrouter(model: str, options: dict, messages: list[dict], temperature: float, max_tokens: int) -> dict:
    return client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens,
                                          temperature=temperature, extra_body=options).model_dump()


def ask_news(pair) -> list[dict]:
    """One article for one database pair."""
    if RUN.backend == "codex_cli":
        reply = ask_codex(pair.prompt)
    elif RUN.backend == "claude_cli":
        reply = ask_claude(pair.prompt)
    else:
        reply = ask_openrouter(RUN.model, RUN.options, [{"role": "user", "content": pair.prompt}], pair.temperature, RUN.reply_tokens)
    return [row(pair, checked(reply))]


# ---- MT-Bench (DATASET = "mt_bench") ----

@dataclass
class OpenRouterChat:
    model: str
    options: dict
    messages: list = field(default_factory=list)

    def ask(self, prompt: str) -> dict:
        self.messages.append({"role": "user", "content": prompt})
        reply = ask_openrouter(self.model, self.options, self.messages, MT_TEMPERATURE, MT_REPLY_TOKENS)
        self.messages.append({"role": "assistant", "content": content(reply)})
        return reply


@dataclass
class ClaudeChat:
    model: str = CLAUDE
    session: list = field(default_factory=list)  # first turn: a saved session, so the next turn can resume it

    def ask(self, prompt: str) -> dict:
        reply = ask_claude(prompt, self.session)
        self.session = ["--resume", reply["session_id"]]
        return reply


def new_chat(name: str):
    if name in MT_MODELS:
        return OpenRouterChat(*MT_MODELS[name])
    return ClaudeChat()


def ask_mt_question(name: str, question: dict) -> list[dict]:
    """Both turns of one question as one conversation -> one row per answer."""
    chat, rows = new_chat(name), []
    for turn, prompt in enumerate(question["turns"]):
        reply = checked(chat.ask(prompt))
        prompt_id = question["question_id"] * 10 + turn
        rows.append({"text_id": f"{name}_mt_bench_{prompt_id}", "prompt_id": prompt_id, "url": f"mt_bench/{question['question_id']}",
                     "category": question["category"], "model": chat.model, "text": content(reply),
                     "finish_reason": reply["choices"][0]["finish_reason"]})
    return rows


def generate_mt_bench():
    """MT-Bench answers of every MT_BENCH_MODELS model -> data/openrouter/<name>_mt_bench."""
    questions = [json.loads(line) for line in MT_QUESTIONS.read_text().splitlines()]
    for name in MT_BENCH_MODELS:
        out = DATA / "openrouter" / f"{name}_mt_bench"
        out.mkdir(parents=True, exist_ok=True)
        done = saved_ids(out, "url")
        todo = {question["question_id"]: question for question in questions if f"mt_bench/{question['question_id']}" not in done}
        print(f"{name}: {len(done)} questions done, {len(todo)} to generate", flush=True)
        generate(partial(ask_mt_question, name), todo, out)


# ---- mix database (DATASET = "mix") ----

def ask_mix(name: str, prompt_row) -> list[dict]:
    """One text written from the summary of one mix database text (same url, so it lands in the same val/test part)."""
    prompt = MIX_INSTRUCTIONS[prompt_row.kind].format(words=prompt_row.words, summary=prompt_row.summary)
    chat = OpenRouterChat(*MT_MODELS[name])
    reply = checked(chat.ask(prompt))
    return [{"text_id": f"{name}_mix_{prompt_row.id}", "id": prompt_row.id, "url": prompt_row.url, "kind": prompt_row.kind,
             "source": prompt_row.source, "model": chat.model, "prompt": prompt, "text": content(reply),
             "finish_reason": reply["choices"][0]["finish_reason"], "completion_tokens": reply["usage"]["completion_tokens"]}]


def generate_mix():
    """A text per MIX_PROMPTS row from every MT_MODELS model -> data/openrouter/<name>_mix."""
    prompts = pd.read_parquet(MIX_PROMPTS)
    for name in MT_MODELS:
        out = DATA / "openrouter" / f"{name}_mix"
        out.mkdir(parents=True, exist_ok=True)
        done = saved_ids(out, "id")
        todo = {prompt_row.id: prompt_row for prompt_row in prompts.itertuples() if prompt_row.id not in done}
        print(f"{name}: {len(done)} texts done, {len(todo)} to generate", flush=True)
        generate(partial(ask_mix, name), todo, out)


# ---- batch API (backend "batch") ----

def api(method: str, path: str, **kwargs) -> dict:
    response = requests.request(method, f"https://openrouter.ai/api/v1/{path}", headers={"Authorization": f"Bearer {key}"}, timeout=120, **kwargs)
    if not response.ok:
        raise RuntimeError(f"{method} {path}: {response.status_code} {response.text}")
    return response.json()


def submit(pairs: list) -> str:
    """Returns the batch id."""
    batch_requests = [{"custom_id": str(pair.prompt_id),
                       "body": {"model": RUN.model, "messages": [{"role": "user", "content": pair.prompt}], "max_tokens": RUN.reply_tokens,
                                "temperature": pair.temperature, **RUN.options}}
                      for pair in pairs]
    # endpoint and model must come before requests: OpenRouter streams the body
    return api("POST", "batches", json={"endpoint": "/v1/chat/completions", "model": RUN.model, "requests": batch_requests})["id"]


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
            save(rows, OUT)
        entry = pending.pop(0)
        write_pending(pending)
        saved += len(rows)
        print(f"{n_done + saved}/{n_done + len(pairs)} saved", flush=True)
        failed = set(entry["prompt_ids"]) - {finished["prompt_id"] for finished in rows}
        if failed:
            print(f"failed pairs (the next run makes them again): {sorted(failed)}", flush=True)


def main():
    """Generate the texts of every MT-Bench question, mix prompt or news pair not yet saved."""
    CLI_FOLDER.mkdir(exist_ok=True)
    if DATASET == "mt_bench":
        generate_mt_bench()
        return
    if DATASET == "mix":
        generate_mix()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    done = saved_ids(OUT, "prompt_id")
    pairs = read_watermarked(["prompt_id", "source", "url", "split", "title", "category", "date", "temperature"])
    pairs = pairs[(pairs.source == "watermarked") & (pairs.prompt_id < RUN.n_texts) & ~pairs.prompt_id.isin(done)].sort_values("prompt_id")
    pairs = add_prompts(pairs)
    print(f"{len(done)} texts done, {len(pairs)} to generate", flush=True)
    if RUN.backend == "batch":
        generate_in_batches(pairs, len(done))
        return
    if RUN.backend == "codex_cli":
        write_codex_catalog()
    generate(ask_news, {pair.prompt_id: pair for pair in pairs.itertuples()}, OUT)


if __name__ == "__main__":
    main()
