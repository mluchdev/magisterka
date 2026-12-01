import csv
import importlib.util
import json
import os
import random
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

VLLM_PYTHON = Path(__file__).resolve().parents[2] / ".venv-vllm" / "bin" / "python"
if importlib.util.find_spec("vllm") is None:  # vLLM pins its own torch build, so it lives in .venv-vllm: rerun this script there
    os.execv(VLLM_PYTHON, [str(VLLM_PYTHON), *sys.argv])
os.environ.setdefault("CUDA_HOME", "/opt/cuda")  # vLLM/FlashInfer compile kernels with nvcc
os.environ["PATH"] = f"{Path(sys.executable).parent}:/opt/cuda/bin:{os.environ['PATH']}"
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

import numpy as np
import torch
from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import DATA, OBSERVER_MODEL, WRAP
from data.observer_data import OPENROUTER_OBSERVED
from data_generation.openturingbench import load_openrouter, load_otb

csv.field_size_limit(sys.maxsize)
OUT = DATA / "observer"
SPLITS_TO_OBSERVE = []  # OTB splits ("test" stopped 2026-11-30 at 1253+ texts); the whole train split would take days
OPENROUTER_INTO = "test"  # every text of OPENROUTER_OBSERVED (all OTB splits mixed) -> data/observer/test_<name>.*
TOP_K, MAX_TEXT_TOKENS, MAX_SUMMARY_TOKENS, SAVE_EVERY_S, PRINT_EVERY, SEED = 20, 5000, 400, 300, 64, 0
API_URL, API_MODEL = "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3-ultra-550b-a55b"
API_WORKERS, REQUESTS_PER_MINUTE = 16, 60  # the fastest pace; measured: 60/min gave no 429 on a quiet day
BUSY_PAUSE_S, SLOW_DOWN, SPEED_UP = 30, 1.5, 0.98  # after a 429: pause, request gap x 1.5; after a success: gap x 0.98
MAX_AHEAD = 256  # summarised texts waiting for the API at most (bounds the work lost on Ctrl+C)
# local GPU (8 GB): 0.74 is a floor for the KV cache of a 6144-token sequence, 0.80+ runs out of memory for the logits
GPU_UTIL, BATCHED_TOKENS, MAX_SEQS, CHUNK_TEXTS = 0.74, 256, 4, 8
NO_THINK = {"enable_thinking": False}
SUMMARIZE = ("Write a detailed summary (120-180 words) of the following article. Include the key facts: who, what, where, when, "
             "names, organizations, places, numbers and dates. Do not copy sentences. Do not add any names, numbers, dates or "
             "facts that are not in the article. Reply with the summary only.\n\nArticle:\n{}")
HEADER = ["text_id", "url", "model", "label", "row_start", "row_end", "truncated", "prompt", "text"]


def token_rows(positions, token_ids):
    """(n_tokens, 21) float32: per token the top-20 next-token p (slot = rank - 1) + p(actual token).
    positions[k] = {token_id: (logprob, rank)} predicting token_ids[k]: the top 20 + the actual token (its rank can be > 20)."""
    logprobs = np.full((len(token_ids), TOP_K + 1), -np.inf)  # exp(-inf) = 0 for slots the server left empty
    for k, (candidates, token_id) in enumerate(zip(positions, token_ids)):
        for logprob, rank in candidates.values():
            if rank <= TOP_K:
                logprobs[k, rank - 1] = logprob
        logprobs[k, TOP_K] = candidates[token_id][0]
    return np.exp(logprobs).astype(np.float32)


class Observer:
    """Summaries by Nemotron 3 Nano 4B on the local GPU (vLLM, CHUNK_TEXTS at a time), scoring by Nemotron 3 Ultra through
    the NVIDIA API (key in $NVIDIA_API_KEY) in API_WORKERS threads at the same time: 1 request per text, paced to
    REQUESTS_PER_MINUTE (above ~60-70/min the API answers 429). Per article the summary (SUMMARIZE, greedy), then the
    article teacher-forced after a fresh context holding only that summary (WRAP); per token 21 floats (token_rows)."""

    model = f"{API_MODEL} (summaries: {OBSERVER_MODEL})"

    def __init__(self):
        self.load_local_model()
        api_key = re.search(r'NVIDIA_API_KEY="?([^"\s]+)', (Path.home() / ".zshrc").read_text())[1]
        self.client = OpenAI(base_url=API_URL, api_key=api_key, timeout=600, max_retries=0)  # request() retries itself
        self.pool = ThreadPoolExecutor(API_WORKERS)
        self.pace_lock, self.next_request_time, self.paused_until = threading.Lock(), 0.0, 0.0
        self.gap_s = 60 / REQUESTS_PER_MINUTE  # seconds between requests, adapted by request()
        self.stopped = threading.Event()  # set when the run ends: waiting threads give up instead of retrying forever

    def load_local_model(self):
        assert torch.cuda.is_available(), "no NVIDIA GPU: the local Nano 4B needs the PC (the laptop has none)"
        # max_num_batched_tokens: the logits of a chunk (x 131k vocab x 4 B) must fit next to the weights on the 8 GB GPU
        self.llm = LLM(OBSERVER_MODEL, max_model_len=6144, gpu_memory_utilization=GPU_UTIL, max_num_seqs=MAX_SEQS,
                       max_num_batched_tokens=BATCHED_TOKENS, trust_remote_code=True, mamba_ssm_cache_dtype="float32",
                       kv_cache_dtype="fp8", enforce_eager=True, logprobs_mode="raw_logprobs")
        self.tok = self.llm.get_tokenizer()  # Ultra has the same vocabulary and chat template (checked)

    def cut(self, text):
        """(text cut to MAX_TEXT_TOKENS tokens, its token ids, whether it was cut)."""
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= MAX_TEXT_TOKENS:
            return text, ids, False
        return self.tok.decode(ids[:MAX_TEXT_TOKENS]), ids[:MAX_TEXT_TOKENS], True

    def summarize(self, texts):
        """Greedy Nano 4B summaries of a batch of texts, thinking off."""
        chats = [[{"role": "user", "content": SUMMARIZE.format(t)}] for t in texts]
        outs = self.llm.chat(chats, SamplingParams(temperature=0, max_tokens=MAX_SUMMARY_TOKENS), chat_template_kwargs=NO_THINK,
                             use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outs]

    def scoring_prefix(self, summary):
        """Token ids of the chat turn holding the summary, after which the article is teacher-forced."""
        chat = self.tok.apply_chat_template([{"role": "user", "content": WRAP.format(summary)}], tokenize=False,
                                            add_generation_prompt=True, **NO_THINK)
        return self.tok(chat, add_special_tokens=False)["input_ids"]

    def request(self, **kwargs):
        """One chat completion. All threads together keep a gap of gap_s between requests; when the API is busy (429,
        5xx, connection error) every thread pauses BUSY_PAUSE_S and the gap grows, each success shrinks it again
        (never below 60 / REQUESTS_PER_MINUTE). Retries forever on those errors; any other error is raised."""
        while True:
            with self.pace_lock:
                start = max(time.monotonic(), self.next_request_time, self.paused_until)
                self.next_request_time = start + self.gap_s
            if self.stopped.wait(max(0.0, start - time.monotonic())):
                raise RuntimeError("observer stopped")
            if time.monotonic() < self.paused_until:  # a pause began while this thread waited for its turn
                continue
            try:
                reply = self.client.chat.completions.create(model=API_MODEL, **kwargs)
            except (RateLimitError, InternalServerError, APIConnectionError) as error:
                with self.pace_lock:
                    if time.monotonic() >= self.paused_until:  # not paused yet: only the first thread slows down
                        self.gap_s = min(self.gap_s * SLOW_DOWN, 60.0)
                        self.paused_until = time.monotonic() + BUSY_PAUSE_S
                        print(f"API busy ({type(error).__name__}), pausing {BUSY_PAUSE_S} s, then {60 / self.gap_s:.1f} requests/min", flush=True)
                continue
            with self.pace_lock:
                self.gap_s = max(self.gap_s * SPEED_UP, 60 / REQUESTS_PER_MINUTE)
            return reply

    def prompt_logprobs(self, ids):
        """Per position of ids {token_id: (logprob, rank)} of the top 20 + the actual token (position 0 has none).
        One request for the whole sequence: nvext.token_data sends raw token ids (the messages are then ignored), the server
        reads them in one pass (nothing is generated except 1 discarded token) and returns unscaled log-probs (temperature
        does not change them, checked)."""
        reply = self.request(messages=[{"role": "user", "content": "-"}], max_tokens=1, temperature=0,
                             extra_body={"prompt_logprobs": TOP_K, "nvext": {"token_data": ids, "extra_fields": ["prompt_logprobs"]}})
        positions = reply.model_extra["nvext"]["prompt_logprobs"]
        assert reply.usage.prompt_tokens == len(positions) == len(ids), "the API did not score exactly the sent tokens"
        return [{int(t): (v["logprob"], v["rank"]) for t, v in p.items()} if p else None for p in positions]

    def score(self, summary, ids, truncated):
        """(summary, array (n_tokens, 21), truncated) of one text: Ultra on the summary turn + the article."""
        prefix = self.scoring_prefix(summary)
        return summary, token_rows(self.prompt_logprobs(prefix + ids)[len(prefix):], ids), truncated

    def stream(self, texts):
        """(summary, array, truncated) per text, yielded in input order. The GPU summarises the next chunk while the API
        threads score the earlier ones; closing the generator cancels the scoring not started yet."""
        futures = []
        self.stopped.clear()  # main() reuses the observer for the next split
        try:
            for c in range(0, len(texts), CHUNK_TEXTS):
                cuts = [self.cut(t) for t in texts[c:c + CHUNK_TEXTS]]
                summaries = self.summarize([text for text, _, _ in cuts])
                futures += [self.pool.submit(self.score, s, ids, truncated) for s, (_, ids, truncated) in zip(summaries, cuts)]
                while futures and (futures[0].done() or len(futures) > MAX_AHEAD):
                    yield futures.pop(0).result()
            while futures:
                yield futures.pop(0).result()
        finally:
            self.stopped.set()
            for future in futures:
                future.cancel()


@dataclass
class ObserverStore:
    """data/observer/<split>.npy (float32 (n_tokens, 21)) + <split>_index.csv (HEADER; rows [row_start, row_end) of the
    .npy) + <split>_meta.json (settings; a resume must match them). Resumes from existing files; saves atomically."""

    split: str
    model: str

    def __post_init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.meta_settings = {"model": self.model, "variant": "summary", "seed": SEED, "top_k": TOP_K,
                              "max_text_tokens": MAX_TEXT_TOKENS, "labels_cut": True}
        self.npy, self.csv, self.meta = (OUT / f"{self.split}{x}" for x in (".npy", "_index.csv", "_meta.json"))
        self.rows, self.index = [], []
        if self.meta.exists():
            assert json.loads(self.meta.read_text()) == self.meta_settings, f"{self.meta} was made with other settings, delete it or fix them"
            self.index = list(csv.reader(open(self.csv)))[1:]
            self.rows = [np.load(self.npy)[: self.n_rows]] if self.index else []  # drop rows of a save interrupted between the files
            print(f"resuming: {len(self.index)} texts done", flush=True)

    @property
    def n_rows(self):
        return int(self.index[-1][HEADER.index("row_end")]) if self.index else 0

    def add(self, arr, **fields):
        """fields: every HEADER column except row_start/row_end."""
        fields |= {"row_start": self.n_rows, "row_end": self.n_rows + len(arr)}
        self.index.append([fields[h] for h in HEADER])
        self.rows.append(arr)

    def save(self):  # atomic: a Ctrl+C during saving cannot corrupt the files
        for path, mode, write in ((self.npy, "wb", lambda f: np.save(f, np.concatenate(self.rows))),
                                  (self.csv, "w", lambda f: csv.writer(f).writerows([HEADER, *self.index]))):
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, mode, newline=None if mode == "wb" else "") as f:
                write(f)
            os.replace(tmp, path)
        self.meta.write_text(json.dumps(self.meta_settings))


def run(name, rows, observer):
    """Score rows = [(text_id, url, text, label, model)] into data/observer/<name>.* (resumes after the saved texts)."""
    store, last_save, started, interrupted = ObserverStore(name, observer.model), time.time(), time.time(), []
    done = [r[HEADER.index("text")] for r in store.index]
    assert done == [r[2] for r in rows[:len(done)]], f"{store.csv} holds other texts than the input: delete data/observer/{name}.npy, _index.csv, _meta.json"
    todo = rows[len(done):]
    results = observer.stream([r[2] for r in todo])

    def on_sigint(*_):  # vLLM aborts the running requests on Ctrl+C and may return broken outputs instead of raising
        interrupted.append(1)
        if len(interrupted) == 1:  # a second Ctrl+C (e.g. forwarded by uv) must not cut the save short
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_sigint)
    try:
        for n, ((text_id, url, text, label, model), (summary, arr, trunc)) in enumerate(zip(todo, results), 1):
            store.add(arr, text_id=text_id, url=url, model=model, label=label, truncated=trunc, prompt=summary, text=text)
            if n % PRINT_EVERY == 0 or n == len(todo):
                print(f"{name}: {len(store.index)}/{len(rows)} texts, {store.n_rows} tokens, "
                      f"{n / (time.time() - started) * 60:.1f} texts/min", flush=True)
            if time.time() - last_save > SAVE_EVERY_S:
                store.save()
                last_save = time.time()
    except BaseException:
        if not interrupted:  # a real error: the finally below still saves, then it is raised
            raise
        print("interrupted, saving (texts still in flight are dropped)", flush=True)
    finally:
        results.close()
        if store.rows:
            store.save()
            print("saved", store.npy, flush=True)
    if interrupted:  # Ctrl+C stops the whole script, not only this file
        sys.exit(130)


def main():
    """Every OpenRouter text (OPENROUTER_OBSERVED) -> data/observer/<OPENROUTER_INTO>_<name>.*, then every text of each split
    in SPLITS_TO_OBSERVE -> data/observer/<split>.* (resumes where the saved files end)."""
    observer = Observer()
    for name in OPENROUTER_OBSERVED:
        items = load_openrouter(name)
        order = random.Random(SEED).sample(range(len(items)), len(items))  # fixed order: any prefix is a random sample
        run(f"{OPENROUTER_INTO}_{name}", [(f"{name}_{n}", *items[o]) for n, o in enumerate(order)], observer)
    for split in SPLITS_TO_OBSERVE:
        items = load_otb(split)
        order = random.Random(SEED).sample(range(len(items)), len(items))  # fixed order: any prefix is a random sample
        run(split, [(f"{split}_{n}", *items[o]) for n, o in enumerate(order)], observer)


if __name__ == "__main__":
    main()
