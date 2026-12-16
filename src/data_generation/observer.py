import csv
import importlib.util
import json
import os
import random
import signal
import sys
import time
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
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import DATA, OBSERVER_MODEL, WRAP
from data_generation.openturingbench import load_mix, load_mix_generated, load_mt_bench, load_openrouter, load_otb

csv.field_size_limit(sys.maxsize)
TASK = "observe"  # "observe" (MODELS_TO_OBSERVE) or "mix_prompts" (summaries of the mix texts -> MIX_PROMPTS, for openrouter_texts.py)
MIX_PROMPTS = DATA / "openrouter" / "mix_prompts.parquet"
OUT = DATA / "model_classification"  # one file set per class: <class>.npy, <class>_index.csv, <class>_meta.json
# options: "human" (OTB's scraped HuffPost texts), "OTB_models" (OTB's 7 open generators mixed), "DeepSeek", "Sol", "Opus" (OPENROUTER)
# "<class>_mt_bench" = the MT-Bench answers of an OPENROUTER class (all of them, PER_CLASS does not apply)
# "<class>_mix" = the mix database texts (load_mix) of human / Opus, or DeepSeek / Sol texts written from their summaries (all)
MODELS_TO_OBSERVE = ["human", "DeepSeek", "Sol", "DeepSeek_mt_bench", "Sol_mt_bench", "Opus_mt_bench", "Opus",
                     "human_mix", "Opus_mix", "DeepSeek_mix", "Sol_mix"]
OPENROUTER = {"DeepSeek": "deepseek-v4.1-flash", "Sol": "gpt-6.2-sol", "Opus": "claude-opus-5-5"}  # class -> data/openrouter/<name>
OTB_SPLIT = "test"
PER_CLASS = 2400  # texts per class to observe
TOP_K, MAX_TEXT_TOKENS, MAX_SUMMARY_TOKENS, SAVE_EVERY_S, PRINT_EVERY, SEED = 20, 5000, 400, 300, 64, 0
# local GPU (8 GB; desktop + Firefox take ~0.8 GiB): 0.74 is a floor for the KV cache of a 6144-token sequence; 0.83+ runs out of memory
GPU_UTIL, BATCHED_TOKENS, MAX_SEQS, CHUNK_TEXTS = 0.78, 256, 4, 8
NO_THINK = {"enable_thinking": False}
SUMMARIZE = ("Write a detailed summary (120-180 words) of the following article. Include the key facts: who, what, where, when, names, organizations, places, numbers and dates. Do not copy sentences. Do not add any names, numbers, dates or facts that are not in the article. Reply with the summary only.\n\nArticle:\n{}")
HEADER = ["text_id", "url", "model", "label", "row_start", "row_end", "truncated", "prompt", "text"]


class Observer:
    model = OBSERVER_MODEL

    def __init__(self):
        assert torch.cuda.is_available(), "GPU not detected"
        # max_num_batched_tokens: the logits of a chunk (x 131k vocab x 4 B) must fit next to the weights on the 8 GB GPU
        self.llm = LLM(OBSERVER_MODEL, max_model_len=6144, gpu_memory_utilization=GPU_UTIL, max_num_seqs=MAX_SEQS, max_num_batched_tokens=BATCHED_TOKENS, trust_remote_code=True, mamba_ssm_cache_dtype="float32", kv_cache_dtype="fp8", enforce_eager=True, logprobs_mode="raw_logprobs")
        self.tok = self.llm.get_tokenizer()

    def cut(self, text):
        """(text cut to MAX_TEXT_TOKENS tokens, its token ids, whether it was cut)."""
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= MAX_TEXT_TOKENS:
            return text, ids, False
        return self.tok.decode(ids[:MAX_TEXT_TOKENS]), ids[:MAX_TEXT_TOKENS], True

    def summarize(self, texts):
        """Greedy summaries of a batch of texts, thinking off."""
        chats = [[{"role": "user", "content": SUMMARIZE.format(t)}] for t in texts]
        outs = self.llm.chat(chats, SamplingParams(temperature=0, max_tokens=MAX_SUMMARY_TOKENS), chat_template_kwargs=NO_THINK, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outs]

    def scoring_prefix(self, summary):
        """Token ids of the chat turn holding the summary, after which the article is teacher-forced."""
        chat = self.tok.apply_chat_template([{"role": "user", "content": WRAP.format(summary)}], tokenize=False, add_generation_prompt=True, **NO_THINK)
        return self.tok(chat, add_special_tokens=False)["input_ids"]

    @staticmethod
    def token_row(logprobs, token_id):
        """logprobs = vLLM's {token_id: Logprob} of one position: the top 20 + the actual token (its rank can be > 20)."""
        row = np.zeros(TOP_K + 1, dtype=np.float32)
        for candidate in logprobs.values():
            if candidate.rank <= TOP_K:
                row[candidate.rank - 1] = np.exp(candidate.logprob)
        row[TOP_K] = np.exp(logprobs[token_id].logprob)
        return row

    def score(self, summaries, ids_list):
        """Per article an array (n_tokens, 21): the summary turn + the article in one forward pass (1 discarded token generated)."""
        prefixes = [self.scoring_prefix(s) for s in summaries]
        outs = self.llm.generate([{"prompt_token_ids": p + ids} for p, ids in zip(prefixes, ids_list)],
                                 SamplingParams(max_tokens=1, prompt_logprobs=TOP_K), use_tqdm=False)
        return [np.stack([self.token_row(o.prompt_logprobs[len(p) + k], t) for k, t in enumerate(ids)])
                for o, p, ids in zip(outs, prefixes, ids_list)]

    def stream(self, texts):
        """(summary, array, truncated) per text, in input order, one chunk of CHUNK_TEXTS at a time."""
        for c in range(0, len(texts), CHUNK_TEXTS):
            cuts = [self.cut(t) for t in texts[c:c + CHUNK_TEXTS]]
            summaries = self.summarize([text for text, _, _ in cuts])
            arrays = self.score(summaries, [ids for _, ids, _ in cuts])
            yield from zip(summaries, arrays, [truncated for _, _, truncated in cuts])


@dataclass
class ObserverStore:
    """OUT/<name>.npy (float32 (n_tokens, 21)) + <name>_index.csv (HEADER; rows [row_start, row_end) of the
    .npy) + <name>_meta.json. Resumes from existing files; saves atomically."""

    name: str
    model: str

    def __post_init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.meta_settings = {"model": self.model, "variant": "summary", "seed": SEED, "top_k": TOP_K, "max_text_tokens": MAX_TEXT_TOKENS, "labels_cut": True}
        self.npy, self.csv, self.meta = (OUT / f"{self.name}{x}" for x in (".npy", "_index.csv", "_meta.json"))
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
    """Score rows = [(text_id, url, text, label, model)] into OUT/<name>.* (resumes after the saved texts)."""
    store, last_save, started, interrupted = ObserverStore(name, observer.model), time.time(), time.time(), []
    done = [r[HEADER.index("text")] for r in store.index]
    assert done == [r[2] for r in rows[:len(done)]], f"{store.csv} holds other texts than the input: delete {OUT}/{name}.npy, _index.csv, _meta.json"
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
        print("interrupted, saving (the unfinished chunk of texts is dropped)", flush=True)
    finally:
        results.close()
        if store.rows:
            store.save()
            print("saved", store.npy, flush=True)
    if interrupted:  # Ctrl+C stops the whole script, not only this file
        sys.exit(130)


def class_rows(name):
    """[(text_id, url, text, label, model)] of one class of MODELS_TO_OBSERVE: its first PER_CLASS texts in a fixed random
    order, so a larger PER_CLASS only adds texts after the saved ones."""
    if name.endswith("_mt_bench"):
        items = load_mt_bench(OPENROUTER[name.removesuffix("_mt_bench")])
        return [(f"{name}_{n}", *item) for n, item in enumerate(items)]
    if name in ("human_mix", "Opus_mix"):
        mix = load_mix()
        is_human = mix.kind.str.startswith("human")
        texts = mix[is_human] if name == "human_mix" else mix[~is_human]  # Opus: sections, then full-paper windows
        label, model = (0, "human") if name == "human_mix" else (1, "claude-opus-5-5")
        return [(f"{name}_{n}", row.url, row.text, label, model) for n, row in enumerate(texts.itertuples())]
    if name.endswith("_mix"):
        items = load_mix_generated(OPENROUTER[name.removesuffix("_mix")])
        return [(f"{name}_{n}", *item) for n, item in enumerate(items)]
    if name in OPENROUTER:  # all generated texts up to PER_CLASS (a few prompts can fail for good, e.g. Opus' content filter)
        items = load_openrouter(OPENROUTER[name])  # prompt_ids are already a random order of the urls
        rows = [(f"{name}_{n}", *item) for n, item in enumerate(items)]
        return rows[:PER_CLASS]
    items = load_otb(OTB_SPLIT)
    order = random.Random(SEED).sample(range(len(items)), len(items))
    rows = [(f"{OTB_SPLIT}_{n}", *items[o]) for n, o in enumerate(order)]
    want_human = {"human": True, "OTB_models": False}[name]
    rows = [row for row in rows if (row[4] == "human") == want_human]
    assert len(rows) >= PER_CLASS, f"only {len(rows)} {name} texts, {PER_CLASS} wanted"
    return rows[:PER_CLASS]


def summarize_mix(observer):
    """Reversed prompts: greedy summaries of the mix database's Opus sections and human topic texts -> MIX_PROMPTS
    (+ words = the summarised text's word count)."""
    mix = load_mix()
    texts = mix[mix.kind != "human_section"].reset_index(drop=True)
    summaries = []
    for start in range(0, len(texts), PRINT_EVERY):
        summaries += observer.summarize(texts.text[start:start + PRINT_EVERY].tolist())
        print(f"{len(summaries)}/{len(texts)} summaries", flush=True)
    prompts = texts[["id", "url", "kind", "source"]].assign(summary=summaries, words=texts.text.str.split().str.len())
    prompts.to_parquet(MIX_PROMPTS)
    print(MIX_PROMPTS)


def main():
    """TASK "observe": every class of MODELS_TO_OBSERVE -> OUT/<class>.* (resumes where the saved files end);
    "mix_prompts": summarize_mix."""
    observer = Observer()
    if TASK == "mix_prompts":
        summarize_mix(observer)
        return
    for name in MODELS_TO_OBSERVE:
        run(name, class_rows(name), observer)


if __name__ == "__main__":
    main()
