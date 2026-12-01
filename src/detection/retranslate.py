import difflib
import importlib.util
import os
import signal
import sys
import time
from pathlib import Path

VLLM_PYTHON = Path(__file__).resolve().parents[2] / ".venv-vllm" / "bin" / "python"
if importlib.util.find_spec("vllm") is None:  # vLLM pins its own torch build, so it lives in .venv-vllm: rerun this script there
    os.execv(VLLM_PYTHON, [str(VLLM_PYTHON), *sys.argv])
os.environ.setdefault("CUDA_HOME", "/opt/cuda")  # vLLM/FlashInfer compile kernels with nvcc
os.environ["PATH"] = f"{Path(sys.executable).parent}:/opt/cuda/bin:{os.environ['PATH']}"
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

import pandas as pd
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.watermark_data import ATTACKED, RETRANSLATION, read_watermarked

PARTS = ATTACKED / f"{RETRANSLATION}_parts"  # one file per PART_TEXTS texts (resume by text_id); joined at the end
TRANSLATOR = "Qwen/Qwen3-4B-Instruct-2507-FP8"
SOURCES = ["watermarked"]  # which texts of the database to retranslate (twins and humans left out)
PART_TEXTS = 128  # ~3.5 min of work: what a Ctrl+C can lose
# 8 GB GPU: the weights take 4.3 GiB; smaller prefill chunks and an FP8 KV cache leave room for ~100 paragraphs at once
GPU_UTIL, MAX_MODEL_LEN, BATCHED_TOKENS = 0.85, 8192, 2048  # 0.90 ran out of memory with ~0.5 GB used by the desktop
TO_CHINESE = "Translate the following text into Simplified Chinese. Output only the translation.\n\n{}"
TO_ENGLISH = "Translate the following text into English. Output only the translation.\n\n{}"


def translate(llm, pieces: list[str], prompt: str) -> tuple[list[str], int]:
    """Greedy translation of every piece (one request each) -> translations, number cut at max_tokens."""
    tokenizer = llm.get_tokenizer()
    params = [SamplingParams(temperature=0, max_tokens=min(3 * len(tokenizer(piece).input_ids) + 50, MAX_MODEL_LEN // 2)) for piece in pieces]
    outputs = llm.chat([[{"role": "user", "content": prompt.format(piece)}] for piece in pieces], params, use_tqdm=False)
    return [output.outputs[0].text.strip() for output in outputs], sum(output.outputs[0].finish_reason == "length" for output in outputs)


def word_edits(original: str, attacked: str) -> int:
    """Words of the attacked text that difflib cannot match to the original (a rough edit count)."""
    new_words = attacked.split()
    blocks = difflib.SequenceMatcher(None, original.split(), new_words, autojunk=False).get_matching_blocks()
    return len(new_words) - sum(block.size for block in blocks)


def retranslate(llm, texts: pd.DataFrame) -> pd.DataFrame:
    """EN -> ZH -> EN of every text, paragraph by paragraph (split at blank lines, joined back the same way)
    -> text_id, text, n_edits, chinese."""
    paragraphs = [text.split("\n\n") for text in texts.text]
    flat = [paragraph for text in paragraphs for paragraph in text]
    started = time.monotonic()
    chinese, cut_chinese = translate(llm, flat, TO_CHINESE)
    english, cut_english = translate(llm, chinese, TO_ENGLISH)
    print(f"{len(texts)} texts, {len(flat)} paragraphs in {time.monotonic() - started:.0f} s; "
          f"cut at max_tokens: {cut_chinese} to Chinese, {cut_english} back to English", flush=True)
    rows, k = [], 0
    for text_id, text, pieces in zip(texts.text_id, texts.text, paragraphs):
        back = "\n\n".join(english[k:k + len(pieces)])
        rows.append({"text_id": text_id, "text": back, "n_edits": word_edits(text, back), "chinese": "\n\n".join(chinese[k:k + len(pieces)])})
        k += len(pieces)
    return pd.DataFrame(rows)


def main():
    """Retranslate the SOURCES texts of the watermarked database through Chinese
    -> ATTACKED/retranslation_zh.parquet. Resumable per part of PART_TEXTS texts; Ctrl+C (or the end) joins the parts done so
    far into that file, so after a stop it holds only part of the texts until a re-run finishes them."""
    PARTS.mkdir(parents=True, exist_ok=True)
    texts = read_watermarked(["text_id", "source", "text"])
    texts = texts[texts.source.isin(SOURCES)].sort_values("text_id", ignore_index=True)
    done = set(pd.read_parquet(PARTS, columns=["text_id"]).text_id) if any(PARTS.glob("*.parquet")) else set()
    todo, n_parts = texts[~texts.text_id.isin(done)], len(list(PARTS.glob("*.parquet")))
    print(f"{len(texts)} texts, {len(texts) - len(todo)} already retranslated", flush=True)
    llm = LLM(TRANSLATOR, gpu_memory_utilization=GPU_UTIL, max_model_len=MAX_MODEL_LEN, max_num_batched_tokens=BATCHED_TOKENS,
              kv_cache_dtype="fp8")
    try:
        for start in range(0, len(todo), PART_TEXTS):
            part = PARTS / f"part_{n_parts:05d}.parquet"
            retranslate(llm, todo[start:start + PART_TEXTS]).to_parquet(part.with_suffix(".tmp"))
            part.with_suffix(".tmp").rename(part)  # atomic: a stopped run never leaves half a part
            n_parts += 1
            print(f"wrote {part} ({min(start + PART_TEXTS, len(todo))}/{len(todo)} texts of this run)", flush=True)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # uv forwards Ctrl+C once more: a second one must not cut the save short
        print("Ctrl+C: the part in progress is dropped, the finished parts are joined", flush=True)
    joined = pd.read_parquet(PARTS).sort_values("text_id", ignore_index=True)
    path = ATTACKED / f"{RETRANSLATION}.parquet"
    joined.to_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    print(f"wrote {path}: {len(joined)} of {len(texts)} texts", flush=True)


if __name__ == "__main__":
    main()
