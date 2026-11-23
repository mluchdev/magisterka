import sys
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
import transformers
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.spoof_data import SPOOFED, STUDENT, STUDENT_DIR, VICTIM_TEMPERATURE
from data.watermark_data import read_watermarked
from data_generation.watermarked_texts import USER

N_EVAL = 500  # prompts: the first N_EVAL test-split pairs of data/watermarked_news (never in the victim's texts)
BATCH_SIZE = 16
MAX_NEW = 1024  # = the victim's MAX_TOKENS
TOP_K = 40  # = the victim's sampling (synthid.watermark.TOP_K)
ADAPTER = STUDENT_DIR / "epoch_3"  # the trained student (distill.py, last epoch)
CONFIGS = {"original": False, "distill_only": True}  # configuration -> LoRA adapter on? (off = the untrained Qwen3-0.6B)
SEED = 0


def eval_prompts() -> pd.DataFrame:
    pairs = read_watermarked(["prompt_id", "split", "source", "title", "category", "date"])
    return pairs[(pairs.split == "test") & (pairs.source == "watermarked")].sort_values("prompt_id").head(N_EVAL)


@torch.no_grad()
def generate(model, tokenizer, prompts: pd.DataFrame, config: str) -> pd.DataFrame:
    """One sampled article per prompt (Qwen chat template, thinking off, temperature VICTIM_TEMPERATURE, top-k TOP_K)."""
    rows, end_ids = [], [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts.iloc[start:start + BATCH_SIZE]
        chats = [[{"role": "user", "content": USER.format(title=row.title, category=row.category, date=row.date)}] for row in batch.itertuples()]
        inputs = tokenizer.apply_chat_template(chats, add_generation_prompt=True, enable_thinking=False, padding=True, return_dict=True, return_tensors="pt").to(model.device)
        torch.manual_seed(SEED + start)
        outputs = model.generate(**inputs, do_sample=True, temperature=VICTIM_TEMPERATURE, top_k=TOP_K, top_p=1.0, max_new_tokens=MAX_NEW, eos_token_id=end_ids, pad_token_id=tokenizer.pad_token_id)
        for row, new in zip(batch.itertuples(), outputs[:, inputs["input_ids"].shape[1]:].tolist()):
            ended = [i for i, token in enumerate(new) if token in end_ids]  # generate pads finished rows with pad = <|endoftext|>
            tokens = new[:ended[0]] if ended else new
            rows.append({"text_id": f"spoof_{config}_{row.prompt_id}", "prompt_id": row.prompt_id, "config": config,
                         "text": tokenizer.decode(tokens), "n_tokens": len(tokens), "finish_reason": "eos" if ended else "length"})
        print(f"{config}: {len(rows)}/{len(prompts)} texts", flush=True)
    return pd.DataFrame(rows)


def main():
    """Every configuration of CONFIGS whose data/spoofing/spoofed/<config>.parquet is missing: N_EVAL articles from Qwen3-0.6B
    with the trained LoRA adapter switched on (distill_only) or off (original)."""
    SPOOFED.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(STUDENT, padding_side="left")
    base = transformers.AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).eval()
    prompts = eval_prompts()
    for config, adapter_on in CONFIGS.items():
        path = SPOOFED / f"{config}.parquet"
        if path.exists():
            continue
        with nullcontext() if adapter_on else model.disable_adapter():
            texts = generate(model, tokenizer, prompts, config)
        texts.to_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)


if __name__ == "__main__":
    main()
