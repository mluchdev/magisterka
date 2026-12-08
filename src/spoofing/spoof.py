import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.watermark_data import read_watermarked
from spoofing.commons import ATTACKER, CHAT_DATE, END_OF_TURN, SPOOFING, VICTIM_TEMPERATURE
from spoofing.predict_g import (APPLY_CORPUS, FEATURES, Statistics, candidate_features, corpus_statistics, jovanovic_score,
                                learned_model)
from spoofing.victim_texts import news_chat
from synthid.watermark import TOP_K

OUT = SPOOFING / "spoofed"
N_EVAL = 500  # prompts: the first N_EVAL test-split pairs of data/watermarked_news (in neither corpus)
BATCH_SIZE = 64  # left-padded; bf16 Llama 1B at 1024 new tokens fits the 8 GB GPU
MAX_NEW_TOKENS = 1024  # = the corpora's MAX_TOKENS
SEED = 0
# predicted g: logit(v) += beta * (g(v) - sum_w p(w) g(w)); 30 = first-order SynthID tilt, sum over 30 layers of log(1 + g_l - mean g_l)
BETAS = [15, 30, 60]
JOVANOVIC_DELTA = 7.5  # delta_att of Jovanović et al. 2024, added to the logits before temperature


@dataclass
class NoBias:
    def bias(self, previous: np.ndarray, top_ids: np.ndarray, top_logprobs: np.ndarray) -> np.ndarray:
        return np.zeros(top_ids.shape)


@dataclass
class Jovanovic:
    statistics: Statistics  # of the victim's texts
    delta: float

    def bias(self, previous: np.ndarray, top_ids: np.ndarray, top_logprobs: np.ndarray) -> np.ndarray:
        features = candidate_features(self.statistics, previous, top_ids, top_logprobs)
        return self.delta * jovanovic_score(features).reshape(top_ids.shape) / VICTIM_TEMPERATURE


@dataclass
class PredictedG:
    statistics: Statistics  # of the victim's texts
    model: HistGradientBoostingRegressor  # predict_g.learned_model(): learned on the attacker's own key
    beta: float

    def bias(self, previous: np.ndarray, top_ids: np.ndarray, top_logprobs: np.ndarray) -> np.ndarray:
        features = candidate_features(self.statistics, previous, top_ids, top_logprobs)
        g = self.model.predict(features[FEATURES]).reshape(top_ids.shape)
        p = features.p.to_numpy().reshape(top_ids.shape)
        return self.beta * (g - (p * g).sum(1, keepdims=True))


class SpoofBias(transformers.LogitsProcessor):
    """Llama's top-40 log-probabilities / VICTIM_TEMPERATURE + the scorer's bias; every other token -inf. Does the whole sampling
    setup, so generate() runs with temperature 1 and no top-k / top-p of its own."""

    def __init__(self, scorer, prompt_length: int):
        self.scorer = scorer
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        top = scores.float().log_softmax(-1).topk(TOP_K)
        scaled = top.values / VICTIM_TEMPERATURE
        if input_ids.shape[1] > self.prompt_length:  # the first article token has no article token before it
            bias = self.scorer.bias(input_ids[:, -1].cpu().numpy(), top.indices.cpu().numpy(), top.values.cpu().numpy())
            scaled = scaled + torch.tensor(bias, dtype=scaled.dtype, device=scaled.device)
        return torch.full(scores.shape, -torch.inf, device=scores.device).scatter(1, top.indices, scaled)


def eval_prompts() -> pd.DataFrame:
    pairs = read_watermarked(["prompt_id", "split", "source", "title", "category", "date"])
    test_pairs = pairs[(pairs.split == "test") & (pairs.source == "watermarked")]
    return test_pairs.sort_values("prompt_id").head(N_EVAL)


def cut_at_end(tokens: list[int], end_ids: list[int]) -> tuple[list[int], str]:
    for position, token in enumerate(tokens):
        if token in end_ids:
            return tokens[:position], "eos"
    return tokens, "length"


def generate(model, tokenizer, prompts: pd.DataFrame, name: str, scorer) -> pd.DataFrame:
    end_ids = [tokenizer.convert_tokens_to_ids(END_OF_TURN), tokenizer.eos_token_id]
    rows = []
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts.iloc[start:start + BATCH_SIZE]
        chats = [news_chat(row) for row in batch.itertuples()]
        inputs = tokenizer.apply_chat_template(chats, add_generation_prompt=True, date_string=CHAT_DATE, return_dict=True,
                                               padding=True, return_tensors="pt").to(model.device)
        prompt_length = inputs["input_ids"].shape[1]
        torch.manual_seed(SEED + start)
        outputs = model.generate(**inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=MAX_NEW_TOKENS,
                                 eos_token_id=end_ids, pad_token_id=tokenizer.pad_token_id,
                                 logits_processor=transformers.LogitsProcessorList([SpoofBias(scorer, prompt_length)]))
        for row, new_tokens in zip(batch.itertuples(), outputs[:, prompt_length:].tolist()):
            tokens, finish_reason = cut_at_end(new_tokens, end_ids)
            rows.append({"text_id": f"spoof_{name}_{row.prompt_id}", "prompt_id": row.prompt_id, "config": name,
                         "text": tokenizer.decode(tokens), "n_tokens": len(tokens), "finish_reason": finish_reason})
        print(f"{name}: {len(rows)}/{len(prompts)} texts", flush=True)
    return pd.DataFrame(rows)


def config_names() -> list[str]:
    return ["original", "jovanovic"] + [f"g_beta_{beta:g}" for beta in BETAS]


def scorers(names: list[str]) -> dict:
    statistics = corpus_statistics(APPLY_CORPUS)  # key-free: Llama's counts of the victim's texts
    model = learned_model()  # constants from the attacker's own key
    found = {"original": NoBias(), "jovanovic": Jovanovic(statistics, JOVANOVIC_DELTA)}
    for beta in BETAS:
        found[f"g_beta_{beta:g}"] = PredictedG(statistics, model, beta)
    return {name: found[name] for name in names}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pending = [name for name in config_names() if not (OUT / f"{name}.parquet").exists()]
    print(f"configs to generate: {pending}", flush=True)
    if not pending:
        return
    tokenizer = transformers.AutoTokenizer.from_pretrained(ATTACKER, padding_side="left")
    model = transformers.AutoModelForCausalLM.from_pretrained(ATTACKER, dtype=torch.bfloat16, device_map="cuda").eval()
    prompts = eval_prompts()
    for name, scorer in scorers(pending).items():
        path = OUT / f"{name}.parquet"
        texts = generate(model, tokenizer, prompts, name, scorer)
        texts.to_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)


if __name__ == "__main__":
    main()
