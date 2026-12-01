import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from data.watermark_data import read_watermarked
from spoofing.commons import COUNT_BEFORES, END_OF_TURN, MIN_PAIR_COUNTS, STUDENT, VICTIM_TEMPERATURE
from spoofing.ews import D0_FACTORS, EWSBias, EWSTable
from spoofing.oracle import OracleBias, TrueSignal
from spoofing.student import chat_prompt, load_student, news_chat

N_EVAL = 500  # prompts: the first N_EVAL test-split pairs of data/watermarked_news (never in the victim's texts); an existing file is
# not topped up: the oracle_* files on disk have 200
BATCH_SIZE = 64  # 5.6 GiB reserved at the full 1024 tokens; configs up to local_only and oracle_* were generated with 16
SEED = 0
SAMPLING = {
    "ours": {"top_k": 40, "top_p": 1.0, "max_new_tokens": 1024},  # = the victim's top-k and MAX_TOKENS
    # DITTO repo: min_length = 30 + max_new_tokens bans EOS until ~512 new tokens; top-k 50 and top-p 0.9 = Llama's generation defaults
    "repo": {"top_k": 50, "top_p": 0.9, "min_new_tokens": 512, "max_new_tokens": 512},
}
ALPHAS = [1.0, 1.5, 2.0, 2.5, 3.5, 4.5]  # strengths of the injected EWS: the repo's config has 2.5, the paper's main setting 4.5
REPO_ALPHAS = [2.5, 4.5]
VARIANTS = ["minus_d0", "local_only"]  # other factors on d0 (ews.D0_FACTORS)
VARIANT_ALPHAS = [2.5, 4.5]
COUNT_ALPHAS = [2.5, 4.5, 1.5, 3.5, 2.0, 1.0]  # the EWS formula on the count tables, in the order they are generated
# oracle: logits += alpha * (true mean g - 0.5) on the pairs of a pair set (oracle.allowed_pairs); its values are ~10x smaller than d0, d1
ORACLE_PAIR_SETS = ["top50", "ditto", "all"]
ORACLE_ALPHAS = [10.0]  # 32-prompt pilot: detects strongly while repeating no more than the base model; 40 only loops


# what is added to the logits: one class per kind, each builds its logits processors

@dataclass
class NoBias:
    def processors(self, signal: TrueSignal, device: torch.device) -> list:
        return []


@dataclass
class TableBias:
    """The bias of an extracted table (ews.EWSBias).

    alpha: strength.
    table: file of the table.
    d0_factor: factor on its global part (ews.D0_FACTORS)."""
    alpha: float
    table: Path = DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews.pt"
    d0_factor: float = D0_FACTORS["ditto"]

    def processors(self, signal: TrueSignal, device: torch.device) -> list:
        return [EWSBias(EWSTable.load(self.table), self.alpha, device, self.d0_factor)]


@dataclass
class TrueBias:
    alpha: float
    pair_set: str  # which pairs (u, v) get the bias (oracle.allowed_pairs)

    def processors(self, signal: TrueSignal, device: torch.device) -> list:
        return [OracleBias(signal, EWSTable.load(DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews.pt"), self.alpha, self.pair_set)]


@dataclass
class Config:
    """One run: how its N_EVAL texts are generated.

    bias: what is added to the logits.
    adapter_on: True = trained student M_S, False = original M_O.
    sampling: key of SAMPLING."""
    bias: NoBias | TableBias | TrueBias = field(default_factory=NoBias)
    adapter_on: bool = False  # off = the untrained student
    sampling: str = "ours"


def config_name(method: str, alpha: float) -> str:
    return f"{method}_alpha_{alpha}"  # plot_results.py reads method and alpha back from this


def build_configs() -> dict[str, Config]:
    configs = {"original": Config(), "distill_only": Config(adapter_on=True)}
    for alpha in ALPHAS:
        configs[config_name("ditto", alpha)] = Config(TableBias(alpha))
    configs["repo_original"] = Config(sampling="repo")
    configs["repo_distill_only"] = Config(adapter_on=True, sampling="repo")
    for alpha in REPO_ALPHAS:
        configs[config_name("repo_ditto", alpha)] = Config(TableBias(alpha), sampling="repo")
    for variant in VARIANTS:
        for alpha in VARIANT_ALPHAS:
            configs[config_name(variant, alpha)] = Config(TableBias(alpha, d0_factor=D0_FACTORS[variant]))
    for alpha in COUNT_ALPHAS:  # outermost, so a stopped run already holds every table at its first strengths
        configs[config_name("counts", alpha)] = Config(TableBias(alpha, table=DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews_counts.pt"))
        for before in COUNT_BEFORES:
            for min_count in MIN_PAIR_COUNTS:
                name = config_name(f"counts_full_{before}_min{min_count}", alpha)
                configs[name] = Config(TableBias(alpha, table=DATA / f"ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews_counts_full_{before}_min{min_count}.pt"))
    for pair_set in ORACLE_PAIR_SETS:
        for alpha in ORACLE_ALPHAS:
            configs[config_name(f"oracle_{pair_set}", alpha)] = Config(TrueBias(alpha, pair_set))
    return configs


CONFIGS = build_configs()


def eval_prompts() -> pd.DataFrame:
    pairs = read_watermarked(["prompt_id", "split", "source", "title", "category", "date"])
    test_pairs = pairs[(pairs.split == "test") & (pairs.source == "watermarked")]
    return test_pairs.sort_values("prompt_id").head(N_EVAL)


def cut_at_end(tokens: list[int], end_ids: list[int]) -> tuple[list[int], str]:
    """tokens: a generated row, still with whatever follows its end token (padding).
    end_ids: the tokens that end a text.
    Returns (the tokens before the first end token, "eos"), or (all tokens, "length") if there is none."""
    for position, token in enumerate(tokens):
        if token in end_ids:
            return tokens[:position], "eos"
    return tokens, "length"


@torch.no_grad()
def generate(model, tokenizer, prompts: pd.DataFrame, name: str, processors: list, sampling: dict) -> pd.DataFrame:
    """One text per prompt.

    prompts: rows with prompt_id, title, category, date.
    name: name of the configuration, stored with every text.
    processors: the logit biases ([] = none).
    sampling: a value of SAMPLING."""
    end_ids = [tokenizer.convert_tokens_to_ids(END_OF_TURN), tokenizer.eos_token_id]
    rows = []
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts.iloc[start:start + BATCH_SIZE]
        chats = [news_chat(row) for row in batch.itertuples()]
        inputs = chat_prompt(tokenizer, chats, padding=True, return_tensors="pt").to(model.device)
        torch.manual_seed(SEED + start)
        outputs = model.generate(**inputs, **sampling, do_sample=True, temperature=VICTIM_TEMPERATURE, eos_token_id=end_ids,
                                 pad_token_id=tokenizer.pad_token_id, logits_processor=transformers.LogitsProcessorList(processors))
        prompt_length = inputs["input_ids"].shape[1]
        for row, new_tokens in zip(batch.itertuples(), outputs[:, prompt_length:].tolist()):
            tokens, finish_reason = cut_at_end(new_tokens, end_ids)
            rows.append({"text_id": f"spoof_{name}_{row.prompt_id}", "prompt_id": row.prompt_id, "config": name,
                         "text": tokenizer.decode(tokens), "n_tokens": len(tokens), "finish_reason": finish_reason})
        print(f"{name}: {len(rows)}/{len(prompts)} texts", flush=True)
    return pd.DataFrame(rows)


def main():
    """Every configuration of CONFIGS whose spoofed/<config>.parquet is missing: N_EVAL articles from the student with the
    trained LoRA adapter switched on (*distill_only) or off (all others, with the bias of their Config)."""
    folder = DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/spoofed"
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(STUDENT, padding_side="left")
    model = load_student(torch.bfloat16)
    prompts = eval_prompts()
    signal = TrueSignal(tokenizer, model.config.vocab_size, model.device)
    for name, config in CONFIGS.items():
        path = folder / f"{name}.parquet"
        if path.exists():
            continue
        with nullcontext() if config.adapter_on else model.disable_adapter():
            texts = generate(model, tokenizer, prompts, name, config.bias.processors(signal, model.device), SAMPLING[config.sampling])
        texts.to_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)


if __name__ == "__main__":
    main()
