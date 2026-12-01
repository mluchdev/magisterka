import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from data.watermark_data import read_watermarked
from spoofing.commons import COUNT_BEFORES, MIN_PAIR_COUNTS, REFUSALS, STUDENT, read_victim, training_texts
from spoofing.ews import TOP, EWSTable, bias, prefix_rows, prefix_weights

CHUNK = 200  # positions turned into probabilities at once: 200 x 128k vocabulary in float32 = 0.1 GB


@dataclass
class VictimCounts:
    """What follows what in the victim's texts. Every token that is followed by something is a prefix u."""
    prefixes: torch.Tensor  # (prefixes,)
    tokens: torch.Tensor  # (prefixes, TOP) the most frequent next tokens v of every u; filled up with token 0
    counts: torch.Tensor  # (prefixes, TOP) how often v follows u; 0 on the filled up places
    prefix_counts: torch.Tensor  # (prefixes,) how often anything follows u
    next_tokens: torch.Tensor  # (vocab,) how often every token follows anything


@dataclass
class Shares:
    """How probable the next tokens are, on one side of the formula (with or without the watermark)."""
    tokens: torch.Tensor  # (vocab,) over all positions
    pairs: torch.Tensor  # (prefixes, TOP) v after u, for the pairs of VictimCounts.tokens


def tokenize(tokenizer, texts) -> list[list[int]]:
    return [tokenizer(text, add_special_tokens=False).input_ids for text in texts]


def unwatermarked_texts():
    """The unwatermarked Nemotron news of the watermarked database (the twins), same prompt style as the victim's texts. The test
    split is left out: spoof.py takes its prompts from it."""
    texts = read_watermarked(["source", "split", "finish_reason", "text"])
    wanted = (texts.source == "twin") & (texts.split != "test") & (texts.finish_reason == "eos")
    refusal = texts.text.str.lstrip().str.startswith(REFUSALS)
    return texts[wanted & ~refusal].text


def count_followers(texts: list[list[int]]) -> dict[int, Counter]:
    """texts: lists of student tokens. Returns u -> Counter of the tokens that follow u."""
    followers = defaultdict(Counter)
    for tokens in texts:
        for previous, following in zip(tokens, tokens[1:]):
            followers[previous][following] += 1
    return followers


def victim_counts(followers: dict[int, Counter], vocab: int) -> VictimCounts:
    """followers: count_followers of the victim's texts.
    vocab: size of the student model's output."""
    prefixes = sorted(followers)
    tokens = np.zeros((len(prefixes), TOP), dtype=np.int64)
    counts = np.zeros((len(prefixes), TOP), dtype=np.float32)
    prefix_counts = np.zeros(len(prefixes), dtype=np.float32)
    next_tokens = np.zeros(vocab, dtype=np.float32)
    for row, previous in enumerate(prefixes):
        for column, (following, count) in enumerate(followers[previous].most_common(TOP)):
            tokens[row, column] = following
            counts[row, column] = count
        prefix_counts[row] = followers[previous].total()
        for following, count in followers[previous].items():
            next_tokens[following] += count
    return VictimCounts(torch.tensor(prefixes), torch.from_numpy(tokens), torch.from_numpy(counts),
                        torch.from_numpy(prefix_counts), torch.from_numpy(next_tokens))


def text_shares(followers: dict[int, Counter], victim: VictimCounts) -> Shares:
    """"before" from counts: how often v follows u in other texts, 0 if it never does.

    followers: count_followers of the unwatermarked texts.
    victim: gives the pairs to look up."""
    tokens = torch.zeros_like(victim.next_tokens)
    for counter in followers.values():
        for following, count in counter.items():
            tokens[following] += count
    pairs = np.zeros(victim.tokens.shape, dtype=np.float32)
    for row, (previous, candidates) in enumerate(zip(victim.prefixes.tolist(), victim.tokens.tolist())):
        counter = followers.get(previous, Counter())
        total = max(counter.total(), 1)  # a prefix these texts never continue: all its shares are 0
        pairs[row] = [counter[following] / total for following in candidates]
    return Shares(tokens / tokens.sum(), torch.from_numpy(pairs))


@torch.no_grad()
def model_shares(model, texts: list[list[int]], victim: VictimCounts) -> Shares:
    """"before" from the original model M_O: its mean probability of v over the positions of the victim's texts that follow u.
    Only the TOP pairs of every prefix are summed: all pairs of all prefixes would take 22 GB.

    texts: the victim's texts in student tokens, the same ones `victim` was counted from."""
    rows = prefix_rows(victim.prefixes.cuda(), model.config.vocab_size)
    candidates = torch.cat([victim.tokens, torch.zeros_like(victim.tokens[:1])]).cuda()  # a last row for rows' "no prefix"
    total = torch.zeros(model.config.vocab_size, dtype=torch.float64, device="cuda")
    listed = torch.zeros(candidates.shape, dtype=torch.float64, device="cuda")
    for number, tokens in enumerate(texts, start=1):
        ids = torch.tensor(tokens[:-1], dtype=torch.long, device="cuda")  # the positions that have a next token
        hidden = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
        for start in range(0, len(ids), CHUNK):
            row = rows[ids[start:start + CHUNK]]
            probabilities = model.lm_head(hidden[start:start + CHUNK]).float().softmax(-1)
            total += probabilities.sum(0)
            listed.index_add_(0, row, probabilities.gather(1, candidates[row]).double())
        if number % 500 == 0:
            print(f"M_O: {number}/{len(texts)} texts", flush=True)
    total = total.cpu()
    means = listed[:-1].cpu() / victim.prefix_counts[:, None]
    return Shares((total / total.sum()).float(), means.float())


def count_table(victim: VictimCounts, before: Shares, min_count: int) -> EWSTable:
    """The DITTO formula with "after" = how often the token really follows in the victim's texts.

    victim: the victim's counts.
    before: the same shares without the watermark.
    min_count: pairs seen fewer times get no local bias."""
    n_positions = victim.prefix_counts.sum()
    d0 = bias(victim.next_tokens / n_positions, before.tokens)
    d1 = bias(victim.counts / victim.prefix_counts[:, None], before.pairs)
    d1 = torch.where(victim.counts >= min_count, d1, 0)
    weights = prefix_weights((victim.prefix_counts / n_positions).numpy())
    return EWSTable(d0, victim.prefixes, victim.tokens, d1, weights)


def main():
    """The EWS without a trained student, from the full victim texts and with every token as a prefix: one table per "before"
    source (COUNT_BEFORES) and minimum pair count (MIN_PAIR_COUNTS) -> data/ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews_counts_full_<before>_min<min count>.pt."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(STUDENT)
    model = transformers.AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32, device_map="cuda").eval()
    texts = tokenize(tokenizer, training_texts(read_victim(["text", "held_out", "finish_reason"])).text)
    victim = victim_counts(count_followers(texts), model.config.vocab_size)
    unwatermarked = tokenize(tokenizer, unwatermarked_texts())
    print(f"{len(texts)} victim texts, {int(victim.prefix_counts.sum())} counted pairs, {len(victim.prefixes)} prefixes; "
          f"{len(unwatermarked)} unwatermarked texts", flush=True)

    befores = {}
    for source in COUNT_BEFORES:
        if source == "texts":
            befores[source] = text_shares(count_followers(unwatermarked), victim)
        else:
            befores[source] = model_shares(model, texts, victim)

    for source, before in befores.items():
        for min_count in MIN_PAIR_COUNTS:
            table = count_table(victim, before, min_count)
            path = DATA / f"ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews_counts_full_{source}_min{min_count}.pt"
            table.save(path)
            print(f"{path.name}: global bias on {(table.d0 > 0).sum()} tokens, local bias on {(table.values > 0).sum()} pairs",
                  flush=True)


if __name__ == "__main__":
    main()
