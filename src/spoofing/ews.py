import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).parent.parent))
from spoofing.commons import read_victim, training_texts

# DITTO repo (watermark_stealing/, utils/analyze_prefix_frequency.py):
CONTEXT = 200  # only the first 200 tokens of each response are fed to the models (no prompt)
MIN_FREQUENCY = 5e-5  # a one-token prefix gets a local bias if its share of all prefixes in the responses is above this
TOP = 50  # local bias only on the TOP tokens with the highest "after" probability of that prefix
WEIGHT_POWER = 0.3  # prefix weight w = (log f / log f_max) ** -0.3
BATCH_TEXTS = 1  # fp32 softmax of 200 positions x 128k vocabulary = 0.1 GB; the Llama model + per-prefix sums leave no room for more

# our variants of the formula, logits += alpha * (factor * d0(v) + w(u) * d1(u, v)): name -> factor on the global part
D0_FACTORS = {"ditto": 1.0, "minus_d0": -1.0, "local_only": 0.0}  # factor 1 = DITTO
FORMULAS = {"ditto": "a·d0 + a·w·d1", "minus_d0": "-a·d0 + a·w·d1", "local_only": "a·w·d1"}


def prefix_rows(prefixes: torch.Tensor, vocab: int) -> torch.Tensor:
    """For looking a token up in a table that has one row per prefix plus a last row shared by all other tokens.

    prefixes: (prefixes,) the tokens that own a row, in row order.
    vocab: number of student tokens.
    Returns (vocab,): token -> its row."""
    rows = torch.full((vocab,), len(prefixes), device=prefixes.device)
    rows[prefixes] = torch.arange(len(prefixes), device=prefixes.device)
    return rows


@dataclass
class EWSTable:
    """The extracted watermark signal, the content of ews.pt and ews_counts.pt: one number d0(v) for every token v, and for a
    few thousand frequent previous tokens u ("prefixes") a list of 50 next tokens v with their numbers d1(u, v)."""
    d0: torch.Tensor  # (vocab,) global bias d0(v)
    prefixes: torch.Tensor  # (prefixes,) the tokens u that have a local bias
    tokens: torch.Tensor  # (prefixes, TOP) the tokens v each local bias is on
    values: torch.Tensor  # (prefixes, TOP) d1(u, v) of those tokens
    weights: torch.Tensor  # (prefixes,) w(u)

    @classmethod
    def load(cls, path: Path) -> "EWSTable":
        return cls(**torch.load(path))

    def save(self, path: Path):
        torch.save(vars(self), path)

    def dense(self, entries: torch.Tensor) -> torch.Tensor:
        """Spreads one value per listed pair over the whole vocabulary.

        entries: (prefixes, TOP) a number for every pair (prefix u, listed token v), e.g. d1 or True/False.
        Returns (prefixes + 1, vocab); 0 / False for unlisted pairs and in the whole last row (tokens that are no prefix)."""
        table = torch.zeros(len(self.prefixes) + 1, len(self.d0), dtype=entries.dtype)
        return table.scatter_(1, self.tokens, entries)


class EWSBias(transformers.LogitsProcessor):
    """DITTO's spoofing (the repo's ReverseWatermarkLogitsProcessor without its n = 2 part, which never matched):
    logit(v) += alpha * (d0_factor * d0(v) + w(u) * d1(u, v)), u = the last token of the text. transformers runs it before
    temperature and top-k.

    table: the extracted signal (ews.pt or ews_counts.pt).
    alpha: strength of the bias.
    d0_factor: factor on the global part, see D0_FACTORS.

    The local part stays a list of TOP entries per prefix (a full prefixes x vocabulary table would take 22 GB for the count
    tables with every token as a prefix). One extra last row of zeros serves the tokens that are no prefix."""

    def __init__(self, table: EWSTable, alpha: float, device: torch.device, d0_factor: float = 1.0):
        local = alpha * (table.values * table.weights[:, None])
        no_tokens = torch.zeros_like(table.tokens[:1])
        no_values = torch.zeros_like(local[:1])
        self.global_bias = d0_factor * alpha * table.d0.to(device)
        self.local_tokens = torch.cat([table.tokens, no_tokens]).to(device)  # (prefixes + 1, TOP)
        self.local_values = torch.cat([local, no_values]).to(device)  # (prefixes + 1, TOP)
        self.rows = prefix_rows(table.prefixes.to(device), len(table.d0))

    def local_of(self, previous: torch.Tensor, following: torch.Tensor) -> torch.Tensor:
        """previous, following: (pairs,), pair i is (previous[i], following[i]).
        Returns (pairs,) the local bias of every pair, 0 if it is not listed."""
        rows = self.rows[previous]
        listed = self.local_tokens[rows] == following[:, None]
        return (self.local_values[rows] * listed).sum(1)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        rows = self.rows[input_ids[:, -1]]
        # add, not overwrite: a row filled up with token 0 and value 0 repeats that token
        return (scores + self.global_bias).scatter_add(1, self.local_tokens[rows], self.local_values[rows])


# ---- building a table from the victim's texts (extract.py, extract_counts.py) ----

@dataclass
class VictimTokens:
    """The attacker's data: the victim's training texts in student tokens, and the prefixes that get a local bias."""
    responses: list[list[int]]  # every training text
    contexts: list[list[int]]  # its first CONTEXT tokens
    prefixes: list[int]
    frequencies: np.ndarray  # share of every prefix among all response tokens


def read_victim_tokens(tokenizer) -> VictimTokens:
    """tokenizer: the student's; the victim's texts are re-cut into its tokens."""
    victim = read_victim(["text", "held_out", "finish_reason"])
    responses = [tokenizer(text, add_special_tokens=False).input_ids for text in training_texts(victim).text]
    contexts = [tokens[:CONTEXT] for tokens in responses]

    counts = Counter()
    for tokens in responses:
        counts.update(tokens[:-1])  # the repo drops each response's last token
    total = sum(counts.values())
    seen_in_contexts = {token for tokens in contexts for token in tokens}  # the repo skips prefixes without a context
    prefixes, frequencies = [], []
    for token, count in counts.items():
        if count / total > MIN_FREQUENCY and token in seen_in_contexts:
            prefixes.append(token)
            frequencies.append(count / total)
    return VictimTokens(responses, contexts, prefixes, np.array(frequencies))


def context_counts(data: VictimTokens) -> torch.Tensor:
    """(prefixes, 1) how many of the contexts end in each prefix."""
    counts = Counter()
    for tokens in data.contexts:
        counts.update(tokens)
    return torch.tensor([counts[token] for token in data.prefixes])[:, None]


def pad_right(batch: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """batch: several texts as lists of tokens.
    Returns (tokens, attention mask), both (texts, longest text), on the GPU."""
    ids = pad_sequence([torch.tensor(tokens, dtype=torch.long) for tokens in batch], batch_first=True)
    mask = pad_sequence([torch.ones(len(tokens), dtype=torch.long) for tokens in batch], batch_first=True)
    return ids.cuda(), mask.cuda()


@torch.no_grad()
def mean_probabilities(model, data: VictimTokens) -> tuple[torch.Tensor, torch.Tensor]:
    """The next-token probabilities after every context of the victim's texts.

    model: the student, with the adapter on (M_S) or off (M_O).
    Returns (vocab,) the probabilities summed over all contexts, on the GPU; and (prefixes, vocab) the mean over the contexts
    that end in each prefix, on the CPU."""
    vocab = model.config.vocab_size
    rows = prefix_rows(torch.tensor(data.prefixes, device="cuda"), vocab)
    total = torch.zeros(vocab, device="cuda")
    per_prefix = torch.zeros(len(data.prefixes) + 1, vocab, device="cuda")
    for start in range(0, len(data.contexts), BATCH_TEXTS):
        ids, mask = pad_right(data.contexts[start:start + BATCH_TEXTS])
        real = mask.bool()
        probabilities = model(input_ids=ids, attention_mask=mask).logits.float().softmax(-1)[real]
        total += probabilities.sum(0)
        per_prefix.index_add_(0, rows[ids[real]], probabilities)
    return total, per_prefix[:-1].cpu() / context_counts(data)  # the last row collected the contexts without a prefix


def bias(after: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    """DITTO's formula for d: 0.5 * min(after / before, 2) where after > before, else 0.

    after: how probable tokens are where the watermark is (M_S, or counts in the victim's texts).
    before: how probable the same tokens are under the original model M_O. Both have the same shape."""
    ratio = (after / (before + 1e-9)).clamp(max=2)
    return torch.where(after > before, 0.5 * ratio, 0)


def prefix_weights(frequencies: np.ndarray) -> torch.Tensor:
    """w(u): the rarer the prefix, the smaller its weight.

    frequencies: (prefixes,) share of every prefix among all tokens."""
    return torch.tensor(1 / (np.log(frequencies) / np.log(frequencies.max())) ** WEIGHT_POWER, dtype=torch.float32)


def build_table(data: VictimTokens, d0: torch.Tensor, after: torch.Tensor, before: torch.Tensor) -> EWSTable:
    """data: the victim's tokens and prefixes.
    d0: (vocab,) the finished global bias.
    after, before: (prefixes, vocab) next-token probabilities per prefix, with and without the watermark (see bias). Only the
    TOP tokens by `after` of each prefix are kept."""
    top = after.topk(TOP, dim=1)
    values = bias(top.values, before.gather(1, top.indices))
    return EWSTable(d0, torch.tensor(data.prefixes), top.indices, values, prefix_weights(data.frequencies))
