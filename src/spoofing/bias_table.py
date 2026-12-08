from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import transformers

TOP = 50  # local bias only on the TOP most frequent next tokens of every prefix
WEIGHT_POWER = 0.3  # prefix weight w = (log f / log f_max) ** -0.3


def prefix_rows(prefixes: torch.Tensor, vocab: int) -> torch.Tensor:
    """For looking a token up in a table that has one row per prefix plus a last row shared by all other tokens.

    prefixes: (prefixes,) the tokens that own a row, in row order.
    vocab: number of attacker tokens.
    Returns (vocab,): token -> its row."""
    rows = torch.full((vocab,), len(prefixes), device=prefixes.device)
    rows[prefixes] = torch.arange(len(prefixes), device=prefixes.device)
    return rows


@dataclass
class BiasTable:
    """The content of a count_table_*.pt: one number d0(v) for every token v, and for every previous token u ("prefix") a list
    of TOP next tokens v with their numbers d1(u, v)."""
    d0: torch.Tensor  # (vocab,) global bias d0(v)
    prefixes: torch.Tensor  # (prefixes,) the tokens u that have a local bias
    tokens: torch.Tensor  # (prefixes, TOP) the tokens v each local bias is on
    values: torch.Tensor  # (prefixes, TOP) d1(u, v) of those tokens
    weights: torch.Tensor  # (prefixes,) w(u)

    @classmethod
    def load(cls, path: Path) -> "BiasTable":
        return cls(**torch.load(path))

    def save(self, path: Path):
        torch.save(vars(self), path)


class TableBias(transformers.LogitsProcessor):
    """logit(v) += alpha * (d0(v) + w(u) * d1(u, v)), u = the last token of the text. transformers runs it before temperature
    and top-k.

    The local part stays a list of TOP entries per prefix (a full prefixes x vocabulary table would take 22 GB with every token
    as a prefix). One extra last row of zeros serves the tokens that are no prefix."""

    def __init__(self, table: BiasTable, alpha: float, device: torch.device):
        local = alpha * (table.values * table.weights[:, None])
        no_tokens = torch.zeros_like(table.tokens[:1])
        no_values = torch.zeros_like(local[:1])
        self.global_bias = alpha * table.d0.to(device)
        self.local_tokens = torch.cat([table.tokens, no_tokens]).to(device)  # (prefixes + 1, TOP)
        self.local_values = torch.cat([local, no_values]).to(device)  # (prefixes + 1, TOP)
        self.rows = prefix_rows(table.prefixes.to(device), len(table.d0))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        rows = self.rows[input_ids[:, -1]]
        # add, not overwrite: a row filled up with token 0 and value 0 repeats that token
        return (scores + self.global_bias).scatter_add(1, self.local_tokens[rows], self.local_values[rows])


def bias(after: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    """d = 0.5 * min(after / before, 2) where after > before, else 0.

    after: how probable tokens are where the watermark is (counts in the victim's texts).
    before: how probable the same tokens are without it. Both have the same shape."""
    ratio = (after / (before + 1e-9)).clamp(max=2)
    return torch.where(after > before, 0.5 * ratio, 0)


def prefix_weights(frequencies: np.ndarray) -> torch.Tensor:
    """w(u): the rarer the prefix, the smaller its weight.

    frequencies: (prefixes,) share of every prefix among all tokens."""
    return torch.tensor(1 / (np.log(frequencies) / np.log(frequencies.max())) ** WEIGHT_POWER, dtype=torch.float32)
