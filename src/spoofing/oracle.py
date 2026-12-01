import sys
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import OBSERVER_MODEL
from spoofing.commons import VICTIM_KEY, WATERMARK_HISTORY, WATERMARK_NGRAM
from spoofing.ews import EWSTable, prefix_rows
from synthid.watermark import processor


def victim_token_ids(tokenizer, vocab: int) -> torch.Tensor:
    """The student (Llama) and the victim (Nemotron) give the same text different token numbers (" the" is 279 and 1278), and
    the watermark's g-values are computed from the victim's numbers. Returns (vocab,): student token -> victim token with the
    same text, -1 if the victim has no single token for it (45% of the vocabulary, 4.5% of the tokens in real victim texts)."""
    victim_tokenizer = transformers.AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    special = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
    tokens = [token for token in range(vocab) if token not in special]
    texts = tokenizer.batch_decode([[token] for token in tokens])  # the text of every student token
    encodings = victim_tokenizer(texts, add_special_tokens=False).input_ids  # how the victim cuts each of those texts

    victim_ids = torch.full((vocab,), -1)
    for token, text, encoding in zip(tokens, texts, encodings):
        # some tokens hold only a few bytes of one character: their text shows as "�", so they cannot be matched
        if len(encoding) == 1 and "�" not in text:
            victim_ids[token] = encoding[0]
    return victim_ids


class TrueSignal:
    """The truth about the watermark, which only we can compute (we hold the victim's key). For a previous token u and a next
    token v: mean of the 30 g-values of (u, v) minus 0.5; positive = the watermark favours v after u. u, v are student tokens."""

    def __init__(self, tokenizer, vocab: int, device: torch.device):
        """tokenizer: the student's.
        vocab: size of the student model's output (128,256), larger than the number of real tokens."""
        self.victim_ids = victim_token_ids(tokenizer, vocab).to(device)
        all_tokens = torch.arange(vocab, device=device)
        self.known_tokens = all_tokens[self.victim_ids >= 0]  # the student tokens that have a victim token
        self.processor = processor(VICTIM_KEY, device, WATERMARK_NGRAM, WATERMARK_HISTORY)

    def pairs(self, previous: torch.Tensor, following: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """previous, following: (pairs,), pair i is (previous[i], following[i]). Returns (pairs,) the value of every pair, and
        (pairs,) whether both tokens have a victim token (if not, the value is 0)."""
        victim_previous = self.victim_ids[previous]
        victim_following = self.victim_ids[following]
        known = (victim_previous >= 0) & (victim_following >= 0)
        ngrams = torch.stack([victim_previous, victim_following], dim=-1)  # (pairs, 2)
        g_values = self.processor.compute_g_values_from_ngrams(ngrams.unsqueeze(0))  # the library wants (batch, pairs, 2)
        mean_g = g_values.squeeze(0).mean(-1)  # remove that batch of 1, average the 30 g-values of every pair
        return torch.where(known, mean_g - 0.5, 0), known

    def __call__(self, previous: torch.Tensor) -> torch.Tensor:
        """previous: (rows,) the last token of every text in the batch. Returns (rows, vocab) the value of every next token."""
        values = torch.zeros(len(previous), len(self.victim_ids), device=previous.device)
        for row, token in enumerate(previous):  # one row at a time: all rows at once need too much GPU memory
            same_previous = token.expand(len(self.known_tokens))  # u repeated once for every candidate v
            row_values, _ = self.pairs(same_previous, self.known_tokens)
            values[row, self.known_tokens] = row_values  # tokens without a victim token stay 0
        return values


def allowed_pairs(table: EWSTable, pair_set: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Which pairs (u, v) an oracle run may bias:
      "top50": the pairs listed in the EWS local table (for each of its previous tokens u, 50 next tokens v)
      "ditto": the pairs where the DITTO bias is not zero
      "all":   every pair
    Returns two masks, a pair is allowed if either one says so: local (prefixes, 50), which listed pairs of the table; and
    after_any (vocab,), which tokens v are allowed after every u."""
    every_listed = torch.ones_like(table.values, dtype=torch.bool)
    no_token = torch.zeros_like(table.d0, dtype=torch.bool)
    if pair_set == "top50":
        return every_listed, no_token
    if pair_set == "ditto":
        return table.values > 0, table.d0 > 0
    if pair_set == "all":
        return every_listed, ~no_token
    raise ValueError(pair_set)


class OracleBias(transformers.LogitsProcessor):
    """What spoof.py adds to the student's logits in the oracle_<pair set> runs, at every generated token:
    logit(v) += alpha * TrueSignal(u, v) if (u, v) is in the pair set, u = the last token of the text.
    It shows what a perfect table would reach; a real attacker cannot compute it."""

    def __init__(self, signal: TrueSignal, table: EWSTable, alpha: float, pair_set: str):
        """signal: the true values.
        table: ews.pt; only used to decide which pairs are in the pair set.
        alpha: strength of the bias.
        pair_set: "top50", "ditto" or "all" (allowed_pairs)."""
        self.signal, self.alpha = signal, alpha
        device = signal.victim_ids.device
        local, after_any = allowed_pairs(table, pair_set)
        self.local_allowed = table.dense(local).to(device)  # (prefixes + 1, vocab)
        self.after_any_allowed = after_any.to(device)  # (vocab,)
        self.rows = prefix_rows(table.prefixes.to(device), len(table.d0))  # token u -> its row of local_allowed

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Called by transformers at every generated token.

        input_ids: (rows, tokens so far) the texts of the batch, prompt included.
        scores: (rows, vocab) the logits of the next token. Returns them with the bias added."""
        previous = input_ids[:, -1]
        allowed = self.local_allowed[self.rows[previous]] | self.after_any_allowed  # (rows, vocab)
        return scores + self.alpha * (self.signal(previous) * allowed)
