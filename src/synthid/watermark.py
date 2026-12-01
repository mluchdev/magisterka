from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from scipy import stats
from synthid_text import detector_frequentist, hashing_function, logits_processing
from transformers import DynamicCache

TOP_K = 40  # only the top-k candidates are watermarked (and sampled), as in the library's own generate()
PREFILL_CHUNK = 128  # prompts go through the model in pieces: a long prompt at once needs too much GPU memory
NGRAM_LEN, DEPTH = 5, 30  # library defaults: a token's g-values depend on it and the 4 tokens before
HISTORY = 1024  # library default context_history_size: a context seen among the last 1024 is neither watermarked nor scored; 0 = no such check


def processor(key: int, device: torch.device, ngram_len: int = NGRAM_LEN, history: int = HISTORY, skip_first_ngram_calls: bool = True):
    return logits_processing.SynthIDLogitsProcessor(ngram_len=ngram_len, depth=DEPTH, key=key, device=device, context_history_size=history,
                                                    skip_first_ngram_calls=skip_first_ngram_calls)


@dataclass
class Job:
    """One text to generate: pair id (for the caller), chat prompt ids, key, temperature, watermark on/off."""
    pair: int
    watermarked: bool
    prompt_ids: list[int]
    key: int
    temperature: float


# ---- Generation. The library's own generate() only exists for GPT-2/Gemma, and transformers' generate(logits_processor=...)
# would watermark BEFORE temperature and top-k, so the sampling loop is written here: per step and row
# logits / temperature -> log-softmax -> top-40 -> library watermark -> sample.
# Speed comes from continuous batching: up to batch_rows texts run at once, and when one ends the next job takes its row
# right away. That needs a watermark whose rows can restart with a new key (Watermark) and a model cache whose rows can be
# replaced by a new prompt (Batch).


class Watermark:
    """The library processor for a batch whose rows have their own keys and start at different steps, in ONE library call
    per step (one call per row would cost ~4 ms x rows). Per row it gives exactly what a fresh processor(key) would."""

    def __init__(self, rows: int, device: torch.device, ngram_len: int, history: int):
        self.processor = processor(0, device, ngram_len, history, skip_first_ngram_calls=False)  # key 0: replaced per row in start_row
        # the library hashes with base_key.expand(rows, 2), so a (rows, 2) base_key gives every row its own key
        self.processor.base_key = torch.zeros(rows, 2, dtype=torch.int64, device=device)
        self.processor.state = logits_processing.SynthIDState(rows, ngram_len, history, device)
        self.steps = torch.zeros(rows, dtype=torch.long, device=device)  # tokens each row's text already has
        self.watermarked = torch.zeros(rows, dtype=torch.bool, device=device)

    def start_row(self, row: int, key: int, watermarked: bool):
        """Row `row` begins a new text: its key, empty context and history, as in a fresh processor."""
        self.processor.base_key[row] = hashing_function.threefry_seed(torch.tensor(key, device=self.steps.device))
        self.processor.state.context[row] = 0
        self.processor.state.context_history[row] = 0
        self.steps[row] = 0
        self.watermarked[row] = watermarked

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, indices: torch.LongTensor) -> torch.FloatTensor:
        """Candidate scores (rows, TOP_K), watermarked for watermarked rows from their ngram_len-th token on."""
        watermarked_scores = self.processor.watermark_candidates(input_ids, scores, indices)
        # a fresh processor skips its first ngram_len - 1 calls (no watermark, nothing recorded); the library can only do that
        # for the whole batch, so it is done here per row: keep the plain scores and forget the context it just recorded
        too_short = self.steps < self.processor.ngram_len - 1
        self.processor.state.context_history.mul_(~too_short[:, None])
        self.steps += 1
        return torch.where((self.watermarked & ~too_short)[:, None], watermarked_scores, scores)


def prefill(model, prompt_ids: list[int]) -> DynamicCache:
    """Cache of one prompt (batch of 1, no padding)."""
    ids = torch.tensor([prompt_ids], device=model.device)
    cache = DynamicCache(config=model.config)
    for start in range(0, len(prompt_ids), PREFILL_CHUNK):
        model(ids[:, start:start + PREFILL_CHUNK], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache


@dataclass
class Batch:
    """The model's memory of every row plus the attention mask (rows, T). Nemotron-H has two kinds of layers:
    attention layers keep keys and values per token, (rows, heads, T, dim): every row is right-aligned and the columns before
    its tokens are padding (mask 0); Mamba layers keep one fixed-size state per row, which a new prompt simply overwrites."""
    cache: DynamicCache
    mask: torch.LongTensor
    attention: list[int]  # numbers of the attention layers
    mamba: list[int]  # numbers of the Mamba layers

    @classmethod
    def start(cls, model, rows: int, first: DynamicCache) -> "Batch":
        """A batch of `rows` copies of the one-prompt cache `first`; put_row then gives every row its own prompt."""
        kinds = model.config.layers_block_type
        attention = [i for i, kind in enumerate(kinds) if kind == "full_attention"]
        mamba = [i for i, kind in enumerate(kinds) if kind == "linear_attention"]
        first.reorder_cache(torch.zeros(rows, dtype=torch.long, device=model.device))
        length = first.layers[attention[0]].keys.shape[2]
        return cls(first, torch.ones(rows, length, dtype=torch.long, device=model.device), attention, mamba)

    def put_row(self, row: int, solo: DynamicCache):
        """Replace row `row` by the one-prompt cache `solo`, right-aligned; the row's old tokens become padding."""
        length, width = solo.layers[self.attention[0]].keys.shape[2], self.mask.shape[1]
        if length > width:  # the new prompt is longer than the batch: widen it on the left
            for i in self.attention:
                layer = self.cache.layers[i]
                layer.keys, layer.values = F.pad(layer.keys, (0, 0, length - width, 0)), F.pad(layer.values, (0, 0, length - width, 0))
            self.mask, width = F.pad(self.mask, (length - width, 0)), length
        for i in self.attention:
            layer, new = self.cache.layers[i], solo.layers[i]
            layer.keys[row, :, width - length:], layer.values[row, :, width - length:] = new.keys[0], new.values[0]
        for i in self.mamba:
            layer, new = self.cache.layers[i], solo.layers[i]
            layer.conv_states[0][row], layer.recurrent_states[0][row] = new.conv_states[0][0], new.recurrent_states[0][0]
        self.mask[row] = 0
        self.mask[row, width - length:] = 1

    def clear_row(self, row: int):
        """Turn the row's tokens into padding: a finished row with no job left runs idle until the batch ends, and trim can
        then cut its old columns."""
        self.mask[row] = 0

    def step(self, model, input_ids: torch.LongTensor) -> torch.FloatTensor:
        """One new token per row (rows, 1) -> next-token logits (rows, vocab)."""
        self.mask = torch.cat([self.mask, torch.ones(len(self.mask), 1, dtype=torch.long, device=self.mask.device)], 1)
        return model(input_ids, attention_mask=self.mask, past_key_values=self.cache, use_cache=True, logits_to_keep=1).logits[:, -1]

    def trim(self):
        """Cut the leading columns that are padding in every row, so T stays short."""
        first = int(self.mask.any(0).nonzero()[0, 0])
        for i in self.attention:
            layer = self.cache.layers[i]
            layer.keys, layer.values = layer.keys[:, :, first:], layer.values[:, :, first:]
        self.mask = self.mask[:, first:]


@dataclass
class Row:
    job: Job
    tokens: list[int] = field(default_factory=list)  # generated so far
    done: bool = False  # finished and no job was left to take its place


@torch.no_grad()
def generate(model, jobs: list[Job], n_tokens: int, eos_token_id: int, batch_rows: int,
             ngram_len: int = NGRAM_LEN, history: int = HISTORY) -> Iterator[tuple[Job, list[int]]]:
    """Sample every job from a Nemotron-H causal LM with continuous batching. Yields (job, its new tokens before EOS, at most
    n_tokens) in the order the texts finish."""
    device = model.device
    waiting = deque(jobs)
    n_rows = min(batch_rows, len(jobs))
    # A row's cache holds its prompt without the last token: that token is the row's first input of the batched step.
    batch = Batch.start(model, n_rows, prefill(model, jobs[0].prompt_ids[:-1]))
    watermark = Watermark(n_rows, device, ngram_len, history)
    temperatures = torch.ones(n_rows, 1, device=device)

    def start_job(index: int, job: Job) -> Row:
        batch.put_row(index, prefill(model, job.prompt_ids[:-1]))
        watermark.start_row(index, job.key, job.watermarked)
        temperatures[index] = job.temperature
        return Row(job)

    rows = [start_job(index, waiting.popleft()) for index in range(n_rows)]
    inputs = [row.job.prompt_ids[-1] for row in rows]
    while True:
        input_ids = torch.tensor(inputs, device=device)[:, None]
        logits = batch.step(model, input_ids)
        candidates = (logits.float() / temperatures).log_softmax(-1).topk(TOP_K)
        scores = watermark(input_ids, candidates.values, candidates.indices)
        inputs = candidates.indices.gather(1, torch.multinomial(scores.softmax(-1), 1))[:, 0].tolist()
        any_finished = False
        for index, (row, token) in enumerate(zip(rows, inputs)):
            if row.done:
                continue
            if token != eos_token_id:
                row.tokens.append(token)
            if token == eos_token_id or len(row.tokens) == n_tokens:
                yield row.job, row.tokens
                any_finished = True
                if waiting:
                    rows[index] = start_job(index, waiting.popleft())
                    inputs[index] = rows[index].job.prompt_ids[-1]
                else:
                    row.done = True
                    batch.clear_row(index)
        if all(row.done for row in rows):
            return
        if any_finished:
            batch.trim()


# ---- Detection


def p_values(token_ids: torch.LongTensor, key: int, ngram_len: int = NGRAM_LEN, history: int = HISTORY) -> list[float]:
    """Library frequentist detector: p-value per row of ids (small = watermarked with key)."""
    # eos -1: no position is treated as end of text (rows are already cut before their EOS).
    detector = detector_frequentist.FrequentistDetector(processor(key, token_ids.device, ngram_len, history), eos_token_id=-1)
    return detector.p_value(token_ids).tolist()


def prefix_p_values(token_ids: list[int], key: int, lengths: list[int], device: torch.device, ngram_len: int = NGRAM_LEN,
                    history: int = HISTORY) -> list[float]:
    """Frequentist p-value (the library detector's binomial test) of the first n tokens for every n in lengths, from ONE g-value
    computation of the whole text: a position's g-values and mask depend only on it and the tokens before it."""
    g_values, mask = processor(key, device, ngram_len, history).compute_g_values_and_mask(torch.tensor([token_ids], device=device), eos_token_id=-1)
    ones = (g_values[0] * mask[0, :, None]).sum(-1).cumsum(0).cpu().numpy()  # g-value ones up to positions ngram_len-1 ... n-1
    trials = mask[0].cumsum(0).cpu().numpy() * g_values.shape[-1]
    last = [n - ngram_len for n in lengths]  # g-value index of token n-1, the last one inside the first n tokens
    return stats.binom.sf(ones[last] - 1, trials[last], 0.5).tolist()
