from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy import stats
from synthid_text import detector_frequentist, hashing_function, logits_processing
from transformers import DynamicCache

TOP_K = 40  # only the top-k candidates are watermarked (and sampled), as in the library's own generate()
PREFILL_CHUNK = 128  # prompts go through the model in pieces: a long prompt at once needs too much GPU memory
NGRAM_LEN, DEPTH = 5, 30  # library defaults: a token's g-values depend on it and the 4 tokens before
HISTORY = 1024  # library default context_history_size: a context seen among the last 1024 is neither watermarked nor scored; 0 = no such check


def processor(key: int, device: torch.device, ngram_len: int = NGRAM_LEN, history: int = HISTORY):
    return logits_processing.SynthIDLogitsProcessor(ngram_len=ngram_len, depth=DEPTH, key=key, device=device, context_history_size=history)


def key_seed(key: int, device: torch.device) -> torch.Tensor:
    """The library's Threefry seed (2,) of a key, as SynthIDLogitsProcessor computes it."""
    return hashing_function.threefry_seed(torch.tensor(key, device=device, dtype=torch.int64))


@dataclass
class Job:
    """One text to generate: pair id (for the caller), chat prompt ids, key, temperature, watermark on/off."""
    pair: int
    watermarked: bool
    prompt_ids: list[int]
    key: int
    temperature: float


class BatchWatermark:
    """One library processor for a batch whose rows have their own keys and start at different steps (continuous batching).
    One library call per step for all rows instead of one per row; per row it gives exactly what processor(key) would."""

    def __init__(self, keys: list[int], device: torch.device, ngram_len: int, history: int):
        self.processor = logits_processing.SynthIDLogitsProcessor(ngram_len=ngram_len, depth=DEPTH, device=device,
                                                                  context_history_size=history, skip_first_ngram_calls=False)
        # base_key (rows, 2) the library's base_key.expand(rows, 2) then gives every row its own key
        self.processor.base_key = torch.stack([key_seed(key, device) for key in keys])
        self.processor.state = self.processor._init_state(len(keys))  # created now, so every call appends the newest token

    def reset_row(self, row: int, key: int):
        """Row `row` starts a new text with `key`: empty context and history, as in a fresh processor."""
        self.processor.base_key[row] = key_seed(key, self.processor.device)
        self.processor.state.context[row] = 0
        self.processor.state.context_history[row] = 0

    def keep(self, rows: list[int]):
        """Drop every row except `rows`."""
        state = self.processor.state
        self.processor.base_key, state.context, state.context_history = (
            self.processor.base_key[rows], state.context[rows], state.context_history[rows]
        )

    def __call__(self, input_ids, scores, indices, steps: torch.LongTensor, watermarked: torch.BoolTensor) -> torch.FloatTensor:
        """Candidate scores, watermarked for watermarked rows from their ngram_len-th token on (steps = tokens each row already has)."""
        watermarked_scores = self.processor.watermark_candidates(input_ids, scores, indices)
        warming = steps < self.processor.ngram_len - 1  # the library neither watermarks nor records a context before that token
        self.processor.state.context_history[warming] = 0
        return torch.where((watermarked & ~warming)[:, None], watermarked_scores, scores)


def prefill(model, prompt_ids: list[int]) -> DynamicCache:
    """Cache of one prompt (batch of 1, no padding)."""
    ids = torch.tensor([prompt_ids], device=model.device)
    cache = DynamicCache(config=model.config)
    for start in range(0, len(prompt_ids), PREFILL_CHUNK):
        model(ids[:, start:start + PREFILL_CHUNK], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache


@dataclass
class Batch:
    """The running batch of continuous batching: cache, attention mask (rows, T), and which layers are attention / Mamba."""
    cache: DynamicCache
    mask: torch.LongTensor
    attention: list[int]
    mamba: list[int]

    def put_row(self, row: int, solo: DynamicCache):
        """Copy a one-prompt cache into `row`, right-aligned; the columns before it are padding (mask 0)."""
        length, width = solo.layers[self.attention[0]].keys.shape[2], self.mask.shape[1]
        if length > width:  # the new prompt is longer than every running row: widen the batch on the left
            for layer in [self.cache.layers[i] for i in self.attention]:
                layer.keys, layer.values = F.pad(layer.keys, (0, 0, length - width, 0)), F.pad(layer.values, (0, 0, length - width, 0))
            self.mask, width = F.pad(self.mask, (length - width, 0)), length
        for i in self.attention:
            layer, new = self.cache.layers[i], solo.layers[i]
            layer.keys[row], layer.values[row] = 0, 0
            layer.keys[row, :, width - length:], layer.values[row, :, width - length:] = new.keys[0], new.values[0]
        for i in self.mamba:
            layer, new = self.cache.layers[i], solo.layers[i]
            layer.conv_states[0][row], layer.recurrent_states[0][row] = new.conv_states[0][0], new.recurrent_states[0][0]
        self.mask[row] = 0
        self.mask[row, width - length:] = 1

    def add_row(self, solo: DynamicCache):
        """Append a new row holding a one-prompt cache."""
        for layer in [self.cache.layers[i] for i in self.attention]:
            layer.keys, layer.values = torch.cat([layer.keys, layer.keys[:1] * 0]), torch.cat([layer.values, layer.values[:1] * 0])
        for layer in [self.cache.layers[i] for i in self.mamba]:
            layer.conv_states[0] = torch.cat([layer.conv_states[0], layer.conv_states[0][:1] * 0])
            layer.recurrent_states[0] = torch.cat([layer.recurrent_states[0], layer.recurrent_states[0][:1] * 0])
        self.mask = torch.cat([self.mask, self.mask[:1] * 0])
        self.put_row(len(self.mask) - 1, solo)

    def keep(self, rows: list[int]):
        """Drop every row except `rows` (layer by layer, so only one layer is ever copied twice in memory)."""
        self.cache.reorder_cache(torch.tensor(rows, device=self.mask.device))
        self.mask = self.mask[rows]

    def trim(self):
        """Cut the leading columns that are padding in every row (a replaced row's old tokens), so T stays short."""
        first = int(self.mask.any(0).nonzero()[0, 0])
        for layer in [self.cache.layers[i] for i in self.attention]:
            layer.keys, layer.values = layer.keys[:, :, first:], layer.values[:, :, first:]
        self.mask = self.mask[:, first:]


@torch.no_grad()
def generate(model, jobs: list[Job], n_tokens: int, eos_token_id: int, batch_rows: int,
             ngram_len: int = NGRAM_LEN, history: int = HISTORY) -> Iterator[tuple[Job, list[int]]]:
    """Sample every job with continuous batching (up to batch_rows rows at once; a finished row's slot takes the next job)
    from a Nemotron-H causal LM. Per step and row: logits / temperature -> log-softmax -> top-40 -> watermark (if the job is
    watermarked) -> sample. Yields (job, its new tokens before EOS, at most n_tokens) in the order the rows finish."""
    device = model.device
    types = model.config.layers_block_type
    waiting = deque(jobs)
    active = [waiting.popleft() for _ in range(min(batch_rows, len(waiting)))]
    # A row's cache holds its prompt without the last token: that token is the row's first input of the batched step.
    first = prefill(model, active[0].prompt_ids[:-1])
    batch = Batch(first, torch.ones(1, len(active[0].prompt_ids) - 1, dtype=torch.long, device=device),
                  [i for i, kind in enumerate(types) if kind == "full_attention"], [i for i, kind in enumerate(types) if kind == "linear_attention"])
    for job in active[1:]:
        batch.add_row(prefill(model, job.prompt_ids[:-1]))
    watermark = BatchWatermark([job.key for job in active], device, ngram_len, history)
    inputs, generated = [job.prompt_ids[-1] for job in active], [[] for _ in active]
    while active:
        batch.mask = torch.cat([batch.mask, torch.ones(len(active), 1, dtype=torch.long, device=device)], 1)
        input_ids = torch.tensor(inputs, device=device)[:, None]
        logits = model(input_ids, attention_mask=batch.mask, past_key_values=batch.cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        temperatures = torch.tensor([job.temperature for job in active], device=device)[:, None]
        candidates = (logits.float() / temperatures).log_softmax(-1).topk(TOP_K)
        scores = watermark(input_ids, candidates.values, candidates.indices, torch.tensor([len(tokens) for tokens in generated], device=device),
                           torch.tensor([job.watermarked for job in active], device=device))
        inputs = candidates.indices.gather(1, torch.multinomial(scores.softmax(-1), 1))[:, 0].tolist()
        finished = []
        for row, token in enumerate(inputs):
            if token != eos_token_id:
                generated[row].append(token)
            if token == eos_token_id or len(generated[row]) == n_tokens:
                finished.append(row)
        for row in finished:
            yield active[row], generated[row]
        refilled, dropped = finished[:len(waiting)], finished[len(waiting):]  # a finished slot takes a new job while jobs are left
        for row in refilled:
            job = waiting.popleft()
            batch.put_row(row, prefill(model, job.prompt_ids[:-1]))
            watermark.reset_row(row, job.key)
            active[row], generated[row], inputs[row] = job, [], job.prompt_ids[-1]
        if dropped:
            rows = [row for row in range(len(active)) if row not in dropped]
            batch.keep(rows)
            watermark.keep(rows)
            active, generated, inputs = [active[row] for row in rows], [generated[row] for row in rows], [inputs[row] for row in rows]
        if finished and active:
            batch.trim()



def p_values(token_ids: torch.LongTensor, key: int, ngram_len: int = NGRAM_LEN, history: int = HISTORY) -> list[float]:
    """Library frequentist detector: p-value per row of ids (small = watermarked with key)."""
    # eos -1: no position is treated as end of text (rows are already cut before their EOS).
    detector = detector_frequentist.FrequentistDetector(processor(key, token_ids.device, ngram_len, history), eos_token_id=-1)
    return detector.p_value(token_ids).tolist()


def prefix_p_values(token_ids: list[int], key: int, lengths: list[int], device: torch.device, ngram_len: int = NGRAM_LEN) -> list[float]:
    """Frequentist p-value (the library detector's binomial test) of the first n tokens for every n in lengths, from ONE g-value
    computation of the whole text: a position's g-values and mask depend only on it and the tokens before it."""
    g_values, mask = processor(key, device, ngram_len).compute_g_values_and_mask(torch.tensor([token_ids], device=device), eos_token_id=-1)
    ones = (g_values[0] * mask[0, :, None]).sum(-1).cumsum(0).cpu().numpy()  # g-value ones up to positions ngram_len-1 ... n-1
    trials = mask[0].cumsum(0).cpu().numpy() * g_values.shape[-1]
    last = [n - ngram_len for n in lengths]  # g-value index of token n-1, the last one inside the first n tokens
    return stats.binom.sf(ones[last] - 1, trials[last], 0.5).tolist()
