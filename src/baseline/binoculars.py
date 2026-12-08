from functools import cache

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Hans et al. 2024 use falcon-7b / falcon-7b-instruct (~28 GB in bf16)
OBSERVER = "Qwen/Qwen2.5-1.5B"
PERFORMER = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_TOKENS = 1024
LOGIT_CHUNK = 256  # positions per logits block: full (length x 151936) logits of both models do not fit next to the weights


@cache
def _load():
    tokenizer = AutoTokenizer.from_pretrained(OBSERVER, padding_side="right")
    assert tokenizer.vocab == AutoTokenizer.from_pretrained(PERFORMER).vocab, "observer and performer tokenizers differ"
    load = lambda name: AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
    return tokenizer, load(OBSERVER), load(PERFORMER)


def cross_entropies(observer, performer, encoding):
    """Per position (batch, length): the performer's cross-entropy against the actual next token (last position: against
    token 0, masked later) and against the observer's next-token distribution. Logits are made LOGIT_CHUNK positions at a time."""
    observer_hidden = observer.model(**encoding).last_hidden_state
    performer_hidden = performer.model(**encoding).last_hidden_state
    next_ids = F.pad(encoding.input_ids[:, 1:], (0, 1))
    to_next, to_observer = [], []
    for start in range(0, next_ids.shape[1], LOGIT_CHUNK):
        observer_probs = observer.lm_head(observer_hidden[:, start:start + LOGIT_CHUNK]).softmax(-1).transpose(1, 2)
        performer_logits = performer.lm_head(performer_hidden[:, start:start + LOGIT_CHUNK]).transpose(1, 2)
        to_next.append(F.cross_entropy(performer_logits, next_ids[:, start:start + LOGIT_CHUNK], reduction="none"))
        to_observer.append(F.cross_entropy(performer_logits, observer_probs, reduction="none"))
    return torch.cat(to_next, 1).float(), torch.cat(to_observer, 1).float()


@torch.inference_mode()
def binoculars_scores(texts):
    """Binoculars score per text = log-perplexity (performer) / cross-perplexity (observer, performer); lower = machine.
    Means in float32 (a bf16 mean has ~1% resolution); like the original, the cross-perplexity averages over every non-pad
    position, including the last one (whose next token is not in the text)."""
    tokenizer, observer, performer = _load()
    encoding = tokenizer(list(texts), return_tensors="pt", padding="longest", truncation=True, max_length=MAX_TOKENS,
                         return_token_type_ids=False).to("cuda")
    to_next, to_observer = cross_entropies(observer, performer, encoding)
    next_mask = encoding.attention_mask[:, 1:]
    log_perplexity = (to_next[:, :-1] * next_mask).sum(1) / next_mask.sum(1)
    position_mask = encoding.input_ids != tokenizer.pad_token_id
    cross_perplexity = (to_observer * position_mask).sum(1) / position_mask.sum(1)
    return (log_perplexity / cross_perplexity).tolist()
