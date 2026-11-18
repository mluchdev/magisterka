import torch
from synthid_text import detector_frequentist, logits_processing

TOP_K = 40  # only the top-k candidates are watermarked (and sampled), as in the library's own generate()
PREFILL_CHUNK = 128  # prompts go through the model in pieces: a whole batch of long prompts at once needs too much GPU memory


def processor(key: int, device: torch.device):
    """Library SynthID watermark with its default settings (ngram_len 5, depth 30) and our key."""
    return logits_processing.SynthIDLogitsProcessor(ngram_len=5, depth=30, key=key, device=device)


class NoWatermark:
    """Stand-in for processor() in generate(): leaves the scores unchanged, so the row is sampled without a watermark."""

    def watermark_candidates(self, input_ids, candidate_scores, candidate_indices):
        return candidate_scores


@torch.no_grad()
def generate(model, prompt_ids, attention_mask, watermarks, temperatures, n_tokens: int, eos_token_id: int) -> list[torch.LongTensor]:
    """Sample up to n_tokens per row from any Hugging Face causal LM (prompts left-padded, attention_mask 0 on the pads).
    Row i uses watermarks[i] (processor(key) or NoWatermark()) at temperatures[i]; returns each row's new tokens up to its EOS."""
    device = prompt_ids.device
    temperatures = torch.tensor(temperatures, device=device)[:, None]
    cache = None
    for start in range(0, prompt_ids.shape[1], PREFILL_CHUNK):
        output = model(prompt_ids[:, start:start + PREFILL_CHUNK], attention_mask=attention_mask[:, :start + PREFILL_CHUNK],
                       past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
    new_ids, steps = prompt_ids, []
    finished = torch.zeros(len(watermarks), dtype=torch.bool, device=device)
    for step in range(n_tokens):
        if step > 0:
            output = model(new_ids, attention_mask=attention_mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
        candidates = (output.logits[:, -1].float() / temperatures).log_softmax(-1).topk(TOP_K)
        # the library processor only reads the newest token of each call (the prompt is not its context)
        scores = torch.cat([watermark.watermark_candidates(new_ids[row:row + 1], candidates.values[row:row + 1], candidates.indices[row:row + 1])
                            for row, watermark in enumerate(watermarks)])
        new_ids = candidates.indices.gather(1, torch.multinomial(scores.softmax(-1), 1))
        attention_mask = torch.cat([attention_mask, torch.ones_like(new_ids)], 1)
        steps.append(new_ids)
        finished |= new_ids[:, 0] == eos_token_id
        if finished.all():
            break
    generated = torch.cat(steps, 1)
    return [row[:(row == eos_token_id).nonzero()[0, 0]] if (row == eos_token_id).any() else row for row in generated]


def p_values(token_ids: torch.LongTensor, key: int) -> list[float]:
    """Library frequentist detector: p-value per row of ids (small = watermarked with key)."""
    # eos -1: no position is treated as end of text (rows are already cut before their EOS).
    detector = detector_frequentist.FrequentistDetector(processor(key, token_ids.device), eos_token_id=-1)
    return detector.p_value(token_ids).tolist()
