import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
from collections import Counter
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.spoof_data import EWS_COUNTS, STUDENT
from spoofing.ews import CONTEXT, VictimTokens, bias, build_table, mean_probabilities, prefix_rows, read_victim_tokens


def next_token_counts(data: VictimTokens, vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """How often each token really follows a context, over the same contexts the model is fed (the first CONTEXT tokens of
    every response): (vocab,) over all contexts, and (prefixes, vocab) per last token of the context."""
    pair_counts = Counter()
    for tokens in data.responses:
        pair_counts.update(zip(tokens[:CONTEXT], tokens[1:CONTEXT + 1]))  # (previous token, next token)
    previous = torch.tensor([previous for previous, following in pair_counts])
    following = torch.tensor([following for previous, following in pair_counts])
    counts = torch.tensor(list(pair_counts.values()), dtype=torch.float32)

    total = torch.zeros(vocab).index_add_(0, following, counts)
    rows = prefix_rows(torch.tensor(data.prefixes), vocab)[previous]
    per_prefix = torch.zeros(len(data.prefixes) + 1, vocab)
    per_prefix.index_put_((rows, following), counts, accumulate=True)
    return total, per_prefix[:-1]


def main():
    """The EWS without a trained student: the same formula, constants and prefixes as extract.py, but "after" is how often the
    token really follows in the victim's texts instead of M_S's mean probability. "before" stays M_O's mean probability."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(STUDENT)
    data = read_victim_tokens(tokenizer)
    model = transformers.AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32, device_map="cuda").eval()
    total_before, mean_before = mean_probabilities(model, data)
    total_before = total_before.cpu()

    total_counts, prefix_counts = next_token_counts(data, model.config.vocab_size)
    share_after = prefix_counts / prefix_counts.sum(1, keepdim=True).clamp(min=1)  # a prefix seen only at a text's end has no next token
    # the counts are scaled to the same total as the probability sums (a text's last context has no next token)
    d0 = bias(total_counts * (total_before.sum() / total_counts.sum()), total_before)

    build_table(data, d0, share_after, mean_before).save(EWS_COUNTS)
    print(f"{len(data.contexts)} responses, {int(total_counts.sum())} counted pairs; {len(data.prefixes)} prefixes; global bias on "
          f"{(d0 > 0).sum()} tokens", flush=True)


if __name__ == "__main__":
    main()
