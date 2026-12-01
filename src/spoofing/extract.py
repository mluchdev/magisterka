import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from spoofing.ews import MIN_FREQUENCY, bias, build_table, context_counts, mean_probabilities, read_victim_tokens
from spoofing.commons import STUDENT
from spoofing.student import load_student

EWS = DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/ews.pt"


def main():
    """DITTO's EWS: how much more probable each token is under the trained student M_S than under the original M_O, over the
    contexts of the victim's texts -> EWS."""
    data = read_victim_tokens(transformers.AutoTokenizer.from_pretrained(STUDENT))
    model = load_student(torch.float32)
    with model.disable_adapter():
        total_before, mean_before = mean_probabilities(model, data)
    total_after, mean_after = mean_probabilities(model, data)

    d0 = bias(total_after, total_before).cpu()
    EWS.parent.mkdir(parents=True, exist_ok=True)
    build_table(data, d0, mean_after, mean_before).save(EWS)
    seen = context_counts(data)
    print(f"{len(data.contexts)} responses; {len(data.prefixes)} prefixes above {MIN_FREQUENCY}; global bias on "
          f"{(total_after > total_before).sum()} tokens; prefixes seen {seen.min()}..{seen.max()} times in the contexts", flush=True)


if __name__ == "__main__":
    main()
