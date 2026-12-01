import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import tpr_at_fpr
from data.observer_data import TokenDataset
from model.mamba_detector import MambaDetector

CFG = dict(split="test",  # the only split with observer output so far
           d=64, n_layers=2, max_len=1024, batch_size=16, lr=1e-3, epochs=5, seed=0)


@torch.no_grad()
def metrics(model, loader, groups):
    """Class accuracy / recall, plus human vs machine from the same softmax: score = log P(machine) - log P(human)."""
    model.eval()
    logits, classes = [], []
    for x, cu_seqlens, g in loader:
        logits.append(model(x.cuda(), cu_seqlens.cuda()).float().cpu())
        classes.append(g)
    log_probs = torch.log_softmax(torch.cat(logits), 1).numpy()
    classes = torch.cat(classes).numpy()
    predicted = log_probs.argmax(1)

    human = groups.index("human")
    is_machine = classes != human
    machine_score = np.logaddexp.reduce(np.delete(log_probs, human, 1), 1) - log_probs[:, human]

    recalls = recall_score(classes, predicted, labels=range(len(groups)), average=None, zero_division=np.nan)
    return dict(acc=accuracy_score(classes, predicted),
                balanced_acc=balanced_accuracy_score(classes, predicted),
                binary_acc=accuracy_score(is_machine, predicted != human),
                auroc=roc_auc_score(is_machine, machine_score),
                tpr_at_1fpr=tpr_at_fpr(is_machine.astype(int), machine_score),
                **{f"recall/{name}": recall for name, recall in zip(groups, recalls)})


def main():
    torch.manual_seed(CFG["seed"])
    data = {p: TokenDataset(CFG["split"], p, CFG["max_len"]).loader(CFG["batch_size"]) for p in ("train", "val", "test")}
    groups = data["train"].dataset.groups
    model = MambaDetector(len(groups), CFG["d"], CFG["n_layers"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"])
    wandb.init(project="llm-origin-observer", name="mamba-detector", config=CFG | {"classes": groups})
    step = 0
    for ep in range(CFG["epochs"]):
        model.train()
        for x, cu, g in data["train"]:
            loss = F.cross_entropy(model(x.cuda(), cu.cuda()), g.cuda())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1
            if step % 20 == 0:
                wandb.log({"train/loss": loss.item()}, step=step)
        for part in ["val"] + ["test"] * (ep == CFG["epochs"] - 1):
            m = metrics(model, data[part], groups)
            wandb.log({f"{part}/{k}": v for k, v in m.items()}, step=step)
            print(part, ep + 1, {k: round(float(v), 4) for k, v in m.items()}, flush=True)
    wandb.finish()


if __name__ == "__main__":
    main()
