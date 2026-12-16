import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import DATA, RESULTS, auroc, tpr_at_fpr
from data.observer_data import TokenDataset, eval_masks
from model.mamba_detector import MambaDetector

CLASSES = ["human", "DeepSeek", "Sol", "Opus"]  # data/model_classification/<class>.* from observer.py
D = 64
N_LAYERS = 2
MAX_LEN = 1024
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 15
SEED = 0
BALANCED = True  # train news texts: every class cut to the smallest class's size, drawn once (seed 0); val/test (mix) are never cut
CONFIG = dict(classes=CLASSES, d=D, n_layers=N_LAYERS, max_len=MAX_LEN, batch_size=BATCH_SIZE,
              lr=LEARNING_RATE, epochs=EPOCHS, seed=SEED, balanced=BALANCED)
MODEL_PATH = DATA / "models" / "mamba_detector.pt"
CONFUSION_MATRIX_PATH = RESULTS / "mamba_detector_confusion_matrix.png"


@torch.no_grad()
def predict(model, loader):
    """(log_probs (n, classes), true class ids (n,)) of every text of the loader."""
    model.eval()
    logits, classes = [], []
    for x, cu_seqlens, g in loader:
        logits.append(model(x.cuda(), cu_seqlens.cuda()).float().cpu())
        classes.append(g)
    return torch.log_softmax(torch.cat(logits), 1).numpy(), torch.cat(classes).numpy()


def metrics(log_probs, classes, groups):
    """Class accuracy / recall, plus human vs machine from the same softmax: score = log P(machine) - log P(human)."""
    predicted = log_probs.argmax(1)

    human = groups.index("human")
    is_machine = classes != human
    machine_score = np.logaddexp.reduce(np.delete(log_probs, human, 1), 1) - log_probs[:, human]

    recalls = recall_score(classes, predicted, labels=range(len(groups)), average=None, zero_division=np.nan)
    aurocs = {}  # same score; a generator's texts vs the human texts only, human = all machine texts vs human (pooled)
    for index, name in enumerate(groups):
        if not (classes == index).any():  # Opus has no texts in the topics set
            continue
        machine = is_machine if index == human else classes == index
        pair = machine | (classes == human)
        aurocs[f"auroc/{name}"] = auroc(machine[pair].astype(int), machine_score[pair])
    generator_aurocs = [value for key, value in aurocs.items() if key != "auroc/human"]
    return dict(acc=accuracy_score(classes, predicted),
                balanced_acc=balanced_accuracy_score(classes, predicted),
                binary_acc=accuracy_score(is_machine, predicted != human),
                auroc_generator_mean=np.mean(generator_aurocs),
                tpr_at_1fpr=tpr_at_fpr(is_machine.astype(int), machine_score),
                **{f"recall/{name}": recall for name, recall in zip(groups, recalls)},
                **aurocs)


def metrics_per_data(log_probs, classes, data, groups):
    """{eval set (eval_masks): its metrics}."""
    masks = eval_masks(data, np.array(groups)[classes])
    return {name: metrics(log_probs[keep], classes[keep], groups) for name, keep in masks.items()}


def main():
    torch.manual_seed(SEED)
    data = {part: TokenDataset(CLASSES, part, MAX_LEN, balanced=BALANCED).loader(BATCH_SIZE)
            for part in ("train", "val", "test")}
    groups = data["train"].dataset.groups
    for part, loader in data.items():
        print(f"{part} texts per class:", np.bincount(loader.dataset.g, minlength=len(groups)).tolist())
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = MambaDetector(len(groups), D, N_LAYERS).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    wandb.init(project="llm-origin-observer", name="mamba-detector", config=CONFIG)
    step = 0
    for ep in range(EPOCHS):
        model.train()
        for x, cu, g in data["train"]:
            loss = F.cross_entropy(model(x.cuda(), cu.cuda()), g.cuda())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1
            if step % 20 == 0:
                wandb.log({"train/loss": loss.item()}, step=step)
        for part in ["val"] + ["test"] * (ep == EPOCHS - 1):
            log_probs, classes = predict(model, data[part])
            for name, m in metrics_per_data(log_probs, classes, data[part].dataset.data, groups).items():
                prefix = part if name == "mix" else f"{part}_{name}"
                wandb.log({f"{prefix}/{k}": v for k, v in m.items()}, step=step)
                print(prefix, ep + 1, {k: round(float(v), 4) for k, v in m.items()}, flush=True)
        torch.save(dict(state_dict=model.state_dict(), config=CONFIG, groups=groups, epoch=ep + 1), MODEL_PATH)
    predicted = log_probs.argmax(1)  # test set after the last epoch
    for name, rows in eval_masks(data["test"].dataset.data, np.array(groups)[classes]).items():
        counts = confusion_matrix(classes[rows], predicted[rows], labels=range(len(groups)))
        print(f"{name} test confusion matrix (rows = true class, columns = predicted):")
        print(pd.DataFrame(counts, index=groups, columns=groups).to_string())
    mix = eval_masks(data["test"].dataset.data, np.array(groups)[classes])["mix"]
    counts = confusion_matrix(classes[mix], predicted[mix], labels=range(len(groups)))
    CONFUSION_MATRIX_PATH.parent.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay(counts, display_labels=groups)
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set(title="Mix test set, last epoch", xlabel="predicted class", ylabel="true class")
    display.figure_.tight_layout()
    display.figure_.savefig(CONFUSION_MATRIX_PATH, dpi=130)
    plt.close(display.figure_)
    wandb.log({"test/confusion_matrix": wandb.plot.confusion_matrix(y_true=classes[mix].tolist(), preds=predicted[mix].tolist(),
                                                                    class_names=groups)}, step=step)
    wandb.finish()


if __name__ == "__main__":
    main()
