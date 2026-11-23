import csv
import math
import random
import shutil
import signal
import sys
import time
from pathlib import Path
from statistics import mean

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.spoof_data import STUDENT, STUDENT_DIR, read_victim, training_texts
from data_generation.watermarked_texts import USER

CUTOFF = 1024  # tokens per example (prompt + article + end token); longer ones are cut
EPOCHS = 3
# one example per forward pass (no padding), gradients summed over EXAMPLES_PER_STEP. Measured on 1024-token examples: 3740
# tokens/s, peak 5.76 GiB; 2 examples per pass + gradient checkpointing 2200 tokens/s; 4 run out of memory in the fp32 logits
EXAMPLES_PER_STEP = 16
LEARNING_RATE = 1e-5  # DITTO repo (LLaMA-Factory, cosine schedule)
WARMUP = 0.1  # share of all steps with a linear warm-up (DITTO repo: warmup_ratio 0.1)
LORA = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
VAL_SHARE = 0.02  # training texts kept out for the validation loss
CHECKPOINT_STEPS = 100  # optimizer steps between checkpoints (and validation losses)
SEED = 0


def examples(tokenizer) -> list[tuple[list[int], int]]:
    """(token ids, prompt length) per training text: the Qwen chat prompt with the OTB news prompt, then Nemotron's article and <|im_end|>, as the chat template writes an assistant turn; cut at CUTOFF."""
    pairs = []
    for row in training_texts(read_victim(["prompt_id", "title", "category", "date", "text", "held_out", "finish_reason"])).itertuples():
        chat = [{"role": "user", "content": USER.format(title=row.title, category=row.category, date=row.date)}]
        prompt = tokenizer.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False, return_dict=True)["input_ids"]
        article = tokenizer(row.text, add_special_tokens=False).input_ids + [tokenizer.convert_tokens_to_ids("<|im_end|>")]
        pairs.append(((prompt + article)[:CUTOFF], len(prompt)))
    return pairs


def loss_of(model, example: tuple[list[int], int]) -> torch.Tensor:
    ids, prompt_length = example
    input_ids = torch.tensor([ids], device="cuda")
    return model(input_ids=input_ids, labels=input_ids.clone().index_fill_(1, torch.arange(prompt_length, device="cuda"), -100)).loss


@torch.no_grad()
def validation_loss(model, val: list) -> float:
    model.eval()
    weights = [len(ids) - prompt_length for ids, prompt_length in val]  # predicted tokens per example
    total = sum(loss_of(model, example).item() * weight for example, weight in zip(val, weights))
    model.train()
    return total / sum(weights)


def train_step(model, optimizer, schedule, batch: list) -> float:
    losses = []
    for example in batch:
        loss = loss_of(model, example)
        (loss / len(batch)).backward()
        losses.append(loss.item())
    optimizer.step()
    schedule.step()
    optimizer.zero_grad()
    return mean(losses)


def load_training(total_steps: int):
    base = transformers.AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16, device_map="cuda")
    checkpoints = sorted(path.parent for path in STUDENT_DIR.glob("checkpoint_*/state.pt"))  # state.pt is written last
    model = PeftModel.from_pretrained(base, checkpoints[-1], is_trainable=True) if checkpoints else get_peft_model(base, LORA)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
    schedule = transformers.get_cosine_schedule_with_warmup(optimizer, round(WARMUP * total_steps), total_steps)
    if checkpoints:
        state = torch.load(checkpoints[-1] / "state.pt")
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
    return model, optimizer, schedule


def save_checkpoint(model, optimizer, schedule):
    folder = STUDENT_DIR / f"checkpoint_{schedule.last_epoch:05d}"
    model.save_pretrained(folder)
    torch.save({"optimizer": optimizer.state_dict(), "schedule": schedule.state_dict()}, folder / "state.tmp")
    (folder / "state.tmp").rename(folder / "state.pt")
    for old in STUDENT_DIR.glob("checkpoint_*"):
        if old != folder:
            shutil.rmtree(old)


def main():
    """LoRA SFT of STUDENT on the victim texts -> STUDENT_DIR/epoch_<k>/ after every epoch, train_log.csv; resumes from the
    newest STUDENT_DIR/checkpoint_<step>/ (saved every CHECKPOINT_STEPS steps, at the end of every epoch and on Ctrl+C)."""
    torch.manual_seed(SEED)
    data = examples(transformers.AutoTokenizer.from_pretrained(STUDENT))
    data = random.Random(SEED).sample(data, len(data))
    n_val = round(VAL_SHARE * len(data))
    val, train = data[:n_val], data[n_val:]
    orders = [random.Random(SEED + epoch).sample(train, len(train)) for epoch in range(EPOCHS)]  # fixed, so a resume sees the same batches
    steps_per_epoch = math.ceil(len(train) / EXAMPLES_PER_STEP)
    total_steps = EPOCHS * steps_per_epoch
    model, optimizer, schedule = load_training(total_steps)
    print(f"{len(train)} training texts, {len(val)} validation, {total_steps} steps, starting at step {schedule.last_epoch}", flush=True)
    STUDENT_DIR.mkdir(parents=True, exist_ok=True)
    model.train()
    with open(STUDENT_DIR / "train_log.csv", "a", newline="", buffering=1) as file:  # line-buffered: a crash loses no logged line
        log = csv.writer(file)
        if file.tell() == 0:
            log.writerow(["epoch", "step", "train_loss", "val_loss", "tokens_per_s", "lr"])
        losses, n_tokens, started = [], 0, time.monotonic()
        try:
            for step in range(schedule.last_epoch, total_steps):
                epoch, index = divmod(step, steps_per_epoch)
                batch = orders[epoch][index * EXAMPLES_PER_STEP:(index + 1) * EXAMPLES_PER_STEP]
                losses.append(train_step(model, optimizer, schedule, batch))
                n_tokens += sum(len(ids) for ids, _ in batch)
                epoch_end = (step + 1) % steps_per_epoch == 0
                if (step + 1) % CHECKPOINT_STEPS == 0 or epoch_end:
                    val_loss, speed = validation_loss(model, val), n_tokens / (time.monotonic() - started)
                    log.writerow([epoch, step + 1, mean(losses), val_loss, round(speed), schedule.get_last_lr()[0]]) # not needed actually. Leave it for now
                    print(f"epoch {epoch} step {step + 1}/{total_steps}: train loss {mean(losses):.4f}, val loss {val_loss:.4f}, "
                          f"{speed:.0f} tokens/s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
                    save_checkpoint(model, optimizer, schedule)
                    losses, n_tokens, started = [], 0, time.monotonic()
                if epoch_end:
                    model.save_pretrained(STUDENT_DIR / f"epoch_{epoch + 1}")
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, signal.SIG_IGN)  # uv forwards Ctrl+C once more: a second one must not cut the save short
            save_checkpoint(model, optimizer, schedule)  # the half-done step's gradients are dropped: a resume redoes that step
            print(f"Ctrl+C: checkpoint saved after step {schedule.last_epoch}", flush=True)


if __name__ == "__main__":
    main()
