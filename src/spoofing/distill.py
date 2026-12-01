import math
import random
import shutil
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from spoofing.commons import END_OF_TURN, STUDENT, read_victim, training_texts
from spoofing.student import EPOCHS, chat_prompt, news_chat

CUTOFF = 1024  # tokens per example (prompt + article + end token); longer ones are cut
# one example per forward pass (no padding), gradients summed over EXAMPLES_PER_STEP. Measured on 1024-token examples: 3740
# tokens/s, peak 5.76 GiB; 2 examples per pass + gradient checkpointing 2200 tokens/s; 4 run out of memory in the fp32 logits
EXAMPLES_PER_STEP = 16
LEARNING_RATE = 1e-4  # LLaMA-Factory LoRA examples; the DITTO repo yaml has 1e-5 (run in llama-3.2-1b), llama-3.2-1b_lr1e-4 = 1e-4 with EPOCHS 1
WARMUP = 0.1  # share of all steps with a linear warm-up (DITTO repo: warmup_ratio 0.1)
# LLaMA-Factory defaults, which the DITTO repo trains with (its yaml sets no LoRA values): rank 8, alpha 2 x rank, no dropout
LORA = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
VAL_SHARE = 0.1  # training texts kept out for the validation loss (DITTO repo: val_size 0.1)
CHECKPOINT_STEPS = 100  # optimizer steps between checkpoints (and validation losses)
SEED = 0
STUDENT_DIR = DATA / "ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/student"  # LoRA adapters (epoch_<k>/) and checkpoints


@dataclass
class Example:
    ids: list[int]  # chat prompt, Nemotron's article, end of turn; cut at CUTOFF
    prompt_length: int

    @property
    def n_predicted(self) -> int:
        return len(self.ids) - self.prompt_length


def examples(tokenizer) -> list[Example]:
    """One per training text: the student chat prompt with the OTB news prompt, then the article and <|eot_id|>, as the chat
    template writes an assistant turn."""
    victim = read_victim(["prompt_id", "title", "category", "date", "text", "held_out", "finish_reason"])
    end_of_turn = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    result = []
    for row in training_texts(victim).itertuples():
        prompt = chat_prompt(tokenizer, news_chat(row))["input_ids"]
        article = tokenizer(row.text, add_special_tokens=False).input_ids
        ids = prompt + article + [end_of_turn]
        result.append(Example(ids[:CUTOFF], len(prompt)))
    return result


def loss_of(model, example: Example) -> torch.Tensor:
    input_ids = torch.tensor([example.ids], device="cuda")
    labels = input_ids.clone()
    labels[:, :example.prompt_length] = -100  # no loss on the prompt
    return model(input_ids=input_ids, labels=labels).loss


@torch.no_grad()
def validation_loss(model, val: list[Example]) -> float:
    """Mean loss per predicted token."""
    model.eval()
    total = sum(loss_of(model, example).item() * example.n_predicted for example in val)
    model.train()
    return total / sum(example.n_predicted for example in val)


def train_step(model, optimizer, schedule, batch: list[Example]) -> float:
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
    """The model with its LoRA adapter, the optimizer and the learning-rate schedule, from the newest checkpoint if there is one.

    total_steps: optimizer steps of the whole training."""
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


@dataclass
class SinceCheckpoint:
    """What the next progress line is computed from."""
    losses: list[float] = field(default_factory=list)
    n_tokens: int = 0
    started: float = field(default_factory=time.monotonic)


def report_and_save(model, optimizer, schedule, val: list[Example], recent: SinceCheckpoint, epoch: int, total_steps: int):
    step = schedule.last_epoch  # optimizer steps done
    val_loss = validation_loss(model, val)
    speed = recent.n_tokens / (time.monotonic() - recent.started)  # includes the validation time
    print(f"epoch {epoch} step {step}/{total_steps}: train loss {mean(recent.losses):.4f}, val loss {val_loss:.4f}, "
          f"{speed:.0f} tokens/s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    save_checkpoint(model, optimizer, schedule)


def train(model, optimizer, schedule, orders: list[list[Example]], val: list[Example]):
    """Trains from the schedule's current step to the end.

    orders: per epoch the training examples in the order of that epoch.
    val: the validation examples."""
    steps_per_epoch = math.ceil(len(orders[0]) / EXAMPLES_PER_STEP)
    total_steps = len(orders) * steps_per_epoch
    recent = SinceCheckpoint()
    for step in range(schedule.last_epoch, total_steps):  # last_epoch counts optimizer steps
        epoch, index = divmod(step, steps_per_epoch)
        start = index * EXAMPLES_PER_STEP
        batch = orders[epoch][start:start + EXAMPLES_PER_STEP]
        recent.losses.append(train_step(model, optimizer, schedule, batch))
        recent.n_tokens += sum(len(example.ids) for example in batch)
        epoch_end = (step + 1) % steps_per_epoch == 0
        if (step + 1) % CHECKPOINT_STEPS == 0 or epoch_end:
            report_and_save(model, optimizer, schedule, val, recent, epoch, total_steps)
            recent = SinceCheckpoint()
        if epoch_end:
            model.save_pretrained(STUDENT_DIR / f"epoch_{epoch + 1}")


def main():
    """LoRA SFT of STUDENT on the victim texts -> STUDENT_DIR/epoch_<k>/ after every epoch; resumes from the
    newest STUDENT_DIR/checkpoint_<step>/ (saved every CHECKPOINT_STEPS steps, at the end of every epoch and on Ctrl+C)."""
    torch.manual_seed(SEED)
    data = examples(transformers.AutoTokenizer.from_pretrained(STUDENT))
    data = random.Random(SEED).sample(data, len(data))
    n_val = round(VAL_SHARE * len(data))
    val, training = data[:n_val], data[n_val:]
    orders = [random.Random(SEED + epoch).sample(training, len(training)) for epoch in range(EPOCHS)]  # fixed, so a resume sees the same batches
    total_steps = EPOCHS * math.ceil(len(training) / EXAMPLES_PER_STEP)
    model, optimizer, schedule = load_training(total_steps)
    print(f"{len(training)} training texts, {len(val)} validation, {total_steps} steps, starting at step {schedule.last_epoch}", flush=True)
    STUDENT_DIR.mkdir(parents=True, exist_ok=True)
    model.train()
    try:
        train(model, optimizer, schedule, orders, val)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # uv forwards Ctrl+C once more: a second one must not cut the save short
        save_checkpoint(model, optimizer, schedule)  # the half-done step's gradients are dropped: a resume redoes that step
        print(f"Ctrl+C: checkpoint saved after step {schedule.last_epoch}", flush=True)


if __name__ == "__main__":
    main()
