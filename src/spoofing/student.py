import sys
from pathlib import Path

import torch
import transformers
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATA
from data_generation.watermarked_texts import USER
from spoofing.commons import CHAT_DATE, STUDENT

EPOCHS = 3  # epochs distill.py trains; everything else loads the adapter of the last one
ADAPTER = DATA / f"ditto_all_contexts/llama-3.2-1b_lr1e-4_3ep/student/epoch_{EPOCHS}"  # the trained student M_S; adapter off = the original M_O


def load_student(dtype: torch.dtype) -> PeftModel:
    """The student on the GPU with its trained adapter (M_S); inside `with model.disable_adapter():` it is M_O.

    dtype: bfloat16 to generate, float32 where small probability differences matter."""
    base = transformers.AutoModelForCausalLM.from_pretrained(STUDENT, dtype=dtype, device_map="cuda")
    return PeftModel.from_pretrained(base, ADAPTER).eval()


def news_chat(row) -> list[dict]:
    """The user turn of a row with title, category and date: the same prompt the victim got."""
    return [{"role": "user", "content": USER.format(title=row.title, category=row.category, date=row.date)}]


def chat_prompt(tokenizer, chats: list, **options):
    """The student's prompt tokens. Training, generation and analysis all go through here, so they see the same prompt.

    chats: one chat (news_chat) or a list of chats.
    options: passed to apply_chat_template, e.g. padding=True and return_tensors="pt" for a batch."""
    return tokenizer.apply_chat_template(chats, add_generation_prompt=True, date_string=CHAT_DATE, return_dict=True, **options)
