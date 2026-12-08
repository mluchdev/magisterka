from functools import cache

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

MODEL_ID = "desklib/ai-text-detector-v1.01"


class DesklibAIDetectionModel(PreTrainedModel):
    """Transformer + mean pooling + linear head; needed to load the checkpoint."""

    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask):
        hidden = self.model(input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.classifier(pooled)


@cache
def _load():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoTokenizer.from_pretrained(MODEL_ID), DesklibAIDetectionModel.from_pretrained(MODEL_ID).to(device).eval(), device


@torch.no_grad()
def detect(texts, max_len=1024):
    """P(AI-generated) in 0-1 per text."""
    tok, model, device = _load()
    enc = tok(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
    return torch.sigmoid(model(enc["input_ids"], enc["attention_mask"])).squeeze(-1).tolist()

