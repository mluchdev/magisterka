from pathlib import Path

import torch
import transformers
from safetensors import safe_open

from common import OBSERVER_MODEL

FP8_MAX = 448.0  # largest float8_e4m3fn value


class FP8Linear(torch.nn.Linear):
    """Linear layer computed in FP8 like vLLM: input scaled by input_scale and cast to FP8, FP8 weight with weight_scale."""

    def forward(self, x):
        x_fp8 = (x.reshape(-1, x.shape[-1]) / self.input_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(x_fp8, self.weight.t(), scale_a=self.input_scale, scale_b=self.weight_scale, bias=self.bias, out_dtype=x.dtype)
        return out.reshape(*x.shape[:-1], -1)


def load_nemotron(device: torch.device):
    """Nemotron 3 Nano 4B FP8 in plain transformers (which loads the FP8 weights without their scales) with the scales put back."""
    transformers.logging.set_verbosity_error()  # hides the load report listing the scale tensors as unexpected (they are put back below)
    model = transformers.AutoModelForCausalLM.from_pretrained(OBSERVER_MODEL, dtype=torch.bfloat16)
    folder = Path(transformers.utils.hub.cached_file(OBSERVER_MODEL, "config.json")).parent
    for file in folder.glob("*.safetensors"):
        with safe_open(file, "pt") as tensors:
            for key in tensors.keys():
                if key.endswith(".weight_scale"):  # checkpoint names start with "backbone.", the transformers model's with "model."
                    name = key.removesuffix(".weight_scale")
                    layer = model.get_submodule(name.replace("backbone.", "model.", 1))
                    layer.weight.data = layer.weight.data.to(torch.float8_e4m3fn)  # exact: these values were FP8 to begin with
                    layer.register_buffer("weight_scale", tensors.get_tensor(key).float().reshape(()))
                    layer.register_buffer("input_scale", tensors.get_tensor(name + ".input_scale").float().reshape(()))
                    layer.__class__ = FP8Linear
    return model.to(device).eval()
