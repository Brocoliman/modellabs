import torch
import torch.nn as nn
import torch.nn.functional as F

import math

from .config import LORAConfig
from .model import Qwen3

class LORALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha/rank
        
        # Adapter factors (fp32 is nonnegotiable for our regime)
        self.lora_A = nn.Parameter(torch.empty(base.in_features, self.rank, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.empty(self.rank, base.out_features, device=base.weight.device, dtype=torch.float32))
        
        # Initialize
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        
    def forward(self, x):
        # avoid bf16 v fp32 issue if no autocast
        self.lora_A = self.lora_A.to(dtype=x.dtype)
        self.lora_B = self.lora_B.to(dtype=x.dtype)
        
        # W'x = Wx + BAx
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)


def inject(model: Qwen3, cfg: LORAConfig):
    """Injects adapters onto a model, must be done after model weights are loaded

    Args:
        model (Qwen3): model to inject. In place
        cfg (LORAConfig)
    """
    # LoRA parameters
    targets = cfg.targets
    rank = cfg.rank
    alpha = cfg.alpha
    
    # Freeze base parameters
    model.requires_grad_(False)
    
    # Wrap around model
    for tblock in model.blocks:
        for ffn in ('fcn1', 'fcn2', 'fcn3'):
            if ffn in targets:
                setattr(tblock, ffn, LORALinear(getattr(tblock, ffn), rank, alpha))
        for mat in ('Wq', 'Wk', 'Wv', 'Wo'):
            if mat in targets:
                setattr(tblock.gqa, mat, LORALinear(getattr(tblock.gqa, mat), rank, alpha))