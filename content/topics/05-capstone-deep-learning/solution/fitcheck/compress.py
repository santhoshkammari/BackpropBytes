"""Parameter-efficient fine-tuning (LoRA) and distillation for the FitCheck models."""
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """A frozen Linear plus a trainable low-rank update: y = Wx + b + (B A x) * scale."""

    def __init__(self, base, rank=4, alpha=8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(rank, base.in_features) * 0.01)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def apply_lora(model, rank=4, alpha=8.0, names=("head.2", "head.5")):
    """Freeze the model, wrap the named Linear layers in LoRALinear, train adapters only."""
    for p in model.parameters():
        p.requires_grad_(False)
    swaps = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (not names or name in names):
            parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            swaps.append((parent, name.rsplit(".", 1)[-1]))
    for parent, attr in swaps:
        setattr(parent, attr, LoRALinear(getattr(parent, attr), rank, alpha))
    return model


def trainable_params(model):
    """(trainable, total, percent) parameter counts."""
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n = sum(p.numel() for p in model.parameters())
    return t, n, 100.0 * t / n


def distill_loss(student_logits, teacher_logits, y, t=4.0, alpha=0.7):
    """alpha * KL(teacher || student) at temperature t * t^2, plus (1 - alpha) * CE."""
    soft = F.kl_div(
        F.log_softmax(student_logits / t, dim=1),
        F.softmax(teacher_logits / t, dim=1),
        reduction="batchmean",
    ) * t * t
    return alpha * soft + (1 - alpha) * F.cross_entropy(student_logits, y)
