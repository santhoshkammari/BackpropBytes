"""Parameter-efficient fine-tuning (LoRA) and distillation. TODO(M6)."""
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
        # TODO(M6): base(x) plus the scaled low-rank update.
        raise NotImplementedError("M6: LoRALinear.forward")


def apply_lora(model, rank=4, alpha=8.0, names=("head.2", "head.5")):
    """Freeze the model, wrap the named Linear layers in LoRALinear, train adapters only."""
    # TODO(M6): requires_grad_(False) everywhere, then setattr the wrapped
    # modules on their parents for each name.
    raise NotImplementedError("M6: apply_lora")


def trainable_params(model):
    """(trainable, total, percent) parameter counts."""
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n = sum(p.numel() for p in model.parameters())
    return t, n, 100.0 * t / n


def distill_loss(student_logits, teacher_logits, y, t=4.0, alpha=0.7):
    """alpha * KL(teacher || student) at temperature t * t^2, plus (1 - alpha) * CE."""
    # TODO(M6): F.kl_div(log_softmax(student / t), softmax(teacher / t)) * t * t,
    # mixed with the plain cross-entropy against the labels.
    raise NotImplementedError("M6: distill_loss")
