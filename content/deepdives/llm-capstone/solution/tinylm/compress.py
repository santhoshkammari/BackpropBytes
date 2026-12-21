"""Efficiency: int8 quantization, magnitude pruning, and distillation."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import get_batch

SKIP = ("tok_emb", "lm_head")


def _eligible(model, skip=SKIP):
    return [(name, m) for name, m in model.named_modules()
            if isinstance(m, nn.Linear) and not any(s in name for s in skip)]


def quantize_int8(w):
    """Symmetric per-output-channel int8. Returns (int8 weights, float scales [out, 1])."""
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8(q, scale):
    return q.float() * scale


@torch.no_grad()
def quantize_model_(model, skip=SKIP):
    n = scale_bytes = 0
    for _, m in _eligible(model, skip):
        q, s = quantize_int8(m.weight.data)
        m.weight.data = dequantize_int8(q, s)
        n += m.weight.numel()
        scale_bytes += s.numel() * 4
    return {"quantized_params": n, "packed_bytes": n + scale_bytes}


def model_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


@torch.no_grad()
def prune_(model, amount=0.4, skip=SKIP):
    """Global magnitude pruning over the eligible Linear weights."""
    weights = [m.weight for _, m in _eligible(model, skip)]
    flat = torch.cat([w.abs().flatten() for w in weights])
    threshold = torch.quantile(flat, amount)
    for w in weights:
        w.masked_fill_(w.abs() <= threshold, 0.0)
    return {"sparsity": sparsity(model, skip)}


def sparsity(model, skip=SKIP):
    zeros = total = 0
    for _, m in _eligible(model, skip):
        zeros += int((m.weight == 0).sum())
        total += m.weight.numel()
    return zeros / max(1, total)


def distill(student, teacher, tokens, steps=40, block=64, batch=8, temperature=2.0,
            lr=1e-3, seed=0, ce_weight=0.2):
    """Soft-target distillation (KL) plus a little hard-target CE."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(student.parameters(), lr=lr)
    teacher.eval()
    losses = []
    for _ in range(steps):
        x, y = get_batch(tokens, block, batch, g)
        with torch.no_grad():
            t_logits, _ = teacher(x)
        s_logits, _ = student(x)
        kl = F.kl_div(F.log_softmax(s_logits / temperature, -1),
                      F.softmax(t_logits / temperature, -1),
                      reduction="batchmean") * temperature ** 2
        ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), y.reshape(-1))
        loss = kl + ce_weight * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
