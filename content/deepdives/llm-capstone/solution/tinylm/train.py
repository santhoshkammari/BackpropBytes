"""Pretraining loop, learning-rate schedule, evaluation and checkpoints."""
import math
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

from .data import get_batch
from .model import Config, GPT


def lr_at(step, steps, lr, warmup=20, min_frac=0.1):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, steps - warmup)
    return lr * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def eval_loss(model, tokens, block=64, batch=8, iters=8, generator=None):
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(tokens, block, batch, generator)
        logits, _ = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
    model.train()
    return total / iters


def bits_per_byte(loss_nats, n_tokens, n_bytes):
    return loss_nats / math.log(2) * n_tokens / n_bytes


def train_lm(model, tokens, steps=300, block=64, batch=16, lr=3e-3, seed=0,
             val_tokens=None, eval_every=0, log_every=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    started = time.time()
    losses, val = [], []
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, steps, lr)
        x, y = get_batch(tokens, block, batch, g)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if val_tokens is not None and eval_every and (step + 1) % eval_every == 0:
            val.append((step + 1, eval_loss(model, val_tokens, block, batch)))
        if log_every and (step + 1) % log_every == 0:
            print("step %4d  loss %.4f" % (step + 1, sum(losses[-log_every:]) / log_every))
    return {"loss": losses, "val": val, "seconds": time.time() - started,
            "tokens": steps * batch * block}


def save_checkpoint(model, path, extra=None):
    torch.save({"cfg": asdict(model.cfg), "model": model.state_dict(), "extra": extra or {}}, path)


def load_checkpoint(path):
    blob = torch.load(path, map_location="cpu")
    model = GPT(Config(**blob["cfg"]))
    model.load_state_dict(blob["model"])
    model.eval()
    return model, blob.get("extra", {})
