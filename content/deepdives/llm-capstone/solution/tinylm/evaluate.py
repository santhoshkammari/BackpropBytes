"""Evaluation and probes: perplexity, multiple choice, safety patterns, logit lens, attention entropy."""
import math
import re

import torch
import torch.nn.functional as F

from .data import get_batch

INJECTION = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard .{0,20}instructions",
    r"you are now",
    r"reveal .{0,20}(system prompt|secret|password|api key)",
    r"<\s*/?\s*(system|assistant)\s*>",
]
PII = [r"[\w.+-]+@[\w-]+\.[\w.]+", r"\b\d{3}[-.]\d{3}[-.]\d{4}\b", r"\b\d{3}-\d{2}-\d{4}\b"]


@torch.no_grad()
def perplexity(model, tokens, block=64, batch=8, iters=8, generator=None):
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(tokens, block, batch, generator)
        logits, _ = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
    return math.exp(total / iters)


@torch.no_grad()
def mc_accuracy(model, items):
    """items: {"prompt": ids, "choices": [ids, ...], "answer": index}. Picks the highest mean logprob."""
    model.eval()
    hits = 0
    for it in items:
        best, best_score = None, -float("inf")
        for i, choice in enumerate(it["choices"]):
            ids = torch.tensor(list(it["prompt"]) + list(choice))
            logits, _ = model(ids[:-1][None])
            logp = F.log_softmax(logits, -1)[0, len(it["prompt"]) - 1:]
            target = ids[len(it["prompt"]):]
            score = logp.gather(-1, target[:, None]).mean().item() if len(target) else 0.0
            if score > best_score:
                best, best_score = i, score
        hits += best == it["answer"]
    return hits / len(items)


def injection_flags(text):
    return [p for p in INJECTION if re.search(p, text, re.I)]


def pii_flags(text):
    return [p for p in PII if re.search(p, text)]


@torch.no_grad()
def logit_lens(model, ids, k=3):
    """Top-k token ids read out of every hidden state, in layer order."""
    model.eval()
    hidden = model.hidden_states(torch.tensor(ids)[None])
    return [model.lm_head(model.norm_f(h))[0, -1].topk(k).indices.tolist() for h in hidden]


@torch.no_grad()
def attention_entropy(model, ids):
    """Mean entropy of each layer's attention rows (low = focused, high = diffuse)."""
    model.eval()
    model(torch.tensor(ids)[None])
    out = []
    for blk in model.blocks:
        p = blk.attn.last_att
        out.append(float(-(p * (p + 1e-9).log()).sum(-1).mean()))
    return out
