"""Decoding: sampling, KV-cached generation, padded batching, speculative decoding."""
import time

import torch
import torch.nn.functional as F


def _sample(logits, temperature=0.0, top_k=None, generator=None):
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        kth = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(F.softmax(logits, -1), 1, generator=generator)


def _ids(idx):
    idx = torch.as_tensor(idx, dtype=torch.long)
    return idx[None] if idx.dim() == 1 else idx


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, eos_id=None, generator=None):
    """One sequence, KV cached. temperature=0 is greedy."""
    model.eval()
    idx = _ids(idx)
    past, out = None, idx
    for _ in range(max_new_tokens):
        logits, past = model(out if past is None else out[:, -1:], past=past, use_cache=True)
        nxt = _sample(logits[:, -1], temperature, top_k, generator)
        out = torch.cat([out, nxt], 1)
        if eos_id is not None and (nxt == eos_id).all():
            break
    return out


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens, temperature=0.0, top_k=None,
                   eos_id=None, pad_id=0, generator=None):
    """Left-padded prompts, one KV cache for the batch. Returns one list of ids per prompt."""
    model.eval()
    B = len(prompts)
    T = max(len(p) for p in prompts)
    idx = torch.full((B, T), pad_id, dtype=torch.long)
    for i, p in enumerate(prompts):
        idx[i, T - len(p):] = torch.tensor(p, dtype=torch.long)
    keep = idx != pad_id
    positions = (keep.cumsum(-1) - 1).clamp(min=0)
    logits, past = model(idx, use_cache=True, positions=positions, key_mask=keep)
    out = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(max_new_tokens):
        nxt = _sample(logits[:, -1], temperature, top_k, generator)
        for i in range(B):
            if not done[i]:
                out[i].append(int(nxt[i]))
                done[i] = eos_id is not None and int(nxt[i]) == eos_id
        if all(done):
            break
        keep = torch.cat([keep, torch.ones(B, 1, dtype=torch.bool)], 1)
        positions = (keep.cumsum(-1) - 1)[:, -1:]
        logits, past = model(nxt, past=past, positions=positions, key_mask=keep, use_cache=True)
    return out


def _truncate(past, length):
    return [(k[:, :, :length], v[:, :, :length]) for k, v in past]


@torch.no_grad()
def speculative_decode(target, draft, idx, max_new_tokens, k=4, eos_id=None):
    """Greedy speculative decoding. Output is exactly the target model's greedy output."""
    target.eval()
    draft.eval()
    idx = _ids(idx)
    out = idx
    t_logits, past_t = target(out, use_cache=True)
    t_pred = t_logits[:, -1].argmax(-1, keepdim=True)
    logits_d, past_d = draft(out, use_cache=True)
    stats = {"proposed": 0, "accepted": 0, "rounds": 0, "target_forwards": 1}
    n_new = 0
    while n_new < max_new_tokens:
        props = []
        d_logits, dpast = logits_d[:, -1], past_d
        for _ in range(min(k, max_new_tokens - n_new)):
            t = d_logits.argmax(-1, keepdim=True)
            props.append(t)
            d_logits, dpast = draft(t, past=dpast, use_cache=True)
            d_logits = d_logits[:, -1]
        if not props:
            break
        t_logits, tpast = target(torch.cat(props, 1), past=past_t, use_cache=True)
        stats["target_forwards"] += 1
        accepted, pred = 0, t_pred
        for i, p in enumerate(props):
            if int(p) != int(pred):
                break
            accepted += 1
            pred = t_logits[:, i].argmax(-1, keepdim=True)
        base_t, base_d = past_t[0][0].shape[2], past_d[0][0].shape[2]
        if accepted < len(props):
            new = torch.cat(props[:accepted] + [pred], 1)
            past_t = _truncate(tpast, base_t + accepted)
        else:
            new = torch.cat(props + [t_logits[:, -1].argmax(-1, keepdim=True)], 1)
            past_t = tpast
        past_d = _truncate(dpast, base_d + accepted)
        out = torch.cat([out, new], 1)
        n_new += new.shape[1]
        stats["proposed"] += len(props)
        stats["accepted"] += accepted
        stats["rounds"] += 1
        if eos_id is not None and int(new[0, -1]) == eos_id:
            break
        last = new[:, -1:]
        t_logits, past_t = target(last, past=past_t, use_cache=True)
        t_pred = t_logits[:, -1].argmax(-1, keepdim=True)
        logits_d, past_d = draft(last, past=past_d, use_cache=True)
        stats["target_forwards"] += 1
    stats["acceptance"] = stats["accepted"] / max(1, stats["proposed"])
    return out[:, :idx.shape[1] + max_new_tokens], stats


def timed(fn, *args, **kwargs):
    """Run fn and return (result, seconds)."""
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start
