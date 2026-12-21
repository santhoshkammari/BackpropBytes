"""Sample from a trained checkpoint, with temperature / top-k / top-p and a KV-cache speed check."""
import argparse
import json
import time

import torch

from data import CharTokenizer
from model import build_model


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model"], len(ckpt["chars"]), ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tok = CharTokenizer.__new__(CharTokenizer)
    tok.chars = ckpt["chars"]
    tok.stoi = {c: i for i, c in enumerate(tok.chars)}
    tok.itos = {i: c for c, i in tok.stoi.items()}
    tok.vocab_size = len(tok.chars)
    return model, tok


def filter_logits(logits, temperature=1.0, top_k=None, top_p=None):
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = float("-inf")
    if top_p is not None:
        ordered, index = torch.sort(logits, descending=True)
        probs = ordered.softmax(-1)
        drop = (probs.cumsum(-1) - probs) > top_p  # keep the token that crosses p
        ordered[drop] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, index, ordered)
    return logits


@torch.no_grad()
def generate(model, idx, max_new_tokens, use_cache=True, temperature=1.0, top_k=None, top_p=None):
    model.reset_cache()
    max_new_tokens = min(max_new_tokens, model.block_size - idx.size(1))  # context is a hard limit
    for _ in range(max_new_tokens):
        if use_cache:
            out = model(idx if model.n_cached == 0 else idx[:, -1:], use_cache=True)
        else:
            out = model(idx[:, -model.block_size :])
        logits = filter_logits(out[0, -1].clone(), temperature, top_k, top_p)
        idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)[None]], dim=1)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/gpt.pt")
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare-cache", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, tok = load(args.ckpt)
    idx = torch.tensor([tok.encode(args.prompt)])
    kw = dict(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    print(tok.decode(generate(model, idx, args.tokens, **kw)[0].tolist()))

    if args.compare_cache:
        timings = {}
        for use_cache in (False, True):
            torch.manual_seed(args.seed)
            t0 = time.time()
            generate(model, idx, args.tokens, use_cache=use_cache, **kw)
            timings["cached" if use_cache else "no_cache"] = round(time.time() - t0, 3)
        timings["speedup"] = round(timings["no_cache"] / timings["cached"], 2)
        print(json.dumps(timings))


if __name__ == "__main__":
    main()
