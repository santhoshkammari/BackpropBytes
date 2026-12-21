"""Train the tiny GPT or the LSTM baseline on Tiny Shakespeare.

    python train.py --model gpt --steps 400
    python train.py --model rnn --steps 400 --out results/rnn.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import CharTokenizer, get_batch, load_text, split
from model import build_model


def lr_at(step, total, warmup, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * p))


@torch.no_grad()
def evaluate(model, val, block_size, batch_size, iters):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(val, block_size, batch_size)
        logits = model(x)
        losses.append(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item())
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinyshakespeare.txt")
    ap.add_argument("--model", choices=["gpt", "rnn"], default="gpt")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-kv-heads", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=256, help="LSTM hidden size")
    ap.add_argument("--pos-encoding", choices=["rope", "learned"], default="rope")
    ap.add_argument("--no-sdpa", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/train_gpt.json")
    ap.add_argument("--ckpt", default="results/gpt.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    text = load_text(args.data)
    tok = CharTokenizer(text)
    train_ids, val_ids = split(tok.encode(text))

    cfg = dict(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads, hidden=args.hidden, block_size=args.block_size,
        dropout=args.dropout, pos_encoding=args.pos_encoding, use_sdpa=not args.no_sdpa,
    )
    model = build_model(args.model, tok.vocab_size, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    print(f"{args.model}: {model.n_params():,} params, vocab {tok.vocab_size}, "
          f"{len(train_ids):,} train / {len(val_ids):,} val chars")
    history, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        x, y = get_batch(train_ids, args.block_size, args.batch_size)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        if step % args.log_every == 0:
            print(f"step {step:4d}/{args.steps} loss {loss.item():.4f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"grad {grad_norm.item():.2f} {(time.time() - t0) / step * 1000:.0f} ms/step")
        if step % args.eval_every == 0 or step == args.steps:
            val = evaluate(model, val_ids, args.block_size, args.batch_size, args.eval_iters)
            history.append({"step": step, "val_loss": round(val, 4), "ppl": round(math.exp(val), 3)})
            print(f"  eval step {step}: val loss {val:.4f} ppl {math.exp(val):.3f}")

    wall = time.time() - t0
    best = min(h["val_loss"] for h in history)
    result = {
        "model": args.model, "params": model.n_params(), "steps": args.steps,
        "tokens_seen": args.steps * args.batch_size * args.block_size,
        "wall_s": round(wall, 2), "tokens_per_s": round(args.steps * args.batch_size * args.block_size / wall),
        "best_val_loss": best, "best_ppl": round(math.exp(best), 3),
        "bits_per_char": round(best / math.log(2), 4),
        "final_val_loss": history[-1]["val_loss"], "history": history, "config": cfg,
    }
    for path in (args.out, args.ckpt):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    torch.save({"state_dict": model.state_dict(), "model": args.model, "config": cfg,
                "chars": "".join(tok.chars), "val_loss": best}, args.ckpt)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
