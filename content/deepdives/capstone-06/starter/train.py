"""Starter training loop. Fill the TODOs and beat the LSTM baseline."""
import argparse
import math
import time

import torch
import torch.nn.functional as F

from data import get_batch, load_text, split
from model import GPT


def lr_at(step, total, warmup, lr, min_lr):
    """Linear warmup, then cosine decay to min_lr."""
    # TODO
    raise NotImplementedError


@torch.no_grad()
def evaluate(model, val, block_size, batch_size, iters):
    """Mean cross-entropy over `iters` random batches, in eval mode, back to train mode."""
    # TODO
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--out", default="results/train.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    text = load_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = [stoi[c] for c in text]
    train_ids, val_ids = split(ids)

    model = GPT(len(chars), d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, block_size=args.block_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1, args.steps, args.warmup, args.lr, args.lr / 10)
        x, y = get_batch(train_ids, args.block_size, args.batch_size)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # TODO: clip gradient norm to 1.0, keep the returned norm for logging
        opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} {(time.time() - t0) / step * 1000:.0f} ms/step")
        if step % 100 == 0:
            print("eval", evaluate(model, val_ids, args.block_size, args.batch_size, 20))

    # TODO: save the checkpoint (state_dict + chars + config) and a results JSON


if __name__ == "__main__":
    main()
