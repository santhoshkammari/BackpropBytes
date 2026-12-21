"""Run every FitCheck capstone experiment and write results.json.

Usage:
  python run_experiments.py --root /tmp/fmdata [--quick] [--only name,name] [--out results.json]

Each experiment is short on purpose (a few epochs, one shared GPU); the numbers in
solution/README.md and on the capstone page come from this script.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from fitcheck import compress, data
from fitcheck.model import SmallCNN, SmallMLP
from fitcheck.numpy_mlp import MLP, gradient_check
from fitcheck.train import (
    Config,
    evaluate,
    load_checkpoint,
    make_loaders,
    pick_device,
    save_checkpoint,
    train,
)

OUT = "/tmp/fitcheck-runs"


def quiet(_):
    pass


def run(cfg, root, tag):
    """Train with cfg, then report val/test accuracy, time and peak GPU memory."""
    cfg.root, cfg.out = root, os.path.join(OUT, tag)
    device = pick_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history, model = train(cfg, log=quiet)
    _, _, test_dl = make_loaders(cfg.batch_size, cfg.workers, 0, root, device)
    _, test_acc = evaluate(model, test_dl, device)
    return {
        "val_acc": round(history["val_acc"][-1], 4),
        "test_acc": round(test_acc, 4),
        "seconds": round(sum(history["seconds"]), 1),
        "sec_per_epoch": round(float(np.mean(history["seconds"])), 1),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0,
        "history": {k: [round(float(v), 4) for v in vals] for k, vals in history.items() if k != "epoch"},
    }, model


def exp_gradcheck():
    """Analytic backprop vs finite differences on a small batch."""
    rng = np.random.default_rng(0)
    mlp = MLP(hidden=64, seed=0)
    x, y = rng.standard_normal((16, 784)).astype(np.float32), rng.integers(0, 10, 16)
    errs = gradient_check(mlp, x, y)
    return {"max_rel_error": float(max(errs.values())), "per_param": {k: float(f"{v:.2e}") for k, v in errs.items()}}


def exp_numpy(root, epochs=5, batch=128, lr=0.1):
    """The from-scratch MLP: plain SGD, decaying lr, accuracy per epoch."""
    d = data.load(root)
    xtr, ytr, xva, yva = data.split(d["x_train"], d["y_train"])
    mean, std = data.stats(xtr)
    x = data.normalize(xtr, mean, std).reshape(len(xtr), -1)
    xv = data.normalize(xva, mean, std).reshape(len(xva), -1)
    xt = data.normalize(d["x_test"], mean, std).reshape(-1, 784)
    mlp, rng, t0, curve = MLP(hidden=128, seed=0), np.random.default_rng(0), time.time(), []
    for ep in range(epochs):
        idx = rng.permutation(len(x))
        for i in range(0, len(x), batch):
            j = idx[i : i + batch]
            _, grads = mlp.loss_and_grads(x[j], ytr[j])
            mlp.step(grads, lr / (1 + ep))
        curve.append(round(float((mlp.predict(xv) == yva).mean()), 4))
    return {
        "val_acc_per_epoch": curve,
        "test_acc": round(float((mlp.predict(xt) == d["y_test"]).mean()), 4),
        "seconds": round(time.time() - t0, 1),
        "mean_std": [round(mean, 4), round(std, 4)],
    }


def exp_cnn(root, quick):
    """The baseline CNN: BatchNorm, dropout, AdamW, cosine schedule."""
    cfg = Config(epochs=1 if quick else 6, lr=3e-3, limit=3000 if quick else 0)
    res, model = run(cfg, root, "cnn")
    torch.save(model.state_dict(), os.path.join(OUT, "cnn.pt"))
    return res


def exp_optimizers(root, quick):
    """Same model, same schedule, three optimizers."""
    out = {}
    for name in ("sgd", "adam", "adamw"):
        cfg = Config(epochs=1 if quick else 3, optimizer=name, lr=0.1 if name == "sgd" else 3e-3, limit=3000 if quick else 0)
        out[name] = run(cfg, root, f"opt-{name}")[0]
    return out


def exp_schedules(root, quick):
    """Same optimizer, three schedules."""
    out = {}
    for name in ("constant", "cosine", "onecycle"):
        cfg = Config(epochs=1 if quick else 3, schedule=name, limit=3000 if quick else 0)
        out[name] = run(cfg, root, f"sched-{name}")[0]
    return out


def exp_amp(root, quick):
    """Mixed precision on/off: time and peak memory for the same 2 epochs."""
    out = {}
    for name in ("off", "bf16", "fp16"):
        cfg = Config(epochs=1 if quick else 2, amp=name, limit=3000 if quick else 0)
        out[name] = run(cfg, root, f"amp-{name}")[0]
    return out


def exp_lora(root, quick):
    """Adapt the trained CNN to a 5k-image subset: all weights vs LoRA adapters."""
    base = SmallCNN()
    ck = os.path.join(OUT, "cnn.pt")
    if os.path.exists(ck):
        base.load_state_dict(torch.load(ck, weights_only=True))
    else:
        _, base = run(Config(epochs=2, limit=3000 if quick else 0), root, "lora-base")
    out = {}
    for tag, lora in (("full", False), ("lora", True)):
        model = SmallCNN()
        model.load_state_dict(base.state_dict())
        if lora:
            compress.apply_lora(model, rank=4, alpha=8.0)
        t, n, pct = compress.trainable_params(model)
        cfg = Config(epochs=1, lr=1e-3, limit=5000, model="cnn", out=os.path.join(OUT, f"lora-{tag}"))
        device = pick_device(cfg.device)
        train_dl, val_dl, _ = make_loaders(cfg.batch_size, 0, cfg.limit, root, device)
        _, model = train(cfg, model=model, train_dl=train_dl, val_dl=val_dl, log=quiet)
        _, val_acc = evaluate(model, val_dl, device)
        out[tag] = {"val_acc": round(val_acc, 4), "trainable": t, "total": n, "percent": round(pct, 2)}
    return out


def exp_distill(root, quick):
    """Teacher CNN -> student MLP: labels only vs soft targets at several temperatures."""
    teacher = SmallCNN()
    ck = os.path.join(OUT, "cnn.pt")
    if os.path.exists(ck):
        teacher.load_state_dict(torch.load(ck, weights_only=True))
    else:
        _, teacher = run(Config(epochs=2), root, "distill-base")
    device = pick_device("auto")
    teacher = teacher.to(device).eval()
    train_dl, val_dl, test_dl = make_loaders(Config.batch_size, 0, 3000 if quick else 0, root, device)
    out = {}
    for tag, kd in (("ce", None), ("kd_t1_a50", (1.0, 0.5)), ("kd_t2_a50", (2.0, 0.5)),
                    ("kd_t4_a50", (4.0, 0.5)), ("kd_t4_a70", (4.0, 0.7))):
        torch.manual_seed(0)
        student = SmallMLP().to(device)
        opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
        for _ in range(1 if quick else 3):
            student.train()
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                logits = student(x)
                if kd:
                    with torch.no_grad():
                        teacher_logits = teacher(x)
                    loss = compress.distill_loss(logits, teacher_logits, y, t=kd[0], alpha=kd[1])
                else:
                    loss = torch.nn.functional.cross_entropy(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
        _, acc = evaluate(student, test_dl, device)
        out[tag] = {"test_acc": round(acc, 4), "params": sum(p.numel() for p in student.parameters())}
    return out


def exp_resume(root):
    """Interrupted vs uninterrupted training must give bit-identical weights."""
    cfg = Config(epochs=2, model="mlp", limit=2000, device="cpu", checkpoint_every=10**9, seed=1)
    device = pick_device("cpu")
    train_dl, val_dl, _ = make_loaders(cfg.batch_size, 0, cfg.limit, root, device)
    cfg.checkpoint_every = len(train_dl)  # one checkpoint at the end of epoch 0
    history, model = train(cfg, train_dl=train_dl, val_dl=val_dl, log=quiet)
    straight = {k: v.clone() for k, v in model.state_dict().items()}
    ck = os.path.join(cfg.out, "ckpt.pt")
    assert os.path.exists(ck), "no checkpoint written"
    cfg2 = Config(**{**cfg.__dict__, "resume": ck})
    _, resumed = train(cfg2, train_dl=train_dl, val_dl=val_dl, log=quiet)
    worst = max(float((straight[k] - v).abs().max()) for k, v in resumed.state_dict().items())
    return {"max_param_diff": worst, "identical": worst == 0.0, "epochs": len(history["epoch"])}


EXPS = {
    "gradcheck": lambda root, quick: exp_gradcheck(),
    "numpy_mlp": lambda root, quick: exp_numpy(root, epochs=1 if quick else 5),
    "cnn": exp_cnn,
    "optimizers": exp_optimizers,
    "schedules": exp_schedules,
    "amp": exp_amp,
    "lora": exp_lora,
    "distill": exp_distill,
    "resume": lambda root, quick: exp_resume(root),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="/tmp/fmdata", help="Fashion-MNIST root (see the dataset section)")
    p.add_argument("--out", default="results.json")
    p.add_argument("--quick", action="store_true", help="one epoch on 3000 images, for a smoke test")
    p.add_argument("--only", default="", help="comma-separated experiment names")
    a = p.parse_args()
    names = [n for n in a.only.split(",") if n] or list(EXPS)
    results = {}
    for name in names:
        t0 = time.time()
        results[name] = EXPS[name](a.root, a.quick)
        print(f"{name}: {time.time() - t0:.0f}s {json.dumps(results[name])[:180]}")
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
