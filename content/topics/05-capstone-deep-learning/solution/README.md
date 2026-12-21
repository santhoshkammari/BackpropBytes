# FitCheck reference solution

The reference for capstone 05. Same package layout as the starter, fully filled in.

```
fitcheck/data.py        Fashion-MNIST idx reader, split, normalize (no torch)
fitcheck/numpy_mlp.py   MLP with manual backprop, log-sum-exp CE, float64 gradient check
fitcheck/model.py       SmallCNN teacher, SmallMLP student
fitcheck/train.py       one training loop: optimizer, schedule, AMP, accumulation, checkpoint, resume
fitcheck/compress.py    LoRALinear, apply_lora, distill_loss
run_experiments.py      every ablation, writes results.json
results.json            the numbers below
```

## Run it

From this folder (`content/topics/05-capstone-deep-learning/solution/`):

```bash
PYTHONPATH=. python3 -m unittest discover -s ../tests -v          # 20 tests
PYTHONPATH=. python3 run_experiments.py --root /tmp/fmdata --quick
PYTHONPATH=. python3 run_experiments.py --root /tmp/fmdata        # ~90 s on one GPU
```

The dataset is not committed: see the dataset section of the capstone page for the four idx files.

## Measured numbers

One RTX 6000 Ada (shared), full Fashion-MNIST, single seed. From `results.json`.

| Run | Key number |
|---|---|
| Gradient check (float64) | max relative error 1.95e-07 |
| NumPy MLP, 5 epochs SGD | test 86.26% (101,770 params, 0.7 s) |
| SmallCNN, 6 epochs AdamW + cosine | test 92.90% (468,010 params, 5.8 s) |
| Optimizer, 3 epochs (SGD / Adam / AdamW) | val 92.28 / 92.91 / 92.94 |
| Schedule, 3 epochs (constant / cosine / 1cycle) | val 90.48 / 92.94 / 92.73 |
| AMP, 2 epochs (fp32 / bf16 / fp16) | 4.1 s, 216 MB / 4.4 s, 127 MB / 3.6 s, 127 MB |
| LoRA rank 4 vs full fine-tune | 13,608 (2.83%) vs 468,010 params, val 93.69 vs 93.35 |
| Distillation, 3 epochs | labels 86.26; best soft target (T=1, alpha=0.5) 86.51 |
| Resume vs uninterrupted | max parameter difference 0.0 |

Single seed: differences under about a point are noise.

## The bug worth reading

The gradient check first reported a relative error near 0.5, which looks like a wrong derivative. The derivatives were right. In float32, the loss difference for `eps=1e-4` is about `1e-4` while float32 rounding on a loss near 2.3 is about `1e-7`, so the finite difference was mostly noise. Casting the parameters to float64 for the check gives `2e-7`. When a numeric check disagrees with your math, check the precision of the check first.
