# FitCheck starter

The skeleton for capstone 05. The contract is `../tests`: fill in every
`TODO(Mn)` until they pass.

```
fitcheck/data.py        given: Fashion-MNIST idx reader, split, normalize
fitcheck/model.py       given: the CNN teacher and the MLP student
fitcheck/numpy_mlp.py    M1: he_init, log_softmax, cross_entropy, loss_and_grads, gradient_check
fitcheck/train.py       M2/M3/M5/M6: scheduler, training loop, checkpoints
fitcheck/compress.py    M6: LoRA and distillation
```

Run, from the capstone folder (`content/topics/05-capstone-deep-learning/`):

```bash
PYTHONPATH=starter  python3 -m unittest discover -s tests -v
PYTHONPATH=solution python3 -m unittest discover -s tests -v   # the reference
```

Dataset: see the "Dataset and starter" section of the capstone page. Short
version: put the four Fashion-MNIST idx.gz files in `/tmp/fmdata/FashionMNIST/raw`
(or pass `--root`).

Milestones and the rubric are on the capstone page (`report.md`).
