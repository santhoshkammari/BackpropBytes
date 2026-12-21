# Part 05 notebooks

One runnable notebook per section of **05 Deep Learning**, all under `notebooks/05/`.

Every notebook runs top to bottom on free Colab CPU (the PyTorch one uses a GPU only if
one is available), and every exercise is checked: a check cell asserts its answer and
prints ✓, and quizzes print whether the chosen answer is right and why.

| notebook | section |
|---|---|
| `from-neuron-to-multilayer-perceptron.ipynb` | From Neuron to Multilayer Perceptron |
| `loss-functions-what-you-optimize.ipynb` | Loss Functions — What You Optimize |
| `activations-initialization.ipynb` | Activations & Initialization |
| `backpropagation-gradient-flow-normalization.ipynb` | Backpropagation, Gradient Flow & Normalization |
| `pytorch-the-training-loop.ipynb` | PyTorch & the Training Loop |
| `optimization-optimizers-learning-rate-schedules.ipynb` | Optimization — Optimizers & Learning-Rate Schedules |
| `making-training-work-regularization-debugging-monitoring-tuning.ipynb` | Making Training Work — Regularization, Debugging, Monitoring, Tuning |
| `training-at-scale-memory-precision-parallelism-scaling-laws.ipynb` | Training at Scale — Memory, Precision, Parallelism, Scaling Laws |
| `training-lifecycle-reuse-checkpoints-curricula-transfer-peft-distillation.ipynb` | Training Lifecycle & Reuse — Checkpoints, Curricula, Transfer, PEFT, Distillation |

The file name is the section title slugged (`tools/build.py` has the same `slug()`), so the
section's "Open in Colab" badge appears automatically when the notebook exists.

## Run one

In Colab: click the badge in the notebook header or on the section page. Nothing to install.

Locally:

```bash
pip install -r notebooks/05/requirements.txt
pip install nbconvert nbclient ipykernel
jupyter nbconvert --to notebook --execute notebooks/05/pytorch-the-training-loop.ipynb --output-dir /tmp/executed
```

On a CPU-only machine install torch from the CPU index to skip the CUDA wheels:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`.github/workflows/notebooks.yml` executes every notebook in this folder on each push or
pull request that touches `notebooks/`.
