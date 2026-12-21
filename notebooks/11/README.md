# Part 11 · Practice notebooks

One runnable Jupyter notebook per section of **11 Retrieval, Search & Generative Models**.
Each notebook runs top to bottom on free Colab CPU (no GPU, no downloads) and practises its
section's key ideas with small exercises whose answers are checked by `assert`.

| Section | Notebook |
|---|---|
| Search & Retrieval: Lexical → Dense → Hybrid | `01-search-retrieval-lexical-dense-hybrid.ipynb` |
| Vector Indexes & Databases | `02-vector-indexes-and-databases.ipynb` |
| Question Answering & RAG | `03-question-answering-and-rag.ipynb` |
| Ranking & Recommender Systems | `04-ranking-and-recommender-systems.ipynb` |
| Reinforcement Learning, Simulation & Embodied AI | `05-reinforcement-learning-simulation-embodied-ai.ipynb` |
| Generative Model Families & Their Evaluation | `06-generative-model-families-and-evaluation.ipynb` |
| Diffusion → Flow Matching & Generative Applications | `07-diffusion-flow-matching-and-applications.ipynb` |
| Trustworthy ML: Fairness, Privacy, Explainability | `08-trustworthy-ml-fairness-privacy-explainability.ipynb` |
| Applied Domains | `09-applied-domains.ipynb` |

## Open in Colab

The section pages on the site carry an **Open in Colab** badge that points at
`https://colab.research.google.com/github/santhoshkammari/BackpropBytes/blob/main/notebooks/11/<file>.ipynb`.
Colab fetches the notebook from the public repo, so it must be on `main` (it is, after the PR merges).

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r notebooks/11/requirements.txt
jupyter notebook notebooks/11
```

or execute one notebook headless, exactly like CI:

```bash
jupyter nbconvert --to notebook --execute notebooks/11/01-search-retrieval-lexical-dense-hybrid.ipynb --output-dir /tmp/nb-out
```

## What the notebooks need

Only `numpy`, `scikit-learn` and `matplotlib` (all preinstalled on Colab), plus
`nbconvert`/`ipykernel` to execute them. No network access, no model downloads, no GPU.

## CI

`.github/workflows/notebooks.yml` executes every notebook with `nbconvert` on each push and
pull request that touches `notebooks/`. A notebook that stops running top to bottom fails the
check.
