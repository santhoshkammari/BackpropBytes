# Notebooks

Runnable practice notebooks, one per section of a part. They are meant to run top to
bottom on free Colab CPU (a GPU only where a section needs one), so keep the
dependencies to what Colab already has (`numpy`, `pandas`, `matplotlib`, the stdlib).

Each notebook follows the same shape:

- a short intro and a list of exercises,
- a setup cell with a `check(name, got, want)` helper that prints `PASS`/`FAIL` and
  asserts, so a wrong answer stops the notebook,
- exercises with small code cells and checked answers,
- a recap.

CI executes every notebook with `nbconvert` (`.github/workflows/notebooks.yml`), so a
notebook that does not run top to bottom fails the build.

## Part 12 · MLOps

The section pages of [part 12](https://santhoshkammari.github.io/BackpropBytes/parts/12-mlops.html)
link these with an "Open in Colab" badge, by section slug:

| Section | Notebook |
|---|---|
| Why MLOps Exists — The Lifecycle and Its Debts | `why-mlops-exists-the-lifecycle-and-its-debts.ipynb` |
| Data Foundations | `data-foundations.ipynb` |
| Experimentation — Tracking, Registry, Evaluation, A/B Tests | `experimentation-tracking-registry-evaluation-a-b-tests.ipynb` |
| Testing, CI/CD & the ML Platform | `testing-ci-cd-the-ml-platform.ipynb` |
| Compute — Hardware, Containers, Kubernetes, Cloud | `compute-hardware-containers-kubernetes-cloud.ipynb` |
| Deployment & Serving | `deployment-serving.ipynb` |
| Monitoring, Drift & Observability | `monitoring-drift-observability.ipynb` |
| LLMOps — Engineering with Foundation Models | `llmops-engineering-with-foundation-models.ipynb` |
| System Design & Optimization | `system-design-optimization.ipynb` |

The file name is `tools/build.py`'s `slug()` of the section title, which is how the
part page finds the badge. Renaming a section means renaming its notebook.
