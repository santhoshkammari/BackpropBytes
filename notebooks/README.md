# Notebooks

Runnable practice notebooks, one per curriculum section, named after the section:

    notebooks/<part number>/<section slug>.ipynb

The section slug is the same one the site uses for the section anchor (lowercase, words joined by
`-`). `tools/build.py` looks for that exact path, so adding the file is all it takes: rebuild and an
**Open in Colab** badge appears next to the section on its part page.

Each notebook:

- runs top to bottom on free Colab CPU with the Python standard library only (say so in the intro
  if a section needs more),
- teaches one idea per exercise: a prompt, a *your turn* cell, then an answer cell that ends in
  `assert` checks,
- is executed by CI (`.github/workflows/notebooks.yml`) with `python tools/run_notebooks.py notebooks`.

Run them locally the same way:

    python tools/run_notebooks.py notebooks/02

`python tools/build.py content _site` and `python tools/check_diagrams.py content` still have to pass.
