# Practice notebooks

Runnable practice for the curriculum, one notebook per section.

- One folder per part number: `notebooks/03/` is Part 03, Mathematical Foundations.
- One notebook per section, named with the section's URL slug exactly as it appears in
  `content/tree.json` (for example `notation-functions.ipynb` for the
  "Notation & Functions" section).
- `tools/build.py` looks for `notebooks/<part number>/<section slug>.ipynb`; if the file
  exists, that section on the part page gets an **Open in Colab** badge.
- Every notebook must run top to bottom on a free Colab CPU runtime (GPU only when a
  section really needs it). Exercises print `[ ]` until filled in, and the reference
  answer under each one prints `[x] ... correct`.
- CI executes all notebooks with `nbconvert` (`.github/workflows/notebooks.yml`).
