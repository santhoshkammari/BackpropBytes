# Notebooks

One runnable Jupyter notebook per section of a part.

## Layout

`notebooks/<part number>/<section number>-<section slug>.ipynb`

- `<part number>` is the two-digit part number (`07`).
- `<section number>` is the 1-based position of the section inside that part, in the
  same order as `content/todos.md`.
- The slug matches the section anchor on the part page.

`tools/build.py` looks each notebook up by that name and puts an "Open in Colab"
badge under the section heading on the part page. There is no list to edit: move a
notebook and its badge moves with it.

## Running

Every notebook runs top to bottom on a free Colab CPU runtime, with no downloads
and no GPU.

```bash
pip install -r notebooks/requirements.txt
python -m nbconvert --to notebook --execute notebooks/07/01-*.ipynb --output-dir /tmp/nb
```

`.github/workflows/notebooks.yml` executes every notebook on push and pull request,
so a notebook that does not run cannot merge.

## Writing one

- Self-contained: generate the data in the notebook, never download a dataset.
- Small: a few seconds of CPU per notebook.
- Exercises end in a `check(...)` call, and the answer sits in a collapsed
  `<details>` block.
- The notebook must execute cleanly exactly as shipped; CI enforces it.
