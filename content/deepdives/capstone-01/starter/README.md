# Capstone 01 starter: make the data

This folder gives you the messy exports for **Capstone 01: The A/B Test Autopsy** and nothing else. The design is part of the exercise; the guide in the parent folder walks you through it.

## Generate the data

```bash
cd starter
python make_data.py --out data
```

Needs `numpy`. The output is seeded: `--seed 7` (default) writes the same files every time.

```bash
python make_data.py --out data --truth   # also prints the real effects
```

Use `--truth` only after your own numbers are on paper. It prints the probabilities the simulation actually used, per arm and per device.

Small data while you build, full size before you trust an interval:

```bash
python make_data.py --out data --users 1000
python make_data.py --out data --users 24000
```

## What you get

```text
data/
├── events.csv        ~65,600 event rows, UTF-8 with BOM
├── users.csv         24,000 assigned users, latin-1
└── experiments.csv   one row: the window and the planned 50/50 split
```

Column meanings are in the guide (`01-dataset-and-starter`). The files are deliberately dirty: mixed encodings, duplicates, broken timestamps, missing values, orphan users, a refund and a few whales.

## Ground rules

- Do not edit the CSVs by hand. Fix the reader, not the file.
- Every row you drop needs a reason and a count. Keep a reject log.
- `data/` is generated: add it to `.gitignore`.
- Do not read `../solution/` before your own memo exists.

## What you build

A small analysis package of your own, a four-panel figure, four SQL answers, and a one-page memo with a decision. The milestones, the rubric and a reference solution are in the parent guide:

- `01-dataset-and-starter`
- `02-milestones`
- `03-rubric`
- `04-reference-solution`

Requirements for your own code: Python 3.10+, `numpy`, `pandas`, `scipy`, `matplotlib`, `pytest`.
