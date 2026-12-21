# Capstone project for part 03: Mathematical Foundations

The project that goes with the part 03 guide: decide, with evidence, whether a richer regression should ship compared with a linear baseline, on California Housing.

```
content/projects/03-math-capstone/
  download_data.py    # writes data/housing.csv (git-ignored)
  starter/            # your copy: loader, split and milestone stubs
  solution/           # the tested reference solution
```

Run everything from this folder:

```bash
python download_data.py
python starter/capstone.py       # your work
python solution/tests.py         # the reference done-checks
python solution/run.py           # the reference numbers and figures
```

Read the guide first: [Capstone project for part 03](https://santhoshkammari.github.io/BackpropBytes/capstone-03/index.html) (brief, milestones, rubric, reference solution, stretch goals). Only `numpy`, `pandas`, `matplotlib` and `scipy` are needed.
