# Part 04 capstone: reference solution

Runs the whole capstone on the UCI Bank Marketing data and writes `results.md`, the numbers quoted on the capstone page.

```bash
pip install -r requirements.txt
python run.py            # downloads bank-full.csv once (about 4 MB), then runs
python run.py --quick    # skips kNN, the slowest model
python run.py --csv bank-full.csv
```

Needs Python 3.10+ and about half a minute on a laptop. Tested with scikit-learn 1.8, pandas 3.0 and numpy 2.3.

The data is [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), CC BY 4.0:
S. Moro, P. Cortez and P. Rita, *A data-driven approach to predict the success of bank telemarketing*,
Decision Support Systems 62 (2014) 22-31.
