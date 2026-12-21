"""Capstone starter for part 03. Fill in one milestone at a time.

Run from content/projects/03-math-capstone (so data/housing.csv resolves):
    python download_data.py
    python starter/capstone.py
Each function raises NotImplementedError until you write it. The done-checks
and the rubric are in the guide: content/deepdives/capstone-03/.
"""
import json
import pathlib
import sys

import numpy as np

import data

OUT = pathlib.Path(__file__).resolve().parent / "results"


def m0_data_card(path="data/housing.csv"):
    """Given: the one split and the shape checks. Write the data card."""
    X, y = data.load(path)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data.split(X, y)
    assert Xtr.shape == (12384, 8) and Xva.shape == Xte.shape == (4128, 8)
    Ztr = data.standardize(Xtr, Xtr)
    assert np.allclose(Ztr.mean(0), 0) and np.allclose(Ztr.std(0), 1)
    OUT.mkdir(exist_ok=True)
    card = {
        "n": int(len(y)),
        "target_at_cap": int((y == y.max()).sum()),
        # TODO: feature ranges, missing counts, what you do with capped rows and missing bedrooms
    }
    (OUT / "data_card.json").write_text(json.dumps(card, indent=1) + "\n")
    return Xtr, ytr, Xva, yva, Xte, yte


def m1_structure(Ztr):
    """Covariance, eigenvalues, SVD, k for 90% variance, reconstruction error."""
    raise NotImplementedError


def m2_models(Ztr, ytr, Zva, yva):
    """Normal equations, QR, gradient check, gradient descent, ridge + CV, expansion."""
    raise NotImplementedError


def m3_probability(A, ytr):
    """Gaussian MLE, log-likelihood, entropy, KL, Fisher information."""
    raise NotImplementedError


def m4_bayes(A, ytr, Ate, yte):
    """Normal-Inverse-Gamma posterior, credible interval, predictive coverage, evidence."""
    raise NotImplementedError


def m5_inference(Ztr, ytr, Zva, yva, Zte, yte):
    """Paired holdout differences, two tests, bootstrap interval, power, BH."""
    raise NotImplementedError


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/housing.csv"
    Xtr, ytr, Xva, yva, Xte, yte = m0_data_card(path)
    Ztr, Zva, Zte = data.standardize(Xtr, Xtr), data.standardize(Xtr, Xva), data.standardize(Xtr, Xte)
    m1_structure(Ztr)
    m2_models(Ztr, ytr, Zva, yva)
    m3_probability(np.column_stack([np.ones(len(Ztr)), Ztr]), ytr)
    m4_bayes(np.column_stack([np.ones(len(Ztr)), Ztr]), ytr,
             np.column_stack([np.ones(len(Zte)), Zte]), yte)
    m5_inference(Ztr, ytr, Zva, yva, Zte, yte)


if __name__ == "__main__":
    main()
