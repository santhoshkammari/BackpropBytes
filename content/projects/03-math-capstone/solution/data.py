"""M0: load California Housing, split once, standardize with training statistics only.

The eight features match scikit-learn's loader. Four of them (average rooms,
bedrooms, occupancy and population) have heavy right tails, so we take log1p
before anything else: without it a handful of resort districts own the variance
and every later number. The transform is fixed and documented, not tuned.
"""
import numpy as np
import pandas as pd

FEATURES = ["MedInc", "HouseAge", "log AveRooms", "log AveBedrms", "log Pop", "log AveOccup",
            "Latitude", "Longitude"]
TARGET = "median_house_value"


def load(path):
    df = pd.read_csv(path)
    df = df.fillna(df.median(numeric_only=True))
    rooms = df.total_rooms / df.households
    bedrms = df.total_bedrooms / df.households
    occup = df.population / df.households
    X = np.column_stack([df.median_income, df.housing_median_age, np.log1p(rooms),
                         np.log1p(bedrms), np.log1p(df.population), np.log1p(occup),
                         df.latitude, df.longitude]).astype(float)
    y = df[TARGET].to_numpy(float) / 100_000  # dollars -> $100k, the unit of the dataset
    return X, y


def split(X, y, seed=0):
    """60/20/20 train/validation/test. The test pair is opened once, at the end."""
    idx = np.random.default_rng(seed).permutation(len(y))
    a, b = int(0.6 * len(y)), int(0.8 * len(y))
    cut = lambda part: (X[part], y[part])
    return cut(idx[:a]), cut(idx[a:b]), cut(idx[b:])


def standardize(X_train, X):
    """Centre and scale with the training column means and standard deviations."""
    mu, sd = X_train.mean(0), X_train.std(0)
    return (X - mu) / sd
