"""Fashion-MNIST from the raw idx files, as NumPy arrays.

Nothing here imports torch, so the same loader feeds the NumPy milestone and the
PyTorch one. Download the four gz files once (links on the capstone page) into
<root>/FashionMNIST/raw, the layout torchvision uses, or pass the raw dir itself.
"""
import gzip
import os
import struct

import numpy as np

CLASSES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)

FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


def read_idx(path):
    """Read one idx file into a uint8 array: (n, rows, cols) for images, (n,) for labels."""
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic == 0x803:
            rows, cols = struct.unpack(">II", f.read(8))
            return np.frombuffer(f.read(), np.uint8).reshape(n, rows, cols)
        if magic == 0x801:
            return np.frombuffer(f.read(), np.uint8)
        raise ValueError(f"{path}: not an idx image or label file (magic {magic:#x})")


def raw_dir(root):
    """Find the directory holding the four idx files."""
    for cand in (os.path.join(root, "FashionMNIST", "raw"), root):
        if all(os.path.exists(os.path.join(cand, f)) for f in FILES.values()):
            return cand
    raise FileNotFoundError(f"Fashion-MNIST idx files not under {root} - see the dataset section of the capstone page")


def load(root):
    """Return {'x_train', 'y_train', 'x_test', 'y_test'} as uint8 arrays."""
    raw = raw_dir(root)
    return {k: read_idx(os.path.join(raw, name)) for k, name in FILES.items()}


def split(x, y, val=10_000, seed=0):
    """Hold out `val` examples of the training set; returns (xtr, ytr, xva, yva)."""
    idx = np.random.default_rng(seed).permutation(len(x))
    va, tr = idx[:val], idx[val:]
    return x[tr], y[tr], x[va], y[va]


def as_float(x):
    """uint8 pixels -> float32 in [0, 1]."""
    return x.astype(np.float32) / 255.0


def stats(x):
    """Mean and std of a uint8 image set, for normalization."""
    f = as_float(x)
    return float(f.mean()), float(f.std())


def normalize(x, mean, std):
    return (as_float(x) - mean) / std
