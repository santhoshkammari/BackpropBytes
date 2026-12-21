"""Shared test helpers: a tiny synthetic Fashion-MNIST so tests need no download."""
import gzip
import os
import struct

import numpy as np


def write_idx(path, arr, image):
    """Write one idx file: images carry (n, rows, cols), labels (n,)."""
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">II", 0x803 if image else 0x801, len(arr)))
        if image:
            f.write(struct.pack(">II", *arr.shape[1:]))
        f.write(arr.tobytes())


def make_dataset(root, n_train=600, n_test=100, seed=0):
    """Write a fake Fashion-MNIST tree under root and return root."""
    raw = os.path.join(root, "FashionMNIST", "raw")
    os.makedirs(raw, exist_ok=True)
    rng = np.random.default_rng(seed)
    files = {
        "train-images-idx3-ubyte.gz": (n_train, True),
        "train-labels-idx1-ubyte.gz": (n_train, False),
        "t10k-images-idx3-ubyte.gz": (n_test, True),
        "t10k-labels-idx1-ubyte.gz": (n_test, False),
    }
    for name, (n, image) in files.items():
        arr = rng.integers(0, 256, (n, 28, 28), dtype=np.uint8) if image else rng.integers(0, 10, n, dtype=np.uint8)
        write_idx(os.path.join(raw, name), arr, image)
    return root
