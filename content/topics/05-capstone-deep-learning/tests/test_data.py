"""The dataset layer: idx reading, the train/val split, normalization."""
import os
import tempfile
import unittest

import numpy as np

from fitcheck import data
from util import make_dataset


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = make_dataset(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_load_shapes_and_dtypes(self):
        d = data.load(self.root)
        self.assertEqual(d["x_train"].shape, (600, 28, 28))
        self.assertEqual(d["y_train"].shape, (600,))
        self.assertEqual(d["x_test"].shape, (100, 28, 28))
        self.assertEqual(d["x_train"].dtype, np.uint8)

    def test_missing_files_raise(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                data.load(empty)

    def test_read_idx_rejects_junk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "junk.gz")
            import gzip

            with gzip.open(path, "wb") as f:
                f.write(b"not an idx file")
            with self.assertRaises(ValueError):
                data.read_idx(path)

    def test_split_is_disjoint_and_complete(self):
        d = data.load(self.root)
        xtr, ytr, xva, yva = data.split(d["x_train"], d["y_train"], val=120, seed=0)
        self.assertEqual(len(xtr) + len(xva), 600)
        self.assertEqual(len(ytr), len(xtr))
        self.assertEqual(len(yva), 120)
        # same seed, same split; a different seed moves the held-out rows
        again = data.split(d["x_train"], d["y_train"], val=120, seed=0)
        other = data.split(d["x_train"], d["y_train"], val=120, seed=1)
        self.assertTrue(np.array_equal(xva, again[2]))
        self.assertFalse(np.array_equal(xva, other[2]))

    def test_normalize_has_zero_mean_unit_std(self):
        d = data.load(self.root)
        mean, std = data.stats(d["x_train"])
        x = data.normalize(d["x_train"], mean, std)
        self.assertEqual(x.dtype, np.float32)
        self.assertAlmostEqual(float(x.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(x.std()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
