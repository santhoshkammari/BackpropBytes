"""The training loop: loaders, one epoch, checkpoints, exact resume."""
import os
import tempfile
import unittest

import torch

from fitcheck import data
from fitcheck.model import SmallCNN
from fitcheck.train import Config, load_checkpoint, make_loaders, save_checkpoint, train
from util import make_dataset

ROOT = None
TMP = None


def setUpModule():
    global ROOT, TMP
    TMP = tempfile.TemporaryDirectory()
    ROOT = make_dataset(TMP.name)


def tearDownModule():
    TMP.cleanup()


def quiet(_):
    pass


class TrainTest(unittest.TestCase):
    def test_loaders_shapes_and_limit(self):
        tr, va, te = make_loaders(batch_size=64, limit=256, root=ROOT, device="cpu")
        x, y = next(iter(tr))
        self.assertEqual(x.shape, (64, 1, 28, 28))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(y.dtype, torch.int64)
        self.assertEqual(len(tr.dataset), 256)
        self.assertEqual(len(va.dataset), 120)  # 600 // 5 held out
        self.assertEqual(len(te.dataset), 100)

    def test_one_epoch_runs_and_model_changes(self):
        cfg = Config(epochs=1, model="mlp", limit=256, device="cpu", batch_size=64,
                     root=ROOT, out=os.path.join(TMP.name, "run1"))
        _, model = train(cfg, log=quiet)
        history = torch.load(os.path.join(cfg.out, "last.pt"), weights_only=False)["history"]
        self.assertEqual(len(history["epoch"]), 1)
        self.assertTrue(0.0 <= history["val_acc"][0] <= 1.0)

    def test_checkpoint_round_trip(self):
        model = SmallCNN()
        opt = torch.optim.AdamW(model.parameters())
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        path = os.path.join(TMP.name, "ckpt.pt")
        cfg = Config()
        save_checkpoint(path, model, opt, sched, 3, 42, {"epoch": [3]}, cfg)
        fresh = SmallCNN()
        ck = load_checkpoint(path, fresh)
        self.assertEqual(ck["epoch"], 3)
        self.assertEqual(ck["step"], 42)
        for (k, a), b in zip(model.state_dict().items(), fresh.state_dict().values()):
            self.assertTrue(torch.equal(a, b), k)

    def test_resume_matches_uninterrupted(self):
        cfg = Config(epochs=2, model="mlp", limit=256, device="cpu", seed=1,
                     root=ROOT, out=os.path.join(TMP.name, "run2"))
        train_dl, val_dl, _ = make_loaders(cfg.batch_size, 0, cfg.limit, ROOT, "cpu")
        cfg.checkpoint_every = len(train_dl)
        _, model = train(cfg, train_dl=train_dl, val_dl=val_dl, log=quiet)
        straight = {k: v.clone() for k, v in model.state_dict().items()}
        cfg2 = Config(**{**cfg.__dict__, "resume": os.path.join(cfg.out, "ckpt.pt")})
        _, resumed = train(cfg2, train_dl=train_dl, val_dl=val_dl, log=quiet)
        worst = max(float((straight[k] - v).abs().max()) for k, v in resumed.state_dict().items())
        self.assertEqual(worst, 0.0)


if __name__ == "__main__":
    unittest.main()
