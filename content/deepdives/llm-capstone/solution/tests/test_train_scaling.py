import torch

from tinylm.model import GPT
from tinylm.scaling import fit_power_law, predict
from tinylm.train import load_checkpoint, save_checkpoint, train_lm


def test_training_reduces_loss(cfg):
    torch.manual_seed(0)
    model = GPT(cfg)
    data = torch.randint(0, cfg.vocab_size, (3000,))
    history = train_lm(model, data, steps=30, block=16, batch=4, lr=3e-3)
    assert sum(history["loss"][-5:]) / 5 < history["loss"][0]
    assert history["tokens"] == 30 * 4 * 16


def test_checkpoint_roundtrip(tmp_path, model, cfg):
    path = tmp_path / "m.pt"
    save_checkpoint(model, path, {"note": "hi"})
    other, extra = load_checkpoint(path)
    assert extra["note"] == "hi"
    x = torch.randint(0, cfg.vocab_size, (1, 5))
    assert torch.allclose(model(x)[0], other(x)[0], atol=1e-6)


def test_power_law_recovers_known_curve():
    E, A, alpha = 1.2, 8.0, 0.35
    ns = [1e5, 3e5, 1e6]
    losses = [E + A * n ** -alpha for n in ns]
    fit = fit_power_law(ns, losses)
    assert abs(fit["alpha"] - alpha) < 0.05
    assert abs(fit["E"] - E) < 0.15
    held_out = 3e6
    assert abs(predict(fit, held_out) - (E + A * held_out ** -alpha)) < 0.03


def test_power_law_needs_three_points():
    try:
        fit_power_law([1e6, 2e6], [3.0, 2.8])
    except ValueError:
        return
    raise AssertionError("expected ValueError")
