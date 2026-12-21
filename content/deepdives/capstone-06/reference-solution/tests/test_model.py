"""Property tests for the capstone model. Run: pytest tests/ -q (or python tests/test_model.py)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import GPT, Attention, apply_rope, rope_cache  # noqa: E402
from sample import filter_logits  # noqa: E402


def tiny(**kw):
    cfg = dict(vocab_size=17, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, block_size=32)
    cfg.update(kw)
    return GPT(**cfg).eval()


def test_causal_mask_hides_the_future():
    model = tiny()
    idx = torch.randint(0, 17, (1, 10))
    changed = idx.clone()
    changed[:, 6:] = torch.randint(0, 17, (1, 4))
    with torch.no_grad():
        a, b = model(idx), model(changed)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6), "past logits moved when future tokens changed"
    assert not torch.allclose(a[:, 6:], b[:, 6:])


def test_kv_cache_matches_full_forward():
    model = tiny()
    idx = torch.randint(0, 17, (1, 12))
    with torch.no_grad():
        full = model(idx)
        model.reset_cache()
        out = model(idx[:, :6], use_cache=True)
        assert torch.allclose(out, full[:, :6], atol=1e-5)
        for t in range(6, 12):
            out = model(idx[:, t : t + 1], use_cache=True)
            assert torch.allclose(out[:, 0], full[:, t], atol=1e-5), f"cache mismatch at {t}"


def test_rope_depends_only_on_relative_position():
    cos, sin = rope_cache(16, 8)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    m, n, shift = 3, 1, 5
    a = (apply_rope(q, cos[m : m + 1], sin[m : m + 1]) @ apply_rope(k, cos[n : n + 1], sin[n : n + 1]).transpose(-1, -2))
    b = (
        apply_rope(q, cos[m + shift : m + shift + 1], sin[m + shift : m + shift + 1])
        @ apply_rope(k, cos[n + shift : n + shift + 1], sin[n + shift : n + shift + 1]).transpose(-1, -2)
    )
    assert torch.allclose(a, b, atol=1e-5)


def test_gqa_and_mqa_shapes():
    x = torch.randn(2, 7, 16)
    for kv in (4, 2, 1):
        y = Attention(16, 4, kv).eval()(x)
        assert y.shape == x.shape


def test_sdpa_matches_manual_attention():
    manual = Attention(16, 4, 2, use_sdpa=False).eval()
    fast = Attention(16, 4, 2, use_sdpa=True).eval()
    fast.load_state_dict(manual.state_dict())
    x = torch.randn(2, 9, 16)
    with torch.no_grad():
        assert torch.allclose(manual(x), fast(x), atol=1e-5)


def test_top_k_one_is_greedy():
    logits = torch.randn(17)
    filtered = filter_logits(logits.clone(), top_k=1)
    assert filtered.argmax() == logits.argmax()
    assert filtered.softmax(-1).max() > 0.99


def test_param_count_is_the_sum_of_tensors():
    model = tiny()
    assert model.n_params() == sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
