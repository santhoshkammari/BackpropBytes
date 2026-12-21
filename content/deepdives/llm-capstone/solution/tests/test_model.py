import torch

from tinylm.model import GPT


def random_ids(cfg, b=2, t=7):
    return torch.randint(0, cfg.vocab_size, (b, t))


def test_shapes_and_cache(model, cfg):
    x = random_ids(cfg)
    logits, past = model(x, use_cache=True)
    assert logits.shape == (2, 7, cfg.vocab_size)
    assert len(past) == cfg.n_layer
    assert past[0][0].shape == (2, cfg.n_kv_head, 7, cfg.d_model // cfg.n_head)


def test_causal(model, cfg):
    x = random_ids(cfg)
    a, _ = model(x)
    y = x.clone()
    y[:, -1] = (y[:, -1] + 1) % cfg.vocab_size
    b, _ = model(y)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    assert not torch.allclose(a[:, -1], b[:, -1])


def test_kv_cache_matches_full(model, cfg):
    x = random_ids(cfg)
    full, _ = model(x)
    past = model(x[:, :4], use_cache=True)[1]
    part, _ = model(x[:, 4:], past=past, use_cache=True)
    assert (full[:, 4:] - part).abs().max() < 1e-5


def test_padded_forward_is_finite(model, cfg):
    idx = torch.tensor([[0, 0, 4, 5, 6], [0, 7, 8, 9, 10]])
    keep = idx != 0
    pos = (keep.cumsum(-1) - 1).clamp(min=0)
    logits, _ = model(idx, positions=pos, key_mask=keep)
    assert torch.isfinite(logits).all()


def test_parameter_count(cfg):
    model = GPT(cfg)
    hd = cfg.d_model // cfg.n_head
    per_layer = (cfg.d_model ** 2 + 2 * cfg.n_kv_head * hd * cfg.d_model + cfg.d_model ** 2
                 + 3 * cfg.d_model * cfg.d_ff + 2 * cfg.d_model)
    expected = cfg.vocab_size * cfg.d_model + cfg.n_layer * per_layer + cfg.d_model
    assert model.n_params() == expected
    assert model.n_params(non_embedding=True) == expected - cfg.vocab_size * cfg.d_model


def test_hidden_states(model, cfg):
    hidden = model.hidden_states(random_ids(cfg))
    assert len(hidden) == cfg.n_layer + 2          # embedding, one per block, final norm
    assert hidden[-1].shape == (2, 7, cfg.d_model)
