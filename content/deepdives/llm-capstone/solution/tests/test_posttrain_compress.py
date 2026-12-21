import math

import torch

from tinylm.compress import (dequantize_int8, distill, model_bytes, prune_, quantize_int8,
                             quantize_model_, sparsity)
from tinylm.data import make_sft_pairs, sft_example
from tinylm.model import GPT
from tinylm.posttrain import (apply_lora, dpo_loss, lora_parameters, merge_lora, sft_loss,
                              sft_train)


def test_lora_is_a_small_fraction(model):
    total = model.n_params()
    apply_lora(model)
    trainable = sum(p.numel() for p in lora_parameters(model))
    assert 0 < trainable < 0.05 * total
    assert all(not p.requires_grad for n, p in model.named_parameters() if n.endswith("weight"))


def test_merge_lora_is_exact(model, cfg):
    apply_lora(model)
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "B"):
                m.B.normal_()
    x = torch.randint(0, cfg.vocab_size, (1, 6))
    before = model(x)[0]
    merge_lora(model)
    assert (before - model(x)[0]).abs().max() < 1e-5


def test_sft_reduces_loss(model, tok, stories):
    examples = [sft_example(tok, p, block=64) for p in make_sft_pairs(stories, 6)]
    apply_lora(model)
    history = sft_train(model, examples, steps=40, lr=3e-3)
    assert sum(history[-5:]) / 5 < sum(history[:5]) / 5
    assert sft_loss(model, examples) < math.log(tok.vocab_size)


def test_dpo_loss_math():
    loss, chosen, rejected = dpo_loss(torch.tensor([-1.0]), torch.tensor([-2.0]),
                                     torch.tensor([-1.5]), torch.tensor([-1.5]), beta=0.1)
    assert abs(loss.item() + math.log(torch.sigmoid(torch.tensor(0.1)).item())) < 1e-6
    assert abs(chosen.item() - 0.05) < 1e-6
    assert abs(rejected.item() + 0.05) < 1e-6


def test_quantization_error_bound_and_size():
    w = torch.randn(8, 16)
    q, scale = quantize_int8(w)
    err = (w - dequantize_int8(q, scale)).abs()
    assert (err <= scale / 2 + 1e-6).all()
    assert err.max() > 0
    assert q.element_size() == 1 and w.element_size() == 4


def test_quantize_model_simulates_int8(model):
    before = model_bytes(model)
    stats = quantize_model_(model)
    assert stats["quantized_params"] > 0
    assert stats["packed_bytes"] < before
    assert model_bytes(model) == before          # int8 is simulated by dequantising into fp32
    assert sparsity(model) < 0.05                 # a few tiny weights round to zero


def test_prune_sparsity(cfg):
    torch.manual_seed(0)
    model = GPT(cfg)
    prune_(model, 0.5)
    assert abs(sparsity(model) - 0.5) < 0.02


def test_distillation_improves(cfg):
    torch.manual_seed(0)
    teacher = GPT(cfg)
    torch.manual_seed(1)
    student = GPT(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (4000,))
    losses = distill(student, teacher, tokens, steps=30, lr=3e-3)
    assert sum(losses[-5:]) / 5 < 0.8 * sum(losses[:5]) / 5
