"""Starter model. Fill the TODOs; keep the shapes in the comments true."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # TODO: x / rms(x) * weight, where rms = sqrt(mean(x^2) + eps)
        raise NotImplementedError


def rope_cache(seq_len, head_dim, base=10000.0):
    """Return cos, sin each (seq_len, head_dim // 2)."""
    # TODO: freqs = outer(arange(seq_len), 1 / base ** (arange(0, head_dim, 2) / head_dim))
    raise NotImplementedError


def apply_rope(x, cos, sin):
    """Rotate pairs of x's last dimension by the angles in cos/sin."""
    # TODO: x[..., ::2] and x[..., 1::2] -> (x1*cos - x2*sin, x1*sin + x2*cos), interleave back
    raise NotImplementedError


class Attention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads=None, use_sdpa=True):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads  # == n_heads: MHA, 1: MQA, in between: GQA
        self.head_dim = d_model // n_heads
        self.use_sdpa = use_sdpa
        # TODO: q, k, v, o projections (k/v smaller when n_kv_heads < n_heads); no bias
        self.cache = None

    def reset_cache(self):
        self.cache = None

    def forward(self, x, cos=None, sin=None, use_cache=False):
        B, T, _ = x.shape
        # TODO: 1. project and reshape to (B, heads, T, head_dim)
        #       2. apply RoPE to q and k when cos is given
        #       3. if use_cache: append k, v to self.cache (keep n_kv_heads, do not repeat)
        #       4. repeat k/v across groups when n_kv_heads != n_heads
        #       5. attention: F.scaled_dot_product_attention(q, k, v, is_causal=...)
        #          and a manual masked-softmax path when use_sdpa is False
        #       6. merge heads, output projection
        raise NotImplementedError


class MLP(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # TODO: Linear(d, 4d), GELU, Linear(4d, d)

    def forward(self, x):
        raise NotImplementedError


class Block(nn.Module):
    """Pre-norm: x + attn(norm(x)); x + mlp(norm(x))."""

    def __init__(self, d_model, n_heads, n_kv_heads, use_sdpa=True):
        super().__init__()
        # TODO

    def forward(self, x, cos=None, sin=None, use_cache=False):
        raise NotImplementedError


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=None,
                 block_size=128, pos_encoding="rope", use_sdpa=True, tie_embeddings=True):
        super().__init__()
        self.block_size = block_size
        self.pos_encoding = pos_encoding
        self.n_cached = 0
        # TODO: token embedding, blocks, final norm, lm head (tie it to the embedding)
        # TODO: learned position embedding OR rope cos/sin buffers, depending on pos_encoding

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def reset_cache(self):
        self.n_cached = 0
        for b in self.blocks:
            b.attn.reset_cache()

    def forward(self, idx, use_cache=False):
        """idx (B, T) int64 -> logits (B, T, vocab_size)."""
        # TODO: embed, add positions, run blocks, final norm, head
        #       when use_cache: slice positions from n_cached and bump n_cached by T
        raise NotImplementedError
