"""A small decoder-only transformer: RMSNorm, RoPE, SwiGLU, grouped-query attention, KV cache."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 512
    n_layer: int = 2
    n_head: int = 4
    n_kv_head: int = 2
    d_model: int = 64
    d_ff: int = 0
    max_seq: int = 128
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self):
        if not self.d_ff:
            self.d_ff = 4 * self.d_model
        if self.d_model % self.n_head or self.n_head % self.n_kv_head:
            raise ValueError("need d_model % n_head == 0 and n_head % n_kv_head == 0")


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_tables(positions, head_dim, base=10000.0):
    """cos, sin of shape [B, T, head_dim/2] for integer positions [B, T]."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    ang = positions.float()[..., None] * inv
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: [B, H, T, D]; cos/sin: [B, T, D/2]. Rotates consecutive (even, odd) pairs."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None], sin[:, None]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h, self.kh = cfg.n_head, cfg.n_kv_head
        self.d, self.hd = cfg.d_model, cfg.d_model // cfg.n_head
        self.q_proj = nn.Linear(self.d, self.h * self.hd, bias=False)
        self.k_proj = nn.Linear(self.d, self.kh * self.hd, bias=False)
        self.v_proj = nn.Linear(self.d, self.kh * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, self.d, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, past=None, key_mask=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kh, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kh, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        kv = (k, v)
        k = k.repeat_interleave(self.h // self.kh, dim=1)
        v = v.repeat_interleave(self.h // self.kh, dim=1)
        att = q @ k.transpose(-2, -1) / math.sqrt(self.hd)
        if T > 1:  # causal mask, offset by the cached prefix
            att = att.masked_fill(~torch.ones(T, att.shape[-1], dtype=torch.bool, device=x.device)
                                 .tril(diagonal=att.shape[-1] - T), float("-inf"))
        if key_mask is not None:
            # a query may always see itself, so padded rows never softmax over all -inf
            diag = torch.zeros(T, att.shape[-1], dtype=torch.bool, device=x.device)
            diag[torch.arange(T), torch.arange(att.shape[-1] - T, att.shape[-1])] = True
            att = att.masked_fill(~(key_mask[:, None, None, :] | diag), float("-inf"))
        att = F.softmax(att, dim=-1)
        if not self.training:
            self.last_att = att.detach()
        y = F.dropout(att, self.dropout, self.training) @ v
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1)), kv


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x):
        return F.dropout(self.down(F.silu(self.gate(x)) * self.up(x)), self.dropout, self.training)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, past=None, key_mask=None):
        a, kv = self.attn(self.norm1(x), cos, sin, past, key_mask)
        x = x + F.dropout(a, self.dropout, self.training)
        return x + self.mlp(self.norm2(x)), kv


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def _run(self, idx, past=None, use_cache=False, positions=None, key_mask=None):
        B, T = idx.shape
        if positions is None:
            start = past[0][0].shape[2] if past is not None else 0
            positions = torch.arange(start, start + T, device=idx.device).expand(B, T)
        cos, sin = rope_tables(positions, self.cfg.d_model // self.cfg.n_head)
        x = self.tok_emb(idx)
        hidden = [x]
        new_past = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, cos, sin, past[i] if past is not None else None, key_mask)
            hidden.append(x)
            if use_cache:
                new_past.append(kv)
        x = self.norm_f(x)
        hidden.append(x)
        return self.lm_head(x), (new_past if use_cache else None), hidden

    def forward(self, idx, past=None, use_cache=False, positions=None, key_mask=None):
        logits, new_past, _ = self._run(idx, past, use_cache, positions, key_mask)
        return logits, new_past

    def hidden_states(self, idx):
        return self._run(idx)[2]

    def n_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.lm_head.weight.numel()
        return n
