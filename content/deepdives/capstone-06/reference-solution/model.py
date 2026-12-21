"""A tiny GPT (RMSNorm, RoPE or learned positions, GQA, KV cache) + an LSTM baseline."""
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
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_cache(seq_len, head_dim, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    freqs = torch.outer(torch.arange(seq_len).float(), inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs (x0, x1), (x2, x3), ... so q.k depends on position difference."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads=None, dropout=0.0, use_sdpa=True):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        assert n_heads % self.n_kv_heads == 0
        self.head_dim = d_model // n_heads
        self.use_sdpa = use_sdpa
        self.dropout = dropout
        self.q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.cache = None

    def reset_cache(self):
        self.cache = None

    def forward(self, x, cos=None, sin=None, use_cache=False):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if cos is not None:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if use_cache:
            if self.cache is not None:
                if T > 1:
                    raise ValueError("reference cache supports one token at a time after prefill")
                k = torch.cat([self.cache[0], k], dim=2)
                v = torch.cat([self.cache[1], v], dim=2)
            self.cache = (k, v)
        S = k.size(2)
        if self.n_kv_heads != self.n_heads:  # GQA: share each kv head across a group
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=(T > 1), dropout_p=self.dropout if self.training else 0.0
            )
        else:
            att = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
            mask = torch.triu(torch.ones(T, S, dtype=torch.bool, device=x.device), diagonal=S - T + 1)
            att = att.masked_fill(mask, float("-inf")).softmax(-1)
            y = att @ v
        return self.o(y.transpose(1, 2).contiguous().view(B, T, -1))


class MLP(nn.Module):
    def __init__(self, d_model, dropout=0.0):
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.proj = nn.Linear(4 * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, dropout, use_sdpa):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = Attention(d_model, n_heads, n_kv_heads, dropout, use_sdpa)
        self.norm2 = RMSNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x, cos=None, sin=None, use_cache=False):
        x = x + self.attn(self.norm1(x), cos, sin, use_cache)
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=None,
                 block_size=128, dropout=0.0, pos_encoding="rope", use_sdpa=True, tie_embeddings=True):
        super().__init__()
        self.block_size = block_size
        self.pos_encoding = pos_encoding
        self.tok = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, n_kv_heads, dropout, use_sdpa) for _ in range(n_layers)
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.head.weight = self.tok.weight
        if pos_encoding == "learned":
            self.pos = nn.Embedding(block_size, d_model)
        elif pos_encoding == "rope":
            cos, sin = rope_cache(block_size, d_model // n_heads)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        else:
            raise ValueError(pos_encoding)
        self.n_cached = 0
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def reset_cache(self):
        self.n_cached = 0
        for b in self.blocks:
            b.attn.reset_cache()

    def forward(self, idx, use_cache=False):
        B, T = idx.shape
        assert T + self.n_cached <= self.block_size, "sequence longer than block_size"
        x = self.tok(idx)
        if self.pos_encoding == "learned":
            pos = torch.arange(self.n_cached, self.n_cached + T, device=idx.device)
            x = x + self.pos(pos)
        x = self.drop(x)
        cos = sin = None
        if self.pos_encoding == "rope":
            cos = self.cos[self.n_cached : self.n_cached + T]
            sin = self.sin[self.n_cached : self.n_cached + T]
        for block in self.blocks:
            x = block(x, cos, sin, use_cache)
        if use_cache:
            self.n_cached += T
        return self.head(self.norm(x))


class RNNLM(nn.Module):
    """The baseline the transformer has to beat: embedding -> LSTM -> vocab head."""

    def __init__(self, vocab_size, d_model=128, hidden=256, n_layers=1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.rnn = nn.LSTM(d_model, hidden, n_layers, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, use_cache=False):
        out, _ = self.rnn(self.tok(idx))
        return self.head(out)


def build_model(kind, vocab_size, cfg):
    if kind == "rnn":
        return RNNLM(vocab_size, cfg.get("d_model", 128), cfg.get("hidden", 256), cfg.get("n_layers", 1))
    return GPT(
        vocab_size,
        d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 4),
        n_heads=cfg.get("n_heads", 4),
        n_kv_heads=cfg.get("n_kv_heads"),
        block_size=cfg.get("block_size", 128),
        dropout=cfg.get("dropout", 0.0),
        pos_encoding=cfg.get("pos_encoding", "rope"),
        use_sdpa=cfg.get("use_sdpa", True),
        tie_embeddings=cfg.get("tie_embeddings", True),
    )
