# 112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

How the attention mechanism — the per-head score computation, the softmax, the value-weighted sum, and the full transformer block — is expressed in einsum notation instead of `reshape`/`transpose`/`matmul`. Three sources close the loop: Rocktäschel defines the equation string and the 4 einsum calls of the Bahdanau-style attention; the AI Summer derives the chosen K, Q, V decomposition, multi-head, and the two-residual transformer block; Bendersky does the fully vectorized NumPy version, including the einsum transcription `np.einsum("bhqd,bhkd->bhqk", q, k)` for the kq score matrix. The single fact: attention scores are an equation string `'b i d , b j d -> b i j'` (scaled QKᵀ), and the block is closed with `out.transpose(0, 2, 1, 3).reshape(B, N, D) @ Wp`.

## Deep reads

### Source 1: Tim Rocktäschel — Einsum is All you Need (Attention Case Study)
**URL:** https://rockt.ai/2018/04/30/einsum
- "einsum notation is an elegant way to express all of these, as well as complex operations on tensors, using essentially a domain-specific language."
- The equation string: left of `->` are the operand labels; repeated labels are summed; labels in the output define the result shape. Summation sigmas are implicit.
- Rosetta Stone: `ik,kj->ij` = matrix-matrix multiply; `ij->ji` = transpose; `i,i->` = vector dot product; `ijk,ikl->ijl` = batch matmul.
- The 4 attention calls (equations 11–13 of his ICLR 2016 "Reasoning about Entailment with Neural Attention"):
  ```python
  tmp = torch.einsum("ik,kl->il", [ht, Wh]) + torch.einsum("ik,kl->il", [rt1, Wr])
  Mt = F.tanh(torch.einsum("ijk,kl->ijl", [Y, WY]) + tmp.unsqueeze(1).expand_as(Y) + bM)
  at = F.softmax(torch.einsum("ijk,k->ij", [Mt, w]))
  rt = torch.einsum("ijk,ij->ik", [Y, at]) + F.tanh(torch.einsum("ij,jk->ik", [rt1, Wt]) + br)
  ```
  Sampled attention weights: `tensor([[0.1150, 0.0971, 0.5670, 0.1149, 0.1060], [0.0496, 0.0470, 0.3465, 0.1513, 0.4057], [0.0483, 0.5700, 0.0524, 0.2481, 0.0813]])`.
- PyTorch einsum takes a list of operands; does not support diagonal (`torch.einsum('ii->i', ...)`) — Tauᵥ is a real limitation. `opt_einsum` / Tensor Comprehensions optimize the contraction order.

### Source 2: The AI Summer — einsum Self-Attention & Transformer from Scratch
**URL:** https://theaisummer.com/einsum-attention/
- Three reasons for einsum: clean code, batched custom layers, transfer between PyTorch/TensorFlow/NumPy.
- Scaled dot-product steps: one `nn.Linear(dim, dim*3)` then `q, k, v = tuple(rearrange(qkv, 'b t (d k) -> k b t d ', k=3))`; scores `torch.einsum('b i d , b j d -> b i j', q, k) * 1/np.sqrt(dim)`, `masked_fill(mask, -inf)`, `softmax(dim=-1)`; output `torch.einsum('b i j , b j d -> b i d', attention, v)`.
- Multi-head: linear into `dim_head * heads * 3`, then `q, k, v = tuple(rearrange(qkv, 'b t (d k h) -> k b h t d ', k=3, h=self.heads))`; per-head scores `torch.einsum('b h i d , b h j d -> b h i j', q, k)*scale`; per-head value multiply `torch.einsum('b h i j , b h j d -> b h i d', attention, v)`; re-compose `out = rearrange(out, "b h t d -> b t (h d)")`; project `self.W_0(out)`.
- Transformer block: `y = norm_1(dropout(mhsa(x, mask)) + x)`; `return norm_2(FFN(y) + y)`. The block is two lines of residual + LayerNorm + FFN.
- Book code: `MultiHeadSelfAttentionAISummer` and `TransformerEncoder` with `nn.ModuleList`.
- Warning from the book: "you have to multiply V in the dimension you apply the softmax" — softmax is along the last axis.

### Source 3: Eli Bendersky — Notes on Implementing Attention (Pure NumPy)
**URL:** https://eli.thegreenplace.net/2025/notes-on-implementing-attention/
- Basic scaled self-attention: `kq = q @ k.T / np.sqrt(k.shape[1])` (N, N); `att = softmax_lastdim(kq)`; `return att @ v` (N, HS).
- Batched: `kq = q @ k.swapaxes(-2, -1) / np.sqrt(k.shape[-1])` (B, N, N) — the only change from the 2D version.
- Multi-head (list): per-head `kq`, masked by `np.where(mask == 0, -np.inf, kq)`, heads concatenated `np.concatenate(head_outs, axis=-1)` then `all_heads @ Wp` → (B, N, D).
- Masked (causal): lower-triangular (N, N) mask; "all gray cells are zero, to ensure that a token doesn't attend to future tokens".
- Fully vectorized: `qkv = x @ W` (B, N, 3*D), `np.split` into q, k, v; reshape `(B, NH, N, HS)` via `q.reshape(B, N, NH, HS).transpose(0, 2, 1, 3)`; `kq = q @ k.swapaxes(-1, -2) / np.sqrt(k.shape[-1])` (B, NH, N, N); output `out.transpose(0, 2, 1, 3).reshape(B, N, D) @ Wp` (B, N, D).
- The einsum transcription for the kq score matrix: `kq = np.einsum("bhqd,bhkd->bhqk", q, k) / np.sqrt(k.shape[-1])`.
- Full tested code in `eliben/deep-learning-samples/tree/main/transformer-attention`.

## The pattern

Attention with einsum collapses into one equation string per stage: `QKᵀ` is `'b i d , b j d -> b i j'` (the score matrix), softmax normalizes the last axis, and `attention @ V` is `'b i j , b j d -> b i d'` (the value-weighted sum). `optimize=True` hands the contraction order to the library; `rearrange` handles the head reshapes that einsum labels don't touch. In NumPy the same computation appears as `q.reshape(B, N, NH, HS).transpose(0, 2, 1, 3)` then `np.einsum("bhqd,bhkd->bhqk", q, k)`.

## What is still missing

- `np.einsum` vs `np.matmul` timings for attention (the BLAS path is `optimize=True` dependent)
- Positional embeddings inside the block (not part of the einsum bookkeeping)
- KV cache and batch pruning (serving topics, out of chain)
- FlashAttention v2/v3 rewriting the memory hierarchy

## Next targets

- A timed benchmark: `torch.einsum('b i d , b j d -> b i j', q, k)` vs `torch.matmul(q, k.transpose(-2, -1))`
- The einsum notation translation of Bendersky's vectorized multi-head, especially the `(B, NH, N, HS)` → output reshape

---

<!-- Continue appending research findings as we go -->
