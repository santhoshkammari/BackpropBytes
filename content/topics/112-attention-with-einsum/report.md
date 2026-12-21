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

<figure class="dg">
<svg viewBox="0 0 420 224" role="img" aria-label="Transformer block in two rows. Row 1: x goes through MHSA and dropout, x is added back by a residual line, then norm_1 gives y. Row 2: y goes through FFN, y is added back, then norm_2 gives the output."><title>Transformer block in two rows. Row 1: x goes through MHSA and dropout, x is added back by a residual line, then norm_1 gives y. Row 2: y goes through FFN, y is added back, then norm_2 gives the output.</title><desc>Each half of the block is a sublayer, a residual add of its input, then a LayerNorm.</desc>
<defs><marker id="d123aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d123ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="75">x</text>
<path class="ln" d="M32,70 H58" marker-end="url(#d123aa)"/>
<rect class="bxa" x="60" y="56" width="52" height="28" rx="4"/>
<text class="s mono" x="86" y="74.32" text-anchor="middle">MHSA</text>
<path class="ln" d="M112,70 H130" marker-end="url(#d123aa)"/>
<rect class="bx" x="132" y="56" width="66" height="28" rx="4"/>
<text class="s mono" x="165" y="74.32" text-anchor="middle">dropout</text>
<path class="ln" d="M198,70 H216" marker-end="url(#d123aa)"/>
<circle class="bxa" cx="229" cy="70" r="11"/>
<text class="mono" x="229" y="75" text-anchor="middle">+</text>
<path class="ln" d="M240,70 H258" marker-end="url(#d123aa)"/>
<rect class="bx" x="260" y="56" width="60" height="28" rx="4"/>
<text class="s mono" x="290" y="74.32" text-anchor="middle">norm_1</text>
<path class="ln" d="M320,70 H338" marker-end="url(#d123aa)"/>
<text class="mono" x="344" y="75">y</text>
<path class="la" d="M44,70 V36 H229 V57" marker-end="url(#d123ab)"/>
<text class="s mono m" x="20" y="112">y = norm_1(dropout(mhsa(x)) + x)</text>
<text class="mono" x="20" y="175">y</text>
<path class="ln" d="M32,170 H58" marker-end="url(#d123aa)"/>
<rect class="bxa" x="60" y="156" width="52" height="28" rx="4"/>
<text class="s mono" x="86" y="174.32" text-anchor="middle">FFN</text>
<path class="ln" d="M112,170 H130" marker-end="url(#d123aa)"/>
<circle class="bxa" cx="143" cy="170" r="11"/>
<text class="mono" x="143" y="175" text-anchor="middle">+</text>
<path class="ln" d="M154,170 H172" marker-end="url(#d123aa)"/>
<rect class="bx" x="174" y="156" width="60" height="28" rx="4"/>
<text class="s mono" x="204" y="174.32" text-anchor="middle">norm_2</text>
<path class="ln" d="M234,170 H252" marker-end="url(#d123aa)"/>
<text class="mono" x="258" y="175">out</text>
<path class="la" d="M44,170 V136 H143 V157" marker-end="url(#d123ab)"/>
<text class="s mono m" x="20" y="212">out = norm_2(FFN(y) + y)</text>
</svg>
<figcaption>Each half of the block is a sublayer, a residual add of its input, then a LayerNorm.</figcaption>
</figure>

- Book code: `MultiHeadSelfAttentionAISummer` and `TransformerEncoder` with `nn.ModuleList`.
- Warning from the book: "you have to multiply V in the dimension you apply the softmax" — softmax is along the last axis.

### Source 3: Eli Bendersky — Notes on Implementing Attention (Pure NumPy)
**URL:** https://eli.thegreenplace.net/2025/notes-on-implementing-attention/
- Basic scaled self-attention: `kq = q @ k.T / np.sqrt(k.shape[1])` (N, N); `att = softmax_lastdim(kq)`; `return att @ v` (N, HS).
- Batched: `kq = q @ k.swapaxes(-2, -1) / np.sqrt(k.shape[-1])` (B, N, N) — the only change from the 2D version.
- Multi-head (list): per-head `kq`, masked by `np.where(mask == 0, -np.inf, kq)`, heads concatenated `np.concatenate(head_outs, axis=-1)` then `all_heads @ Wp` → (B, N, D).
- Masked (causal): lower-triangular (N, N) mask; "all gray cells are zero, to ensure that a token doesn't attend to future tokens".
- Fully vectorized: `qkv = x @ W` (B, N, 3*D), `np.split` into q, k, v; reshape `(B, NH, N, HS)` via `q.reshape(B, N, NH, HS).transpose(0, 2, 1, 3)`; `kq = q @ k.swapaxes(-1, -2) / np.sqrt(k.shape[-1])` (B, NH, N, N); output `out.transpose(0, 2, 1, 3).reshape(B, N, D) @ Wp` (B, N, D).

<figure class="dg">
<svg viewBox="0 0 420 384" role="img" aria-label="Shape flow of vectorized multi-head attention. x (B, N, D) times W then split gives q, k, v of shape (B, N, D). Reshape and transpose give (B, NH, N, HS). einsum bhqd,bhkd-&gt;bhqk divided by root HS gives scores (B, NH, N, N). Softmax then times v gives (B, NH, N, HS). transpose and reshape give (B, N, D), and times Wp gives the output (B, N, D)."><title>Shape flow of vectorized multi-head attention. x (B, N, D) times W then split gives q, k, v of shape (B, N, D). Reshape and transpose give (B, NH, N, HS). einsum bhqd,bhkd-&gt;bhqk divided by root HS gives scores (B, NH, N, N). Softmax then times v gives (B, NH, N, HS). transpose and reshape give (B, N, D), and times Wp gives the output (B, N, D).</title><desc>Heads become their own axis NH for the score einsum, then move back and merge into D before the output projection.</desc>
<defs><marker id="d123ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Vectorized multi-head attention</text>
<rect class="bx" x="20" y="34" width="180" height="28" rx="4"/>
<text class="s mono" x="110" y="52.32" text-anchor="middle">x (B, N, D)</text>
<path class="ln" d="M110,64 V82" marker-end="url(#d123ba)"/>
<text class="s mono m" x="122" y="78">x @ W → (B, N, 3D), np.split</text>
<rect class="bx" x="20" y="84" width="180" height="28" rx="4"/>
<text class="s mono" x="110" y="102.32" text-anchor="middle">q, k, v (B, N, D)</text>
<path class="ln" d="M110,114 V132" marker-end="url(#d123ba)"/>
<text class="s mono m" x="122" y="128">reshape + transpose(0,2,1,3)</text>
<rect class="bxa" x="20" y="134" width="180" height="28" rx="4"/>
<text class="s mono" x="110" y="152.32" text-anchor="middle">q (B, NH, N, HS)</text>
<path class="ln" d="M110,164 V182" marker-end="url(#d123ba)"/>
<text class="s mono m" x="122" y="178">einsum bhqd,bhkd-&gt;bhqk, / √HS</text>
<rect class="bxa" x="20" y="184" width="180" height="28" rx="4"/>
<text class="s mono" x="110" y="202.32" text-anchor="middle">kq (B, NH, N, N)</text>
<path class="ln" d="M110,214 V232" marker-end="url(#d123ba)"/>
<text class="s mono m" x="122" y="228">softmax on last axis, @ v</text>
<rect class="bxa" x="20" y="234" width="180" height="28" rx="4"/>
<text class="s mono" x="110" y="252.32" text-anchor="middle">out (B, NH, N, HS)</text>
<path class="ln" d="M110,264 V282" marker-end="url(#d123ba)"/>
<text class="s mono m" x="122" y="278">transpose(0,2,1,3).reshape(B,N,D)</text>
<rect class="bx" x="20" y="284" width="180" height="28" rx="4"/>
<text class="s mono" x="110" y="302.32" text-anchor="middle">(B, N, D)</text>
<path class="ln" d="M110,314 V332" marker-end="url(#d123ba)"/>
<text class="s mono m" x="122" y="328">@ Wp</text>
<rect class="bxo" x="20" y="334" width="180" height="28" rx="4"/>
<text class="s mono" x="110" y="352.32" text-anchor="middle">(B, N, D)</text>
</svg>
<figcaption>Heads become their own axis NH for the score einsum, then move back and merge into D before the output projection.</figcaption>
</figure>

- The einsum transcription for the kq score matrix: `kq = np.einsum("bhqd,bhkd->bhqk", q, k) / np.sqrt(k.shape[-1])`.
- Full tested code in `eliben/deep-learning-samples/tree/main/transformer-attention`.

## The pattern

Attention with einsum collapses into one equation string per stage: `QKᵀ` is `'b i d , b j d -> b i j'` (the score matrix), softmax normalizes the last axis, and `attention @ V` is `'b i j , b j d -> b i d'` (the value-weighted sum). `optimize=True` hands the contraction order to the library; `rearrange` handles the head reshapes that einsum labels don't touch. In NumPy the same computation appears as `q.reshape(B, N, NH, HS).transpose(0, 2, 1, 3)` then `np.einsum("bhqd,bhkd->bhqk", q, k)`.

<figure class="dg">
<svg viewBox="0 0 360 344" role="img" aria-label="Two einsum stages for one batch item. Stage 1: Q (i, d) and K (j, d) share d, which is summed, giving scores S (i, j). Then scale and softmax over j give A. Stage 2: A (i, j) and V (j, d) share j, which is summed, giving output O (i, d)."><title>Two einsum stages for one batch item. Stage 1: Q (i, d) and K (j, d) share d, which is summed, giving scores S (i, j). Then scale and softmax over j give A. Stage 2: A (i, j) and V (j, d) share j, which is summed, giving output O (i, d).</title><desc>Each stage sums the letter that both inputs share: d for the scores, j for the value-weighted sum.</desc>
<defs><marker id="d123ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono ac" x="180" y="22" text-anchor="middle">'b i d , b j d -&gt; b i j'</text>
<rect class="bxa" x="40" y="40" width="22" height="22"/>
<rect class="bxa" x="62" y="40" width="22" height="22"/>
<rect class="bx" x="40" y="62" width="22" height="22"/>
<rect class="bx" x="62" y="62" width="22" height="22"/>
<rect class="bx" x="40" y="84" width="22" height="22"/>
<rect class="bx" x="62" y="84" width="22" height="22"/>
<text class="l" x="98" y="76" text-anchor="middle">·</text>
<rect class="bxa" x="120" y="40" width="22" height="22"/>
<rect class="bxa" x="142" y="40" width="22" height="22"/>
<rect class="bx" x="120" y="62" width="22" height="22"/>
<rect class="bx" x="142" y="62" width="22" height="22"/>
<rect class="bx" x="120" y="84" width="22" height="22"/>
<rect class="bx" x="142" y="84" width="22" height="22"/>
<path class="ln" d="M172,73 H206" marker-end="url(#d123ca)"/>
<rect class="bxo" x="216" y="40" width="22" height="22"/>
<rect class="bx" x="238" y="40" width="22" height="22"/>
<rect class="bx" x="260" y="40" width="22" height="22"/>
<rect class="bx" x="216" y="62" width="22" height="22"/>
<rect class="bx" x="238" y="62" width="22" height="22"/>
<rect class="bx" x="260" y="62" width="22" height="22"/>
<rect class="bx" x="216" y="84" width="22" height="22"/>
<rect class="bx" x="238" y="84" width="22" height="22"/>
<rect class="bx" x="260" y="84" width="22" height="22"/>
<text class="s mono" x="62" y="124" text-anchor="middle">Q (i, d)</text>
<text class="s mono" x="142" y="124" text-anchor="middle">K (j, d)</text>
<text class="s mono" x="249" y="124" text-anchor="middle">S (i, j)</text>
<text class="s m" x="180" y="146" text-anchor="middle">d shared → summed</text>
<text class="s ac" x="180" y="178" text-anchor="middle">scale, softmax over j → A</text>
<text class="s mono ac" x="180" y="206" text-anchor="middle">'b i j , b j d -&gt; b i d'</text>
<rect class="bxa" x="30" y="222" width="22" height="22"/>
<rect class="bxa" x="52" y="222" width="22" height="22"/>
<rect class="bxa" x="74" y="222" width="22" height="22"/>
<rect class="bx" x="30" y="244" width="22" height="22"/>
<rect class="bx" x="52" y="244" width="22" height="22"/>
<rect class="bx" x="74" y="244" width="22" height="22"/>
<rect class="bx" x="30" y="266" width="22" height="22"/>
<rect class="bx" x="52" y="266" width="22" height="22"/>
<rect class="bx" x="74" y="266" width="22" height="22"/>
<text class="l" x="110" y="258" text-anchor="middle">·</text>
<rect class="bxa" x="132" y="222" width="22" height="22"/>
<rect class="bx" x="154" y="222" width="22" height="22"/>
<rect class="bxa" x="132" y="244" width="22" height="22"/>
<rect class="bx" x="154" y="244" width="22" height="22"/>
<rect class="bxa" x="132" y="266" width="22" height="22"/>
<rect class="bx" x="154" y="266" width="22" height="22"/>
<path class="ln" d="M184,255 H218" marker-end="url(#d123ca)"/>
<rect class="bxo" x="228" y="222" width="22" height="22"/>
<rect class="bx" x="250" y="222" width="22" height="22"/>
<rect class="bx" x="228" y="244" width="22" height="22"/>
<rect class="bx" x="250" y="244" width="22" height="22"/>
<rect class="bx" x="228" y="266" width="22" height="22"/>
<rect class="bx" x="250" y="266" width="22" height="22"/>
<text class="s mono" x="63" y="308" text-anchor="middle">A (i, j)</text>
<text class="s mono" x="154" y="308" text-anchor="middle">V (j, d)</text>
<text class="s mono" x="250" y="308" text-anchor="middle">O (i, d)</text>
<text class="s m" x="180" y="334" text-anchor="middle">j shared → summed</text>
</svg>
<figcaption>Each stage sums the letter that both inputs share: d for the scores, j for the value-weighted sum.</figcaption>
</figure>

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
