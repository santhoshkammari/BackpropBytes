# Part 06 Cheat Sheet: Sequence Models & Transformers

The trunk in one line: RNN → LSTM/GRU → seq2seq + attention → Transformer → BERT/GPT → cheap attention → SSM/Mamba → MoE.

## Recurrent models

**The update** — same weights at every step:

```text
h_t = tanh(W_x x_t + W_h h_{t-1} + b)      # tanh keeps h in [-1, 1]
y_t = W_y h_t + b_y
```

- Weight sharing: any length, fixed parameter count.
- BPTT multiplies one Jacobian per step: `∂L/∂h_k = ∂L/∂h_T · Π ∂h_t/∂h_{t-1}`.
- Per-step multiplier 0.9: after 50 steps 0.9⁵⁰ ≈ 0.005. At 1.1: 1.1⁵⁰ ≈ 117 → NaN.
- Vanilla RNNs learn ~10–20 steps, then amnesia. Clip the gradient norm (1.0–5.0); clipping fixes explosion, not vanishing.

**LSTM (1997)**:

```text
f_t = σ(W_f [h_{t-1}, x_t] + b_f)       # forget
i_t = σ(W_i [h_{t-1}, x_t] + b_i)       # input
C̃_t = tanh(W_c [h_{t-1}, x_t] + b_c)    # candidate
C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t        # KEY LINE: additive
o_t = σ(W_o [h_{t-1}, x_t] + b_o)       # output
h_t = o_t ⊙ tanh(C_t)
```

- The `+` is the point: with f ≈ 1 and i ≈ 0, `C_t ≈ C_{t-1}` and its gradient passes unchanged.
- Init the forget bias to 1.0: σ(1) ≈ 0.73 (remember by default) vs σ(0) = 0.5 (lose half at step 0).
- Peepholes let the gates read C_{t-1} too.
- Practice: gradient clipping, orthogonal W_h, truncated BPTT (~100 steps).

**GRU (2014)**:

```text
z_t = σ(W_z [h_{t-1}, x_t])            # update
r_t = σ(W_r [h_{t-1}, x_t])            # reset
h̃_t = tanh(W [r_t ⊙ h_{t-1}, x_t])
h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t
```

- One state, two gates, ~25% fewer parameters than LSTM.
- `z` and `1-z` are coupled: it cannot forget and write independently; LSTM can.
- Start with GRU for speed; switch to LSTM if a long-range gap shows up.

**Bidirectional**: `[h→; h←]` per position, hidden doubles (256 + 256 → 512). Only when the whole sequence is known; never in a generator.

**The bottleneck**: `h_t` needs `h_{t-1}` → no parallel training. That is why recurrence lost.

Mistakes: bidirectional decoder · no clipping · expecting >20-step memory from a vanilla RNN.

## Seq2Seq and the birth of attention

- 2014: encoder RNN → one fixed context vector → decoder RNN. The whole input, however long, must fit that vector.
- Training uses teacher forcing; inference feeds the model's own predictions → exposure bias. Scheduled sampling decays the teacher-forcing ratio from 1.0 toward ~0.5.
- Decoding: greedy · beam search (width 4–10; wider = better MT, more compute, repetitive) · top-k · nucleus/top-p 0.9–0.95 · temperature (0.2–0.5 confident, 1.0+ adventurous).
- Bahdanau (2015), additive, computed before the RNN step:

```text
e_{t,i} = vᵀ tanh(W1 s_{t-1} + W2 h_i)
α_{t,i} = softmax_i(e_{t,i});   c_t = Σ_i α_{t,i} h_i
```

- Luong (2015), multiplicative, after the RNN step: `e = s_tᵀ h_i` (dot product, no extra parameters).
- Every attention mechanism is the same three steps: **score → softmax → weighted sum of values**.
- Alignment map: rows = output tokens, cols = input tokens. Near-diagonal = learned alignment; near-uniform = gave up; one column repeated = repetition loop.
- Attention raised BLEU most where vanilla seq2seq collapsed: sentences longer than 20 tokens.
- Lineage: Sutskever/Cho 2014 → Bahdanau 2015 → Luong 2015 → Vaswani 2017.

Mistakes: teacher forcing with no scheduled sampling · attention before vs after the step mixed up · trusting train loss when exposure bias hides the gap.

## The Transformer

```text
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

- Shapes: X `(B,N,d)` → Q,K,V `(B,N,d)`; per head `d_k = d/h` → `(B,h,N,d_k)`; concat heads → `W_O`.
- Why `√d_k`: a dot product of unit-variance vectors has variance `d_k` (std `√d_k`). With `d_k = 64`, std 8 → softmax saturates → tiny gradients. Scaling restores variance 1.
- Multi-head is the same FLOPs reorganized (512 = 8 × 64): one big matmul then reshape, not 8 small ones.
- Cost is n × n scores: n = 1,000 → 10⁶; n = 100,000 → 10¹⁰.

Position:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

- Sinusoidal: fixed, relative offsets are linear. Learned: cannot extrapolate past max_len. RoPE: rotate q,k by pos·θ_i, so the score depends on (m − n) only.

Block:

```text
# Pre-Norm (GPT-2/3, LLaMA; stable to 100+ layers)
x1 = x  + MHA(LN(x))
x2 = x1 + FFN(LN(x1))

# Post-Norm (2017 original; needs warmup, NaNs without it)
x1 = LN(x  + MHA(x))
x2 = LN(x1 + FFN(x1))
```

- Residual `x + Sub(x)`: the skip is a gradient highway, which is how 96 layers train.
- FFN: `W2·act(W1 x + b1) + b2`, expands 4× (512 → 2048). GELU (BERT/GPT-2) → SwiGLU (LLaMA, PaLM, three matrices). FFN weights hold factual knowledge.
- Decoder block: masked self-attention → cross-attention (Q from decoder, K/V from encoder) → FFN.
- Causal mask: `torch.tril(torch.ones(n,n))`, set masked scores to −∞ before softmax.
- **Most common bug**: a missing or misplaced causal mask. Training loss looks great, inference is garbage. Check that attention weights are lower-triangular.
- Variants: BERT = encoder-only · GPT = decoder-only · T5/BART = encoder-decoder. Decoder-only has dominated since GPT-3.

Code idiom:

```python
scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)   # (B,h,N,N)
scores = scores.masked_fill(mask == 0, float('-inf'))
attn   = F.softmax(scores, dim=-1)
out    = (attn @ V).transpose(1, 2).contiguous().view(B, N, -1)
return self.W_o(out)
```

## BERT vs GPT

| | BERT (encoder) | GPT (decoder) |
|---|---|---|
| mask | bidirectional | causal |
| objective | MLM (fill blanks) | next token |
| strength | understanding | generation |
| adapt | fine-tune + head | prompt, few-shot, fine-tune |
| inference | one pass | one pass per token |
| labels | needed | optional |

- MLM: pick 15%; of those 80% [MASK], 10% random token, 10% unchanged. [MASK] never appears later, random keeps every position honest, unchanged blocks the "looks normal → skip" shortcut. Loss only on selected positions (others labelled −100).
- NSP failed: a random second sentence is usually another topic, so the model learned topic matching. RoBERTa dropped it and improved.
- BERT input = token + segment + position embeddings. WordPiece ~30k vocab, max 512 positions, hidden 768, 12 layers, ~110M parameters. [CLS] is a learned aggregation point.
- Fine-tune: lr 2e-5…5e-5 (1e-4 overwrites pretrained weights, 1e-6 barely adapts), 3 epochs, batch 16.
- GPT: causal attention + cross-entropy on the next token. The prompt is the program.
- Scale: GPT-1 117M → GPT-2 1.5B (13×, 40GB web text, zero-shot) → GPT-3 175B on 300B tokens (~$4.6M, few-shot) → GPT-4 (2023, multimodal; MoE reported, unconfirmed).
- **Chinchilla (2022)**: scale data with parameters, ≈20 tokens/parameter. GPT-3's 175B wanted ≈3.5T tokens, not 300B. Chinchilla 70B on 1.4T beat Gopher 280B on 300B at equal compute.
- Emergence may be a metric artifact (Schaeffer 2023): exact-match jumps, log-likelihood is smooth.
- BERT family: RoBERTa (10× data, no NSP, dynamic masking) · ALBERT (shared layers 110M → 12M, factorized embeddings, SOP) · DeBERTa (disentangled content and position).
- Still choose a fine-tuned BERT for ms latency, cheap inference at scale (DistilBERT 66M), a guaranteed output format or determinism.

## Making attention cheap

- Quadratic wall, n² scores: 50 → 2.5k · 2k → 4M · 32k → ~1B · 100k → 10B.
- Sparse: a local window w costs n·w (32k with w = 512: ~16M vs 1B, ~60×). Stack layers and the reach grows. Global + strided + random tokens = Longformer / BigBird, near-full quality.
- Linear attention: use `(AB)C = A(BC)` and compute `KᵀV` (d × d) first → O(n d²). Softmax blocks it; approximate it with random features (Performer) or project K,V (Linformer). Quality drops when sharp attention matters.
- FlashAttention (2022): exact attention, tiled into SRAM, online softmax (running max and sum). The n × n matrix never reaches HBM → O(n) memory, 2–4× faster. FA-2 (2023) adds parallelism. The default in modern LLM stacks.
- KV cache: store K,V per layer per head per token. 70B, 80 layers, 64 heads, d_head 128, 4,096 tokens, FP16: 80·64·4096·128·2·2 ≈ 10.7 GB for one sequence. At serving scale the cache dwarfs the weights.
- MQA (2019): one shared K/V for all query heads → 64× smaller. GQA (Llama 2, 2023): 8 groups of 8 → 8× smaller, near-MHA quality. PagedAttention (vLLM) pages the cache like virtual memory.
- Speculative decoding: a draft model proposes ~8 tokens, the target verifies them in one parallel pass, the matching prefix is kept → identical output, 2–3× speedup.
- Interpretability: attention heatmaps show routing, not reasons (different maps, same prediction). Probes must be simple (linear) or they learn the property from noise. BERTology: early layers = surface, middle = syntax, late = semantics. Heads are prunable, knowledge is distributed, superposition packs more concepts than dimensions.

## State space models & Mamba

```text
x'(t) = A x(t) + B u(t)
y(t)  = C x(t) + D u(t)
```

- Discretize with step Δ (zero-order hold): `Ā = exp(AΔ)`, `B̄ = (Ā − I) A⁻¹ B`.
- Recurrence: `x_k = Ā x_{k-1} + B̄ u_k`, `y_k = C x_k` — a linear RNN.
- Kernel: `K = [C B̄, C Ā B̄, C Ā² B̄, …]`, `y = K ∗ u`.
- Two modes: training = convolution through FFT, O(n log n) and parallel; inference = recurrence, O(1) per step, fixed state (no growing KV cache).
- HiPPO picks A for long memory; S4 (2022) keeps A,B,C fixed and computes K fast with a Cauchy kernel.
- Mamba (2023) makes B, C, Δ depend on the token:

```text
B_k = Linear(u_k);  C_k = Linear(u_k);  Δ_k = softplus(Linear(u_k))
x_k = Ā_k x_{k-1} + B̄_k u_k
```

- Δ is playback speed and write strength: large Δ → forget old state, write hard; small Δ → keep state, ignore input.
- The kernel now changes each step, so FFT is out. Mamba uses a hardware-aware parallel scan that keeps state in SRAM: ~3× transformer throughput at 2K tokens, ~5× at 64K. Mamba-2 is 2–8× faster than Mamba-1 and shows attention and SSMs are two views of the same computation.
- Hybrids interleave both: Jamba found ~1:7 attention:mamba preserves retrieval at a fraction of the compute.

Mistakes: treating Δ as a fixed timestep · expecting Mamba to win at precise retrieval (needle in a haystack) · forgetting it is causal by construction.

## Variant zoo & MoE

- Transformer-XL: cache the previous segment's states + relative positions → context grows with layers, no extra quadratic cost. Fixes context fragmentation.
- XLNet: permutation language modeling (same input order, random prediction order) + two-stream attention (content vs query) so it cannot see the target.
- Reformer: LSH attention (~O(n log n)) + reversible layers; lost to FlashAttention's constant factors.
- NTM/DNC: soft addressing `r = Σ w_i M_i` makes memory access differentiable.
- MoE: the router sends each token to top-k (k = 1 or 2) of, say, 64 expert FFNs; 400B total parameters but ~12B active per token. Switch = top-1. Mixtral = 8 experts, 2 active.
- The hard part is load balancing: an auxiliary loss penalizes imbalance. Too weak → one expert takes everything; too strong → random routing.
- RetNet: `Σ γ^(t−i) (q_t·k_i) v_i`, exponential decay. RWKV: token shift + channel-wise recurrence. Both train in parallel and infer in O(1), but transformers keep improving too.

## Numbers to remember

| number | why |
|---|---|
| 0.9⁵⁰ ≈ 0.005, 1.1⁵⁰ ≈ 117 | vanish vs explode; clip |
| σ(1) ≈ 0.73 | LSTM forget-bias init |
| ~25% | GRU parameters saved vs LSTM |
| √d_k (64 → 8) | score std before scaling |
| 4× | FFN expansion |
| 512 / 30k / 768 / 12 / 110M | BERT context, vocab, hidden, layers, params |
| 2e-5…5e-5, 3 epochs | BERT fine-tune |
| 117M / 1.5B / 175B | GPT-1 / 2 / 3 |
| 20 tokens/param | Chinchilla |
| 10.7 GB | KV cache, 70B, 4k, FP16 |
| 2–4× / 2–3× | FlashAttention / speculative decoding |
| ~3× (2K), ~5× (64K) | Mamba vs transformer |

## Top mistakes

1. Missing or misplaced causal mask: great loss, garbage generation.
2. Forgetting `√d_k` when `d_k` is large.
3. Post-Norm in a deep stack without warmup → NaNs. Prefer Pre-Norm.
4. Bidirectional RNN in a generator; teacher forcing without scheduled sampling.
5. Forget-gate bias at 0: the LSTM discards half its memory at step 0.
6. Reading attention heatmaps as explanations; trusting a powerful probe.
7. "Linear attention" that quietly dropped softmax.
8. Recomputing K/V every step at inference, or caching one K/V per head when GQA would do.
9. MoE aux loss mis-tuned → expert collapse or random routing.
10. Scaling parameters without scaling tokens (pre-Chinchilla thinking).

---

*Built from part 06's long reads: Recurrent Models · Seq2Seq & the Birth of Attention · Self-Attention & the Transformer · BERT & GPT · State Space Models & Mamba · Interpretability & Efficient Architectures · The Transformer Variant Zoo.*
