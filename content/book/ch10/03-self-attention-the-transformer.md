# Self-Attention & the Transformer

*Q/K/V · Multi-head · Positional encoding · The architecture that changed ML*

## Idea
Self-attention lets every word look at every other word in one step, so there is no long chain to forget through. This section builds the Transformer piece by piece: Q/K/V, scaling, multi-head, positions, residual stream, norm, FFN, masks and the full stack.

## Picture
```mermaid
flowchart TD
  A["Token embedding + position signal"] --> B["Q = X WQ, K = X WK, V = X WV"]
  B --> C["Scores = Q times K transpose, divided by sqrt(d_k)"]
  C --> D["Softmax per row (causal mask in decoder)"]
  D --> E["Weights times V"]
  E --> F["Multi-head: concat heads, times WO"]
  F --> G["Residual add, Pre-Norm"]
  G --> H["Position-wise FFN"]
  H --> I["Stack N blocks"]
  I --> J["Encoder-only, decoder-only, or both"]
```

Transformer = architecture behind GPT, BERT, LLaMA, Claude. Using transformers easy; building one from scratch, tracing numbers through attention by hand — that's where understanding lives. This section does that trace.

Introduced 2017 by Vaswani et al. — "Attention Is All You Need." Designed for sequence transduction: converting one symbol sequence into another (English → German). Within two years dominated machine translation, language modeling, speech recognition, computer vision. GPT, BERT, LLaMA, Claude — all Transformers or close descendants.

## Why a Sequence Needs to Talk to Itself

Concrete problem. Building small translation system. Input: English sentence "The cat sat on the mat because it was tired." Goal: translate to Spanish.

When model reaches "it," must figure out what "it" refers to. Cat? Mat? Act of sitting? In Spanish, pronoun must agree in gender with referent — *él* for cat (masculine), *ella* for mat (feminine). Wrong choice = grammatically broken translation.

In RNN, information about "cat" must survive chain of hidden states — one hop per word — decaying through "sat," "on," "the," "mat," "because." By time RNN reaches "it," signal from "cat" six words back is faint. Signal from "mat," two words back, stronger. Model picks "mat" not because semantically correct, but because closer. Architecture failure, not learning failure.

**Self-attention** — different approach. Every word directly looks at every other word, all at once. When processing "it," model computes relevance score between "it" and every other word — "cat," "mat," "sat," all of them — single operation. Good learned weights → "cat" gets high relevance score → "it" absorbs information from "cat" directly. One hop. No chain. No decay.

Core idea: replace sequential chain with fully-connected graph where every word attends to every other word in one step. Rest of section makes this precise and practical.

## The Filing Cabinet: Query, Key, and Value from First Principles

Physical analogy for attention mechanism — will reference throughout this section.

Room full of filing cabinets. Each drawer has label — "Animals," "Actions," "Locations." Inside: actual documents, data, context. You walk in holding question on slip of paper: "What creature is being discussed?"

Compare question against every drawer label. "Animals" — strong match, pull open. "Locations" — weak match, peek inside. "Weather" — no match, skip. Take weighted mix of contents: mostly from "Animals" drawer, little from "Locations," nothing from "Weather."

In self-attention, every word plays all three roles simultaneously. Every word is drawer with label and contents. Every word also person walking through room with question.

Question = **Query (Q)**. Drawer label = **Key (K)**. Contents inside = **Value (V)**.

Key insight: all three — Q, K, V — come from *same* input. Same word embedding transformed three different ways through three learned weight matrices. Each matrix creates different "view" of same word.

Concrete example with translation sentence. Each word starts as vector — an embedding. Word "cat" = some vector **x_cat**. Create three versions:

```text
q_cat = x_cat × W_Q    (the question "cat" asks of other words)
k_cat = x_cat × W_K    (what "cat" advertises about itself)
v_cat = x_cat × W_V    (what "cat" actually provides when attended to)
```

W\_Q, W\_K, W\_V = weight matrices learned during training. Backpropagation figures out what makes good question (W\_Q), useful label (W\_K), and worth passing along (W\_V). Entire attention mechanism = learned linear projections + dot product. No hand-crafted features. No special rules.

Common misconception: Q, K, V seem like three fundamentally different kinds of information. They're not — they're three *learned perspectives* on same input. Model decides through training what to ask, what to advertise, what to share. That's what makes it flexible.

## Scaled Dot-Product Attention — With Actual Numbers

Full attention equation fits on one line:

```text
Attention(Q, K, V) = softmax(Q K⊤ / √d_k) V
```

Four operations chained. Trace through with actual numbers. Three words — "The," "cat," "sat" — each 4-dimensional embedding. Small enough to work by hand.

Input matrix X: three rows (one per word), four columns (one per dimension):

```text
X = [[1.0, 0.0, 1.0, 0.0],    ← "The"
     [0.0, 2.0, 0.0, 2.0],    ← "cat"
     [1.0, 1.0, 1.0, 1.0]]    ← "sat"
```

Need three weight matrices W\_Q, W\_K, W\_V, each 4×4. Real model learns these. Here we pick specific values for clean math:

```python
import torch, math

X = torch.tensor([[1.,0.,1.,0.], [0.,2.,0.,2.], [1.,1.,1.,1.]])

W_Q = torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,1.],[1.,0.,0.,1.],[0.,1.,1.,0.]])
W_K = torch.tensor([[0.,1.,1.,0.],[1.,0.,0.,1.],[0.,1.,0.,1.],[1.,0.,1.,0.]])
W_V = torch.tensor([[1.,0.,0.,1.],[0.,1.,1.,0.],[1.,1.,0.,0.],[0.,0.,1.,1.]])

Q = X @ W_Q   # each word's "question"
K = X @ W_K   # each word's "label"
V = X @ W_V   # each word's "contents"
```

After matrix multiplications:

```text
Q = [[2, 0, 1, 1],    ← "The" is asking this question
     [0, 4, 2, 2],    ← "cat" is asking this question
     [2, 2, 2, 2]]    ← "sat" is asking this question

K = [[0, 2, 1, 1],    ← "The" advertises this
     [4, 0, 2, 2],    ← "cat" advertises this
     [2, 2, 2, 2]]    ← "sat" advertises this

V = [[2, 1, 0, 1],    ← "The" will provide this
     [0, 2, 4, 2],    ← "cat" will provide this
     [2, 2, 2, 2]]    ← "sat" will provide this
```

First real operation: Q × K⊤. Gives 3×3 matrix where entry (i, j) = dot product of word i's query with word j's key. Large value means "word i looking for something word j has."

```text
scores = Q @ K.T

scores = [[ 2, 12,  8],    ← "The"'s question matched strongly with "cat" (12)
          [ 4,  8,  8],    ← "cat"'s question matched equally with "cat" and "sat"
          [ 8, 16, 16]]    ← "sat"'s question matched very strongly with "cat" and "sat"
```

Every word compared against every other. Full pairwise comparison — three words = nine scores. 1,000-word document = one million scores. 100,000-token context = ten billion. Both power and cost of self-attention.

Can't feed raw scores into softmax yet. Numbers too large. Here's why that matters.

## Why We Divide by √d\_k

This scaling factor isn't minor detail. Difference between model that learns and model that's frozen.

Problem: dot product magnitude depends on vector dimensionality. Q and K elements drawn from standard normal (mean 0, variance 1) → dot product of two d\_k-dimensional vectors has variance d\_k. Not 1. d\_k.

Concrete: d\_k = 4 (toy example), standard deviation = √4 = 2. Scores range 2–16, manageable. Now d\_k = 64 (typical real model), standard deviation = √64 = 8. Scores might range -20 to +25.

Feed those into softmax:

```text
softmax([20, 1, -15]) ≈ [1.000, 0.000, 0.000]
```

One score dominates completely. Softmax *saturated* — all probability mass on single position. Every other position gets zero weight. Gradient of softmax at these extremes vanishingly small. Model can't learn to redistribute attention. Stuck in whatever pattern it fell into early in training.

Dividing by √d\_k rescales variance back to ~1, regardless of dimension:

```text
Variance of raw dot product:    d_k
Variance after dividing by √d_k: d_k / d_k = 1
```

Now softmax operates in healthy region — multiple positions share attention, gradients flow. With our example:

```text
scaled_scores = scores / √4 = scores / 2

scaled_scores = [[1.0, 6.0, 4.0],
                 [2.0, 4.0, 4.0],
                 [4.0, 8.0, 8.0]]
```

Apply softmax row by row. Each row becomes probability distribution summing to 1:

```text
weights = softmax(scaled_scores, dim=-1)

weights ≈ [[0.006, 0.880, 0.114],    ← "The" puts 88% on "cat," 11% on "sat"
           [0.035, 0.483, 0.483],    ← "cat" splits evenly between itself and "sat"
           [0.002, 0.499, 0.499]]    ← "sat" splits evenly between "cat" and itself
```

Without scaling, "The"'s raw scores [2, 12, 8] softmax to ~[0.00005, 0.982, 0.018] — nearly 100% on "cat." With scaling, "sat" gets meaningful 11% weight. Gradient now flows to that position too, model learns finer-grained attention patterns.

In real models with d\_k = 64 or 128, effect without scaling is catastrophic. Vaswani et al.: "For large values of d\_k, dot products grow large in magnitude, pushing softmax into regions where it has extremely small gradients."

Last operation: multiply attention weights by V. Each output row = weighted blend of all value vectors:

```text
output = weights @ V

"The" ≈ 0.006·[2,1,0,1] + 0.880·[0,2,4,2] + 0.114·[2,2,2,2]
       ≈ [0.24, 1.99, 3.75, 1.99]

"cat" ≈ 0.035·[2,1,0,1] + 0.483·[0,2,4,2] + 0.483·[2,2,2,2]
       ≈ [1.04, 1.97, 2.90, 1.97]

"sat" ≈ [1.00, 2.00, 3.00, 2.00]
```

"The" started as [1, 0, 1, 0], ended up ~[0.24, 1.99, 3.75, 1.99]. Absorbed information heavily from "cat" — 88% of "cat"'s value vector blended in. Output for "The" no longer about "The" alone. It's **context-aware representation** — blend of entire sentence, weighted by relevance.

That's self-attention. Filing cabinet analogy holds: "The" walked through room, compared question against every drawer label, pulled out weighted mix of contents.

## Multi-Head Attention: Looking in Many Directions at Once

Limitation: single attention computation produces one set of weights — one probability distribution per word. Each word can express only one relevance pattern at a time.

Consider "The cat sat on the mat because it was tired." Processing "it" — model needs several things simultaneously. **Coreference** — "it" refers to "cat." **Syntactic structure** — "it" is subject of "was." **Semantic role** — "tired" predicates about "it." One softmax distribution capturing all relationships = asking one person to look left, right, and behind simultaneously.

**Multi-head attention** solves this — multiple attention operations in parallel, each with own W\_Q, W\_K, W\_V. Each parallel computation = **head**. Each head develops own notion of good question, good label, good response.

Mechanics: instead of one attention with d\_model = 512, split into h = 8 heads, each on d\_k = 512/8 = 64 dimensions. Each head has own projection matrices, runs own attention, produces own output. All head outputs concatenated back to 512-dim vector, multiplied by final weight matrix W\_O.

```text
MultiHead(Q, K, V) = Concat(head₁, head₂, ..., headₕ) × W_O

where headᵢ = Attention(X × Wᵢ_Q, X × Wᵢ_K, X × Wᵢ_V)
```

Filing cabinet analogy: single head = one person searching room with one question. Multi-head = eight people, each with different question. One asks coreference. Another syntactic role. Third asks positional proximity. Each returns findings, results combined.

Research confirms heads specialize. Clark et al. (2019) visualized BERT heads — specific heads consistently track subject-verb agreement, others track coreference chains, others attend to adjacent tokens for local syntax. Specialization is real and measurable.

Important: total compute cost of multi-head ≈ same as single-head with full d\_model dimensions. Not paying more — reorganizing same computation for more expressiveness. Each head works in 64-dim subspace instead of full 512. Eight heads at 64 dims = one head at 512, plus one extra W\_O multiplication. Free expressivity upgrade.

In practice, don't create eight separate weight matrices. Use one big (512, 512) projection, reshape and transpose to split into heads. Mathematically identical, much faster on GPU — one large matmul instead of eight small ones.

## The Order Problem: Positional Encoding

Powerful, but fatal flaw. Look at attention formula: softmax(QK⊤/√d\_k) V. Where does model know "cat" comes before "sat" which comes before "on"?

Nowhere.

Self-attention is **permutation-equivariant**. Shuffle input words → output words shuffle same way, attention weights unchanged. "Cat sat mat" and "mat cat sat" produce identical attention patterns. For language where word order is everything — "dog bites man" vs "man bites dog" — this is disaster.

Fix: inject positional information into word embeddings before attention layers. Input becomes token\_embedding + positional\_encoding — every word carries signal about position in sequence.

Three approaches emerged, each improving on last.

### Sinusoidal Positional Encoding

Original Transformer encoded each position using sine and cosine waves at different frequencies:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each dimension oscillates at different frequency. First dimensions change rapidly — like seconds hand. Last dimensions change slowly — like hour hand. Together give every position unique "fingerprint" of wave values.

Why sines and cosines? Elegant property: for any fixed offset k, PE(pos + k) = linear function of PE(pos). Model can learn "word 3 positions to my left" via fixed linear combination of positional dimensions. Relative position encoded as rotation in sine/cosine space — foreshadowing RoPE.

Other advantage: formula works for any position, so model handles sequences longer than anything seen during training. No lookup table to overflow.

```python
import torch, math

def sinusoidal_pe(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

pe = sinusoidal_pe(100, 16)
# pe[0] and pe[1] have different patterns — every position is unique
# pe[50] - pe[49] ≈ pe[30] - pe[29] — the offset pattern is consistent
```

### Learned Positional Embeddings

BERT and GPT-2 — more direct approach: make positions trainable parameters. Embedding table with one row per position, backprop figures out what each position vector should be.

Works well — often slightly better than sinusoidal when training data plentiful (model learns useful patterns, not constrained to sine waves). Catch: can't extrapolate. Trained with max\_len = 512 → position 513 doesn't exist. Need retrain/fine-tune for longer sequences.

### RoPE — Rotary Position Embeddings

**Rotary Position Embeddings (RoPE)**, Su et al. 2021 — what most modern LLMs use: LLaMA, Mistral, Qwen.

Key insight: instead of *adding* position signal to embedding, RoPE *rotates* query and key vectors by angle depending on position. Dimension pairs treated as 2D coordinates, rotated by pos × θᵢ, where θᵢ varies across dimension pairs.

Complex number notation: treat each dimension pair as complex number z\_k, RoPE at position p computes z\_k' = z\_k · e^(iθ\_k·p). Rotation in complex plane.

Beauty shows in dot product. Attention score between positions m and n: rotation at m and conjugate rotation at n partially cancel, leaving factor e^(iθ\_k(m-n)). Result depends only on *relative distance* (m - n), not absolute positions. RoPE naturally encodes relative position without explicit computation.

Mathematical argument clean — dot product only sees difference in angles. RoPE extrapolates to longer sequences far better than learned embeddings. Default choice for building Transformers today.

## The Residual Stream: How Information Flows Through a Transformer

Mental model that changes how to think about Transformers.

Picture river. Token embeddings enter at headwaters, flow downstream through every layer. This = **residual stream**. Each attention/FFN layer sits on riverbank — scoops out copy of water, processes it, pours result back in. River keeps flowing with original water plus whatever each layer added.

Mechanically = **residual connection**: output of each sub-layer is x + SubLayer(x), not SubLayer(x) alone. Sub-layer doesn't replace representation — adds correction, delta, on top. Original embedding travels through entire network untouched, each layer contributing refinement.

Why matters? Two reasons.

First: during backprop, gradient flows through two paths — through sub-layer (may shrink gradient) and directly through skip connection (preserves perfectly). Even if one tributary dries up, main channel keeps flowing. Why you can stack 96 layers (GPT-3) and still train. Without residual connections, gradients vanish, deep networks collapse.

Second: gives way to understand what each layer *does*. Attention layer reads from stream, identifies relevant info from other positions, writes update back. FFN reads from stream, processes each position independently, writes its update. Each layer = small contribution. Final output = sum of all contributions + original input. "Residual stream" interpretation from mechanistic interpretability community — deeply useful for understanding information flow.

River analogy continues. Now — what sits on the banks.

## Layer Normalization and the Pre-Norm Revolution

Stack many layers, each adding updates to residual stream → activation magnitudes drift (grow larger, oscillate wildly). Something must keep them in check. That's **layer normalization**.

Layer norm works per token independently. Takes d\_model-dimensional vector for single token, computes mean and variance across dimensions, normalizes to zero mean/unit variance. Then applies learned scale (γ) and shift (β) to restore useful scaling.

Unlike batch normalization (normalizes across batch), layer norm doesn't depend on other sentences in same batch. Stable for variable-length sequences and small batch sizes — regime Transformers operate in.

Detail that seems minor but changed Transformer development:

Original 2017 paper: normalization *after* residual addition:

```text
output = LayerNorm(x + SubLayer(x))          ← Post-Norm
```

Most modern models flip it — normalization *before* sub-layer:

```text
output = x + SubLayer(LayerNorm(x))          ← Pre-Norm
```

Pre-Norm: residual connection = clean identity shortcut, gradient flows without passing through normalization. Practical effect dramatic. Pre-Norm trains reliably without warmup tricks, even 100+ layers. Post-Norm notoriously finicky — skip warmup/initialization → NaN losses.

GPT-2, GPT-3, LLaMA — all use Pre-Norm. Original Post-Norm = historically important, but not what you'd choose today.

```python
import torch.nn as nn

class PreNormBlock(nn.Module):
    def __init__(self, d_model, sublayer):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.sublayer = sublayer

    def forward(self, x):
        return x + self.sublayer(self.norm(x))    # clean skip connection
```

Notice: x passes straight through addition untransformed. Normalization only affects what goes *into* sub-layer. Skip connection = unimpeded highway for information and gradients.

## The Feed-Forward Network: Where Knowledge Lives

After attention gathers info from across sequence, each token's representation needs processing — transforming, combining, refining. Job of **position-wise feed-forward network (FFN)**.

"Position-wise" = same two-layer network applied independently to each token. No interaction between positions in FFN — that already happened in attention. FFN = per-token operation.

```text
FFN(x) = W₂ · activation(W₁ · x + b₁) + b₂
```

W₁ expands dimension — typically 4×. Original paper: d\_model = 512 → d\_ff = 2048. W₂ projects back to d\_model. Expansion creates high-dimensional space for complex feature combinations; contraction squeezes back down.

Filing cabinet analogy: attention layer = walking through room collecting documents from drawers. FFN = sitting at desk, *reading* them — synthesizing, cross-referencing, extracting useful parts.

Geva et al. (2021): FFN layers act as **key-value memories**. First linear layer (W₁) = set of "keys" (patterns network learned to recognize). Activation selects which keys match. Second linear layer (W₂) = "values" (info associated with matched keys). Meng et al. (2022): factual knowledge ("capital of France = Paris") stored primarily in FFN weights, not attention. Can surgically edit these weights to change specific facts without retraining.

No one fully understands why factual knowledge concentrates in FFN rather than attention. Attention has access to same information. Yet empirically, knowledge gravitates to feed-forward weights. Result we can measure and exploit, even as deeper "why" remains open.

Original paper used ReLU. Modern models moved on. **GELU** (GPT-2, BERT) smoother. **SwiGLU** (LLaMA, PaLM) further — gated mechanism where network learns which dimensions to activate, gate controlled by Swish (x · sigmoid(x)). SwiGLU consistently outperforms ReLU/GELU in practice, modest extra cost. If you see FFN with three weight matrices instead of two → that's SwiGLU.

## Wiring It All Up: The Encoder Block

All pieces ready. Wire them together.

Each encoder block chains four operations. Input → multi-head self-attention → residual add → layer norm → FFN → residual add → layer norm. Using Pre-Norm ordering:

```text
x₁ = x + MultiHeadAttention(LayerNorm(x))
x₂ = x₁ + FFN(LayerNorm(x₁))
```

River analogy: water (token representations) flows past attention station — reaches in, reads water, pours processed result back. Continues to FFN station, same pattern. Main channel (residual stream) keeps flowing, accumulating contributions of each station.

Stack N blocks. Original paper: N = 6. Each block refines representations further — early layers capture syntactic relationships, later layers more abstract semantic ones. Output of final block = **contextualized representations**: every token's vector encodes that token plus its relationship to every other token, refined through six rounds of attention and processing.

## The Decoder Block and Causal Masking

Decoder generates output one token at a time. Needs two things: what it already generated, and what input says. Three sub-layers instead of encoder's two.

```text
x₁ = x + MaskedSelfAttention(LayerNorm(x))          ← look at past output tokens
x₂ = x₁ + CrossAttention(LayerNorm(x₁), encoder_out) ← look at input
x₃ = x₂ + FFN(LayerNorm(x₂))                         ← process everything
```

First sub-layer = self-attention with twist: **causal mask** prevents each position from attending to future positions. Generating 5th output word → model sees words 1–5, not 6 onward (word 6 not generated yet).

Mask = lower-triangular matrix:

```python
import torch

causal_mask = torch.tril(torch.ones(5, 5))
# [[1, 0, 0, 0, 0],   ← word 1 sees only itself
#  [1, 1, 0, 0, 0],   ← word 2 sees words 1-2
#  [1, 1, 1, 0, 0],   ← word 3 sees words 1-3
#  [1, 1, 1, 1, 0],   ← word 4 sees words 1-4
#  [1, 1, 1, 1, 1]]   ← word 5 sees everything so far
```

Zero positions get attention scores set to -∞ before softmax → drives those weights to exactly zero. No information leaks from future.

During training: feed entire target sequence at once (**teacher forcing**), mask enforces causality. All positions computed in parallel, but each only sees past. Preserves autoregressive property while getting full parallelism of self-attention. Generation semantics of RNN + training speed of Transformer.

#### The Most Common Transformer Bug

Forgetting causal mask or applying incorrectly. Model "cheats" during training by seeing future tokens, achieves suspiciously low training loss, produces garbage at inference (future tokens don't exist). Always verify mask — attention weights must form lower-triangular pattern.

## Cross-Attention: The Bridge Between Encoder and Decoder

Second sub-layer of decoder = **cross-attention**. Mechanism identical to self-attention, one difference: where do Q, K, V come from?

Self-attention: all three from same sequence. Cross-attention: queries from decoder ("what does decoder need?"), keys and values from encoder output ("what information available from input?").

Translation example: encoder processed "The cat sat on the mat because it was tired" → contextualized representations. Decoder generating Spanish, has "El gato se sentó en la alfombra porque" so far. Next position uses cross-attention: query (from decoder) routes to encoder representations of "it" and "tired," retrieves needed info, produces "estaba" or "cansado."

Filing cabinet analogy applies, but now person with question (decoder) searches *different* room of cabinets (encoder outputs). Questions about what to generate next. Drawers and contents about what input said.

## The Full Architecture

Stack N encoder blocks + N decoder blocks. Original: N = 6 each. Complete flow:

```text
INPUT TOKENS
  → Token Embedding + Positional Encoding
  → Encoder Block 1 (self-attention → FFN)
  → Encoder Block 2
  → ...
  → Encoder Block N
  → [Encoder output: contextualized representations]
         ↓ (keys & values flow to every decoder cross-attention layer)
OUTPUT TOKENS (shifted right by one)
  → Token Embedding + Positional Encoding
  → Decoder Block 1 (masked self-attn → cross-attn → FFN)
  → Decoder Block 2
  → ...
  → Decoder Block N
  → Linear projection to vocabulary size
  → Softmax
  → Next-token probabilities
```

"Shifted right" matters. During training, decoder input = target sequence shifted by one position. At each step sees correct previous tokens, learns to predict next. Teacher forcing in action.

Key detail: same encoder output fed as keys/values to every decoder block's cross-attention. Encoder runs once. Decoder reads from it repeatedly, asking different questions at each layer.

#### The Three Variants

Original Transformer has both encoder and decoder. Most modern models use only one half. **BERT** = encoder-only (no decoder, no cross-attention, no causal mask). Good for classification, NER, understanding. **GPT** = decoder-only (no encoder, no cross-attention, only causal self-attention). Good for generation. **T5/BART** = full encoder-decoder. Decoder-only dominates since GPT-3 — unifies understanding and generation. "Transformer" in 2024 almost always means decoder-only with causal masking.

## Putting It Together in PyTorch

All pieces understood — wire up complete Transformer encoder in code. Multi-head attention, FFN, Pre-Norm residuals, positional embeddings. No hidden abstractions.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        # One big projection for all heads, then reshape
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, N, _ = x.shape

        # Project, then split into heads: (B, N, d_model) → (B, n_heads, N, d_k)
        Q = self.W_q(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = self.dropout(F.softmax(scores, dim=-1))

        # Weighted sum, merge heads, final projection
        out = (attn @ V).transpose(1, 2).contiguous().view(B, N, -1)
        return self.W_o(out)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class EncoderBlock(nn.Module):
    """Pre-Norm Transformer encoder block."""
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)   # attention + residual
        x = x + self.ffn(self.norm2(x))           # FFN + residual
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=8, n_layers=6,
                 d_ff=2048, max_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids, mask=None):
        B, N = token_ids.shape
        positions = torch.arange(N, device=token_ids.device).unsqueeze(0)

        x = self.tok_emb(token_ids) * math.sqrt(self.d_model)
        x = x + self.pos_emb(positions)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, mask)

        return self.final_norm(x)
```

Every line maps to concept discussed. `view` / `transpose` in attention module split d\_model into separate heads. `* math.sqrt(self.d_model)` scales up embeddings so not dwarfed by positional encodings (detail from original paper). Final LayerNorm after last block = Pre-Norm convention's finishing touch.

```python
encoder = TransformerEncoder(vocab_size=30000)
dummy = torch.randint(0, 30000, (2, 128))
output = encoder(dummy)
print(output.shape)   # torch.Size([2, 128, 512])
total_params = sum(p.numel() for p in encoder.parameters())
print(f"Parameters: {total_params:,}")   # ~39M for this config
```

39M parameters for 6-layer, 512-dimension encoder. GPT-3 has 175B. Architecture identical — difference is scale. More layers, wider dimensions, more heads, more data. That scaling made Transformer foundation of current era.

## Recall
1. Where do Q, K and V come from in self-attention?
2. Why do we divide the scores by √d_k?
3. Why does a Transformer need positional information, and what does RoPE do?
4. What does the causal mask do, and what happens if you forget it?
5. Why do most modern models use Pre-Norm?

<details><summary>Answers</summary>

1. From the same input embeddings, multiplied by three learned matrices W_Q, W_K and W_V. They are three learned views of the same word.
2. The variance of a dot product grows with d_k. Large scores saturate softmax, so gradients become tiny. Dividing by √d_k brings the variance back to about 1.
3. Self-attention is permutation-equivariant, so it cannot see word order. RoPE rotates query and key vectors by an angle that depends on position, so their dot product depends only on the relative distance m − n.
4. It sets scores for future positions to −∞ before softmax, so each token sees only the past. Without it the model cheats in training, gets suspiciously low loss, and produces garbage at inference.
5. In x + SubLayer(LayerNorm(x)) the skip path is a clean identity, so gradients flow freely. It trains reliably without warmup tricks, even with 100+ layers; Post-Norm is finicky.

</details>

## Related on BackpropBytes
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [einsum and tensor contractions](../learn/24-einsum-and-tensor-contractions.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [045 — einsum — The Universal Tensor Language](../topics/045-einsum-the-universal-tensor-language.html)
