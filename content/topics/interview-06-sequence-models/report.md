# Part 06 Interview Bank: Sequence Models & Transformers

**Part:** 06 Sequence Models & Transformers

**What this is:** 60 original questions on the material in Part 06, grouped by its eight sections. Each question is tagged concept, math, code or system design, has a short model answer, and ends with a link to the exact topic (or long read) that explains it. Try answering out loud before opening the answer.

The questions are deliberately about reasoning, not trivia. A good interview answer states the idea, gives the shape or formula, and names the trade-off.

## 1. Recurrent Models: Memory Through Time

Long read for this section: [Recurrent Models: RNN, LSTM, GRU](../notes/recurrent-models-rnn-lstm-gru.html)

```mermaid
flowchart LR
  X["x_t"] --> C["combine with h_{t-1}"]
  H["h_{t-1}"] --> C
  C --> G["gates: forget, input, output"]
  G --> CS["c_t = f * c_{t-1} + i * g"]
  CS --> HT["h_t = o * tanh(c_t)"]
  HT --> N["next step"]
```

**Q1 · concept.** An RNN applies the same cell at every time step. What is shared, and why is that the whole point?

**Model answer.** The weights are shared across time: one `W_x`, one `W_h`, one bias, applied to every position. That makes the parameter count independent of sequence length, lets the model generalize to unseen lengths, and gives it a hidden state that carries information forward. The price is a sequential dependency: step `t` needs step `t-1`, so you cannot parallelize over time the way attention can.

**Where it lives:** [t220 · The vanilla RNN](../parts/06-sequence-models-transformers.html#t220)

**Q2 · math.** Write the vanilla RNN update and explain where vanishing gradients come from in backpropagation through time.

**Model answer.** `h_t = tanh(W_h h_{t-1} + W_x x_t + b)`. The gradient to an early state is a product over intermediate steps of `diag(1 - h_t^2) W_h^T`. Each factor has spectral radius roughly the largest singular value of `W_h` times a term at most 1, so if that product is below 1 the gradient shrinks exponentially with distance; above 1 it explodes. Truncated BPTT and gradient clipping are the usual practical controls.

**Where it lives:** [t220 · The vanilla RNN](../parts/06-sequence-models-transformers.html#t220)

**Q3 · concept.** Why does the LSTM's additive cell state help gradients so much?

**Model answer.** The cell update is `c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t`. The path from `c_t` back to `c_{t-1}` is only the elementwise forget gate, with no repeated matrix multiply and no tanh derivative. When `f_t` is near 1 that path is close to the identity, so gradients can flow across many steps. The hidden state is a separate readout, `h_t = o_t ⊙ tanh(c_t)`, so the memory does not have to pass through a squashing nonlinearity to survive.

**Where it lives:** [t221 · The gated lineage: RNN → LSTM → GRU → xLSTM](../parts/06-sequence-models-transformers.html#t221)

**Q4 · math.** An LSTM layer has input size 512 and hidden size 256. How many trainable parameters does it have, counting one bias per gate?

**Model answer.** Each of the four gates has `512 × 256` input weights, `256 × 256` recurrent weights and `256` biases, so `131,072 + 65,536 + 256 = 196,864` per gate. Four gates give `787,456`. A GRU with the same sizes has three gates, `590,592` by the same count (PyTorch's GRU uses two bias vectors per gate, so its real count differs slightly).

**Where it lives:** [t221 · The gated lineage: RNN → LSTM → GRU → xLSTM](../parts/06-sequence-models-transformers.html#t221)

**Q5 · concept.** GRU versus LSTM: what did the GRU remove, and what did it keep?

**Model answer.** It dropped the separate cell state and the output gate, keeping two gates: update `z` and reset `r`. The update gate interpolates `h_t = (1 - z_t) h_{t-1} + z_t ñ_t`, which is the same additive shortcut the LSTM gets from its cell state, and the reset gate controls how much past state enters the candidate. Fewer parameters and no second state make it cheaper; quality is often close, and the LSTM can still win when long-term memory needs finer control.

**Where it lives:** [t221 · The gated lineage: RNN → LSTM → GRU → xLSTM](../parts/06-sequence-models-transformers.html#t221)

**Q6 · concept.** What does xLSTM change relative to the classic LSTM?

**Model answer.** It adds exponential gating with stabilization and a normalizer state, and splits into two blocks: sLSTM keeps a scalar memory with memory mixing (hidden-to-hidden recurrent weights), while mLSTM uses a matrix memory with a covariance-style outer-product update and no memory mixing, which makes it fully parallelizable over the sequence. The point is to keep the LSTM's gating idea but get transformer-like training throughput and better long-context recall.

**Where it lives:** [t221 · The gated lineage: RNN → LSTM → GRU → xLSTM](../parts/06-sequence-models-transformers.html#t221)

**Q7 · system design.** You need per-token labels for a whole sentence. Where does a bidirectional RNN fit, and what bottleneck remains?

**Model answer.** Run one RNN left-to-right and one right-to-left and concatenate the states, so each position sees both past and future; that is fine for tagging or classification. The bottleneck is that both directions are still sequential over time, so training does not parallelize across the sequence, and generation cannot use the backward direction at all because the future is unknown. Those limits are exactly what attention, convolution and state-space models were built to remove.

**Where it lives:** [t222 · Putting RNNs to work](../parts/06-sequence-models-transformers.html#t222)

## 2. Seq2Seq and the Birth of Attention

Long read for this section: [Seq2Seq & the Birth of Attention](../notes/seq2seq-the-birth-of-attention.html)

```mermaid
flowchart LR
  E["encoder states h_1 ... h_T"] --> S["score(s_{t-1}, h_j)"]
  D["decoder state s_{t-1}"] --> S
  S --> A["softmax -> alpha_tj"]
  A --> C["context c_t = sum alpha_tj h_j"]
  C --> N["decoder step -> s_t"]
```

**Q8 · concept.** Why does a plain RNN encoder-decoder struggle on long sentences?

**Model answer.** The encoder has to squeeze the entire source into one fixed-size final state, and the decoder gets nothing else. Every detail of a 50-token sentence must survive in that single vector, so long inputs degrade sharply. The fix is to let the decoder look back at all encoder states, which is exactly attention.

**Where it lives:** [t223 · Encoder-decoder with RNNs](../parts/06-sequence-models-transformers.html#t223)

**Q9 · concept.** What is teacher forcing, and what bias does it introduce?

**Model answer.** During training you feed the ground-truth previous token instead of the model's own prediction, which makes the loss per step clean and parallelizable. At inference the model sees its own outputs, so a small early error changes the distribution it was trained on and errors compound; this mismatch is exposure bias. Scheduled sampling and beam search mitigate it, and strong sequence models mostly live with it.

**Where it lives:** [t223 · Encoder-decoder with RNNs](../parts/06-sequence-models-transformers.html#t223)

**Q10 · math.** Compare Bahdanau additive attention with Luong dot-product attention.

**Model answer.** Bahdanau scores `e_tj = v^T tanh(W_s s_{t-1} + W_h h_j)`, normalizes with softmax and takes `c_t = Σ_j α_tj h_j`. Luong uses `e_tj = s_t^T W h_j` (general), `s_t^T h_j` (dot) or a concat form, often with input feeding. Additive attention has a small MLP and handles different query/key dimensions; dot-product is a matmul and is much faster on hardware, which is why it won inside the transformer.

**Where it lives:** [t224 · The attention lineage: Bahdanau → Luong → self-attention](../parts/06-sequence-models-transformers.html#t224)

**Q11 · concept.** What are the three steps every attention mechanism performs?

**Model answer.** Score each query against the keys, normalize the scores into weights, and aggregate the values with those weights. Everything else is variation: how the score is computed (dot, additive, bias), what is masked (padding, causality), and where queries and keys come from. Once you see the pattern, cross-attention, self-attention and sparse attention are the same operation with different inputs and sparsity.

**Where it lives:** [t224 · The attention lineage: Bahdanau → Luong → self-attention](../parts/06-sequence-models-transformers.html#t224)

**Q12 · concept.** How does cross-attention turn into self-attention?

**Model answer.** In cross-attention the query comes from the decoder while keys and values come from the encoder. If you set queries, keys and values all to the same sequence, each position attends to the others in that sequence, which is self-attention. For a decoder you add a causal mask so position `i` only sees `j ≤ i`; for an encoder you leave it bidirectional.

**Where it lives:** [t224 · The attention lineage: Bahdanau → Luong → self-attention](../parts/06-sequence-models-transformers.html#t224)

**Q13 · concept.** What is an alignment matrix useful for?

**Model answer.** It is the grid of attention weights `α_tj`: one row per output step, one column per source token. It shows which source words the model used for each output word, so you can inspect word alignment, catch hallucination or off-by-one errors, and compare languages. The alignment is learned softly and differentiably, with no alignment labels.

**Where it lives:** [t224 · The attention lineage: Bahdanau → Luong → self-attention](../parts/06-sequence-models-transformers.html#t224)

**Q14 · concept.** What is the differentiable-memory idea behind Neural Turing Machines?

**Model answer.** Give the network an external memory matrix and let it read and write with soft attention, so the whole read-write operation is differentiable and trainable end to end. The controller learns where to write and what to read, like scratch paper. It is the conceptual bridge from attention over encoder states to attention over a memory, and it led to memory-augmented and retrieval-augmented models.

**Where it lives:** [t225 · Side road: differentiable memory](../parts/06-sequence-models-transformers.html#t225)

## 3. Tokens and Embeddings: The Model's Input

```mermaid
flowchart LR
  T["raw text"] --> B["bytes (256 symbols)"]
  B --> M["merge most frequent pair, repeat"]
  M --> V["subword vocabulary"]
  V --> I["token ids"]
  I --> E["embedding table"]
```

**Q15 · concept.** Walk through how BPE builds a vocabulary.

**Model answer.** Start from a base alphabet (characters, or 256 bytes for byte-level BPE), then repeatedly count adjacent symbol pairs in the corpus and merge the most frequent pair into a new symbol. Each merge adds one token to the vocabulary, so the number of merges is the target vocabulary size minus the base size. Encoding applies those merges greedily in the order they were learned.

**Where it lives:** [t226 · Tokenization lineage: word → character → subword → byte-level](../parts/06-sequence-models-transformers.html#t226)

**Q16 · concept.** How do WordPiece and unigram/SentencePiece differ from BPE?

**Model answer.** WordPiece also starts small and merges, but picks the pair that best improves a likelihood score rather than raw frequency, and encodes with greedy longest-match. Unigram goes the other way: start with a large candidate vocabulary, then prune tokens that hurt corpus likelihood, leaving a probabilistic model that can segment in several ways. SentencePiece is a wrapper that works on raw text with whitespace as a symbol, so it is language-agnostic, and it can use either BPE or unigram underneath.

**Where it lives:** [t226 · Tokenization lineage: word → character → subword → byte-level](../parts/06-sequence-models-transformers.html#t226)

**Q17 · math.** What is the vocabulary-size trade-off?

**Model answer.** A larger vocabulary makes sequences shorter, which cuts attention cost and lets more content fit in a fixed context, but the embedding and output matrices grow as `V × d`, the softmax gets more expensive, and rare tokens get fewer gradient updates. A smaller vocabulary keeps sharing across words and languages but produces longer sequences, and attention cost grows with the square of length. Common LLM vocabularies sit around 32k to 200k; the right point depends on language mix, context budget and whether embeddings are tied.

**Where it lives:** [t226 · Tokenization lineage: word → character → subword → byte-level](../parts/06-sequence-models-transformers.html#t226)

**Q18 · concept.** Why byte-level BPE, and what does it guarantee?

**Model answer.** The base vocabulary is the 256 byte values, so every possible string is representable and there is never an unknown token. That handles emoji, code, mixed scripts and typos for free. The cost is that non-Latin text often needs more tokens per character, since the merges were allocated by frequency in the training mix, and that is why multilingual token counts can be surprisingly large.

**Where it lives:** [t226 · Tokenization lineage: word → character → subword → byte-level](../parts/06-sequence-models-transformers.html#t226)

**Q19 · system design.** You are shipping a chat model. What do you watch around special tokens and token counting?

**Model answer.** Special tokens are part of the model contract: BOS/EOS, padding, mask, chat role markers and tool-call tokens must be added in exactly the order the model saw in training. Count with the exact tokenizer version the model was trained with, because a tokenizer change silently shifts the context limit and the meaning of token IDs. Watch padding and packing in training, truncation at the context edge, and per-message overhead in multi-turn chat.

**Where it lives:** [t226 · Tokenization lineage: word → character → subword → byte-level](../parts/06-sequence-models-transformers.html#t226)

**Q20 · math.** Write the skip-gram with negative sampling objective.

**Model answer.** For a center word `c` and context word `w`, maximize `log σ(u_w · v_c) + Σ_{k=1}^{K} log σ(-u_{w_k'} · v_c)`, where each negative `w_k'` is drawn from `P_n(w) ∝ count(w)^{0.75}`. The first term pulls true pairs together, the negatives push random pairs apart. It approximates the full softmax denominator with `K` samples, so each step costs `O(K d)` instead of `O(V d)`.

**Where it lives:** [t227 · Word embeddings: one-hot → word2vec → GloVe → fastText → contextual](../parts/06-sequence-models-transformers.html#t227)

**Q21 · concept.** GloVe, fastText and contextual embeddings: what does each add?

**Model answer.** GloVe factorizes the global word co-occurrence matrix with a weighted least-squares objective, so it uses corpus-wide statistics rather than local windows. fastText represents a word as the sum of its character n-gram vectors, which gives morphology and vectors for unseen words. Contextual models (ELMo, BERT) produce a different vector for each occurrence, which handles polysemy; static vectors give one vector per word type.

**Where it lives:** [t227 · Word embeddings: one-hot → word2vec → GloVe → fastText → contextual](../parts/06-sequence-models-transformers.html#t227)

## 4. The Transformer

Long read for this section: [Self-Attention & the Transformer](../notes/self-attention-the-transformer.html)

```mermaid
flowchart LR
  X["x: (n, d)"] --> Q["Q = x W_Q"]
  X --> K["K = x W_K"]
  X --> V["V = x W_V"]
  Q --> S["S = Q K^T / sqrt(d_k)"]
  K --> S
  S --> M["mask + softmax"]
  M --> O["O = weights V"]
  V --> O
  O --> R["residual + norm"]
```

**Q22 · concept.** Explain queries, keys and values without the filing-cabinet metaphor.

**Model answer.** Each token emits three vectors from three learned projections: a query describing what it is looking for, a key describing what it offers, and a value carrying the content it would pass on. Compatibility is the dot product of a query with each key; softmax turns those scores into weights; the output is the weighted average of the values. Different heads use different projections, so they can specialize in different relationships.

**Where it lives:** [t228 · Self-attention from first principles](../parts/06-sequence-models-transformers.html#t228)

**Q23 · math.** Why divide attention logits by `sqrt(d_k)`?

**Model answer.** If the components of `q` and `k` are independent with mean 0 and variance 1, then `q · k` has mean 0 and variance `d_k`. Without scaling, logits grow with dimension, softmax saturates toward one-hot, and its gradients become tiny. Dividing by `sqrt(d_k)` restores unit variance and keeps the softmax in a responsive range.

**Where it lives:** [t228 · Self-attention from first principles](../parts/06-sequence-models-transformers.html#t228)

**Q24 · math.** Count multi-head attention parameters and per-token FLOPs.

**Model answer.** With model width `d` and `h` heads of size `d_h = d/h`, the Q, K, V and output projections each cost `d × d` weights (plus biases), so `4d^2` parameters. Per token, the projections are about `8d^2` FLOPs (each matmul is 2 FLOPs per multiply-add), and the score and value matmuls add about `4 n d` at sequence length `n`. Heads do not change the parameter count if `h d_h = d`; they only change how the same budget is split.

**Where it lives:** [t228 · Self-attention from first principles](../parts/06-sequence-models-transformers.html#t228)

**Q25 · concept.** Why did positional encoding evolve from sinusoidal to relative, RoPE, ALiBi and NoPE?

**Model answer.** Attention is permutation-equivariant, so order has to be injected somewhere. Sinusoidal and learned embeddings add an absolute vector; relative encodings (Shaw, T5 biases) make attention depend on the distance between tokens, which generalizes better. RoPE rotates queries and keys by an angle proportional to position, so their dot product depends only on the offset; ALiBi adds a distance penalty with no learned parameters; NoPE omits positions entirely and relies on the causal mask, which already leaks order. Partial-RoPE hybrids use RoPE in some layers and none in others.

**Where it lives:** [t229 · Positional encoding lineage: sinusoidal → learned → relative → RoPE / ALiBi → partial NoPE](../parts/06-sequence-models-transformers.html#t229)

**Q26 · concept.** Pre-norm versus post-norm: what changes, and why does post-norm need warmup?

**Model answer.** Post-norm normalizes after adding the residual, as in the original transformer; pre-norm normalizes inside the branch before the residual add, so the residual path is a clean identity. With post-norm, gradients near the output at initialization are large and training diverges without a small warmup; pre-norm keeps them well behaved and usually trains without warmup, at the cost of a final norm and slightly different depth scaling. RMSNorm drops mean subtraction and is cheaper than LayerNorm.

**Where it lives:** [t230 · Inside the block: residual stream, norm, FFN](../parts/06-sequence-models-transformers.html#t230)

**Q27 · math.** Why does SwiGLU use `8/3 d` as its hidden width?

**Model answer.** A standard FFN has two matrices and `8d^2` parameters at hidden width `4d`. SwiGLU has three matrices (`W`, `V`, `W_2`), so matching the parameter budget requires `3 d d_ff = 8 d^2`, hence `d_ff = 8/3 d`. It computes `(Swish(xW) ⊙ xV) W_2`; the gate lets the network modulate features multiplicatively, which tends to beat a plain ReLU/GELU FFN at equal parameters.

**Where it lives:** [t230 · Inside the block: residual stream, norm, FFN](../parts/06-sequence-models-transformers.html#t230)

**Q28 · math.** For a 32-layer model with `d = 4096`, 32 query heads, 8 KV heads and head size 128, compute KV-cache bytes per token and for 8k tokens in bf16.

**Model answer.** `2 (K and V) × 32 layers × 8 KV heads × 128 × 2 bytes = 131,072 bytes`, or 128 KiB per token. At 8192 tokens that is `128 KiB × 8192 = 1 GiB` for one sequence; multiply by batch size. With full MHA (32 KV heads) it would be four times larger, which is the whole reason for GQA.

**Where it lives:** [t232 · Sizing it: parameters, FLOPs, memory](../parts/06-sequence-models-transformers.html#t232)

**Q29 · system design.** Pretraining loss spikes at scale. What causes them and what do you do?

**Model answer.** Common causes are bad or duplicated data batches, too-high learning rate, attention-logit growth, and sharp gradient norms; the failure often starts in the output logits. Mitigations are warmup, gradient clipping, z-loss on logits, QK-norm, a lower LR, skipping the offending batch, and rolling back to a checkpoint. Instrument gradient norm, logit statistics and loss scale, and treat a spike as a signal to inspect the data and the numerics, not just to restart.

**Where it lives:** [t233 · Training it stably](../parts/06-sequence-models-transformers.html#t233)

## 5. Pretraining Paradigms: Encoder, Decoder, Encoder-Decoder

Long read for this section: [BERT & GPT: The Two Paradigms](../notes/bert-gpt-the-two-paradigms.html)

```mermaid
flowchart TB
  P["pretraining objective"] --> E["encoder: masked LM (BERT)"]
  P --> D["decoder: next token (GPT)"]
  P --> ED["encoder-decoder: span corruption (T5)"]
```

**Q30 · concept.** Why does BERT mask 15% of tokens and then split them 80/10/10?

**Model answer.** Masking 15% gives enough prediction signal without hiding too much context. Of the chosen tokens, 80% become `[MASK]`, 10% stay unchanged and 10% become a random token. If `[MASK]` were always used it would never appear at fine-tuning time, and the model would learn to rely on it; the mix forces it to build a good representation of every token, including unchanged ones.

**Where it lives:** [t235 · Encoder family: BERT → RoBERTa / ALBERT / DeBERTa → ModernBERT](../parts/06-sequence-models-transformers.html#t235)

**Q31 · concept.** Why did next-sentence prediction fail, and what did RoBERTa change?

**Model answer.** NSP was meant to teach sentence relations, but it is mostly solvable from topic and style mismatch, so it added little. RoBERTa removed it, trained longer with bigger batches and more data, switched to dynamic masking and byte-level BPE. ALBERT added cross-layer parameter sharing and a factorized embedding, and DeBERTa added disentangled content and position attention with relative positions.

**Where it lives:** [t235 · Encoder family: BERT → RoBERTa / ALBERT / DeBERTa → ModernBERT](../parts/06-sequence-models-transformers.html#t235)

**Q32 · concept.** What actually changed from GPT-1 to GPT-2 to GPT-3?

**Model answer.** The objective stayed causal language modeling; scale and data changed what it could do. GPT-1 showed pretrain-then-finetune for a decoder. GPT-2 was much larger and showed zero-shot multitask behavior without task-specific heads. GPT-3 went to 175B and made in-context few-shot learning the interface: describe the task in the prompt and the model adapts without weight updates.

**Where it lives:** [t237 · Decoder family: GPT-1 → GPT-2 → GPT-3 → GPT-4](../parts/06-sequence-models-transformers.html#t237)

**Q33 · concept.** How does T5's span corruption work, and what does UL2 add?

**Model answer.** T5 masks random contiguous spans (mean length 3, 15% of tokens), replaces each with a sentinel token, and trains the decoder to output the sentinel followed by the missing span. Every task becomes text-to-text: classification, translation and summarization share one format. UL2 mixes several objectives, including span corruption, prefix-LM and causal denoising, under mode tokens, to get both understanding and generation behavior in one model.

**Where it lives:** [t238 · Encoder-decoder family: T5 → mT5 / FLAN-T5 → UL2 → T5Gemma](../parts/06-sequence-models-transformers.html#t238)

**Q34 · concept.** Encoder-only, decoder-only, encoder-decoder: when do you pick each?

**Model answer.** Encoder-only gives bidirectional representations and is strong for classification, tagging, retrieval and embeddings. Decoder-only is the simplest to scale and serve, handles generation naturally, and supports in-context learning, which is why general LLMs converged there. Encoder-decoder separates reading the input from generating the output and can be more efficient when the output is short relative to a long input, as in translation or summarization; cross-attention is the explicit bridge.

**Where it lives:** [t239 · Choosing a paradigm](../parts/06-sequence-models-transformers.html#t239)

**Q35 · concept.** Greedy, beam, temperature, top-k and top-p: what does each do?

**Model answer.** Greedy takes the argmax each step and can loop or miss a better global path. Beam search keeps the `k` best partial sequences, which helps closed tasks like translation but tends to produce dull text. Temperature rescales logits before softmax, flattening or sharpening the distribution; top-k keeps only the `k` most likely tokens; top-p keeps the smallest set whose cumulative probability exceeds `p`, so the candidate count adapts. Sampling trades likelihood for diversity.

**Where it lives:** [t240 · Decoding strategies](../parts/06-sequence-models-transformers.html#t240)

**Q36 · concept.** What does a probing classifier tell you, and what are the pitfalls?

**Model answer.** You freeze the model, train a small classifier on its hidden states for some property, and if it succeeds the representation likely contains that information. The pitfalls are probe capacity (a strong probe can extract information the model never uses), lack of a control task, and correlation without causation. Pair it with selectivity controls and causal interventions such as ablating a direction or editing activations.

**Where it lives:** [t236 · Looking inside: probing and interpretability](../parts/06-sequence-models-transformers.html#t236)

## 6. Efficient Attention and Long Context

Long reads for this section: [State Space Models & Mamba](../notes/state-space-models-mamba.html) · [Interpretability & Efficient Architectures](../notes/interpretability-efficient-architectures.html)

```mermaid
flowchart LR
  L["sequence length n"] --> Q["dense attention: O(n^2) time and memory"]
  L --> S["sparse: O(n * window)"]
  L --> R["linear / SSM: O(n) recurrence"]
  Q --> F["FlashAttention: exact but IO-aware"]
```

**Q37 · math.** Why is attention quadratic, and what exactly is `O(n^2)`?

**Model answer.** The score matrix has `n` query rows and `n` key columns per head, so computing and normalizing it costs `O(n^2 d)` time and `O(n^2)` memory if materialized. The projections are `O(n d^2)` and the KV cache is `O(n d)` memory, so the quadratic term dominates only when `n` is comparable to or larger than `d`. At long context, prefill is the expensive part; during decode the cost per step is linear in `n` but memory bandwidth for the KV cache is the bottleneck.

**Where it lives:** [t241 · The quadratic wall](../parts/06-sequence-models-transformers.html#t241)

**Q38 · concept.** Compare the main sparse-attention patterns.

**Model answer.** Fixed patterns such as sliding windows capture locality cheaply, and global tokens (Longformer, BigBird) add a few positions that see everything to carry long-range information. LSH attention buckets similar keys and attends within buckets, which is data-dependent but approximate and harder to make hardware-efficient. Learned sparsity selects blocks per query; it can be more accurate but needs training and custom kernels. All of them trade exactness or implementation complexity for `O(n · w)` cost.

**Where it lives:** [t242 · Sparse attention lineage: fixed patterns → LSH → sliding window → learned sparse](../parts/06-sequence-models-transformers.html#t242)

**Q39 · math.** Derive linear attention with the kernel trick.

**Model answer.** Softmax attention computes `out_i = Σ_j sim(q_i, k_j) v_j / Σ_j sim(q_i, k_j)`. If `sim` factorizes as `φ(q_i)^T φ(k_j)`, then `out_i = φ(q_i)^T (Σ_j φ(k_j) v_j^T) / (φ(q_i)^T Σ_j φ(k_j))`. The two sums are a `d × d` state and a `d`-vector that can be accumulated one token at a time, giving `O(n d^2)` total work and constant memory at inference. The catch is that the state is fixed-size and the kernel is a looser approximation of softmax, so recall over long sequences is weaker.

**Where it lives:** [t243 · Linear attention and the recurrent revival: linear → RetNet / RWKV → SSMs → hybrids](../parts/06-sequence-models-transformers.html#t243)

**Q40 · concept.** In Mamba's selective SSM, what is selected and why does it matter?

**Model answer.** The recurrence is `h_t = Ā_t h_{t-1} + B̄_t x_t`, `y_t = C_t h_t`, and Mamba makes `B`, `C` and the step size `Δ` functions of the input. Classic S4 kept them input-independent, which makes the model linear time-invariant and expressible as a convolution; input dependence makes it content-aware, so it can decide what to write, keep or ignore based on the token. That breaks the convolution shortcut, so training uses a hardware-aware parallel scan.

**Where it lives:** [t243 · Linear attention and the recurrent revival: linear → RetNet / RWKV → SSMs → hybrids](../parts/06-sequence-models-transformers.html#t243)

**Q41 · concept.** What is FlashAttention's key idea, and why is it exact?

**Model answer.** It tiles `Q`, `K` and `V` into blocks, loads them into on-chip SRAM, and computes softmax incrementally with a running maximum and running sum, so the full `n × n` score matrix is never written to HBM. It is exact because the online-softmax rescaling is algebraically the same softmax, only reorganized. The backward pass recomputes attention blocks instead of storing them. The result is `O(n)` memory and far fewer HBM reads and writes, which is the real bottleneck. Later versions improve work partitioning, use Hopper's async features, then Blackwell.

**Where it lives:** [t244 · Exact but IO-aware: FlashAttention 1 → 2 → 3 → 4](../parts/06-sequence-models-transformers.html#t244)

**Q42 · math.** Derive KV-cache bytes per token and compare MHA, MQA, GQA and MLA.

**Model answer.** Per token you store one key and one value for every layer and every KV head: `2 × L × H_kv × d_head × bytes`. MHA has `H_kv = H`, MQA has `H_kv = 1`, GQA has `1 < H_kv < H` with each KV head shared by a group of query heads. MLA caches a compressed latent `c_KV` plus a shared RoPE key instead of full K and V, which shrinks the cache further at the cost of up-projections at inference. The 32-layer example above gives 128 KiB/token; GQA with 8 of 32 heads is already a 4× reduction over MHA.

**Where it lives:** [t245 · KV cache and head sharing: MHA → MQA → GQA → MLA](../parts/06-sequence-models-transformers.html#t245)

**Q43 · system design.** How do you serve a long-context model fast?

**Model answer.** Treat prefill and decode separately: prefill is compute-bound and decode is memory-bandwidth-bound. Use continuous batching, PagedAttention or similar KV block management, chunked prefill to interleave, prefix caching for shared prompts, GQA or MLA to shrink the cache, quantization, speculative decoding for decode, and tensor or sequence parallelism when the model or context does not fit. Measure time to first token and output tokens per second separately; a good average can hide a terrible tail.

**Where it lives:** [t246 · Serving: making decode fast](../parts/06-sequence-models-transformers.html#t246)

**Q44 · concept.** How do you extend context beyond the pretraining length?

**Model answer.** For RoPE, you rescale positions: position interpolation compresses them into the trained range, NTK-aware scaling changes the base frequency, and YaRN combines per-dimension scaling with a temperature tweak. Then you fine-tune on long sequences, and use ring attention or sequence parallelism to fit them in memory. ALiBi extrapolates by construction but is less common now. Evaluate with retrieval and long-context benchmarks, because perplexity can look fine while the model fails to use the middle of the context.

**Where it lives:** [t247 · Long context](../parts/06-sequence-models-transformers.html#t247)

**Q45 · concept.** What recent architecture tweaks (2024–26) are worth knowing?

**Model answer.** QK-norm to stabilize attention logits, partial RoPE, gated attention, RMSNorm everywhere, SwiGLU, GQA or MLA, MoE in the FFN, and hybrids that mix a few full-attention layers with linear or sliding-window layers. The theme is that most quality gains now come from data and scale, while these tweaks buy stability or efficiency at fixed quality. Know the trade-off each one makes rather than just the name.

**Where it lives:** [t248 · Recent architecture tweaks (2024–26 papers)](../parts/06-sequence-models-transformers.html#t248)

## 7. Conditional Compute, Merging and Compression

Long read for this section: [Nice to know: The Transformer Variant Zoo](../notes/sequence-models-attention-nice-to-know-the-transformer-variant-zoo.html)

```mermaid
flowchart LR
  X["token x"] --> R["router: softmax, top-k"]
  R --> E1["expert 1"]
  R --> E2["expert 2"]
  R --> E3["expert k"]
  E1 --> Y["y = sum gate * expert(x)"]
  E2 --> Y
  E3 --> Y
```

**Q46 · concept.** How does a top-k MoE layer compute, and what does it save?

**Model answer.** The router computes `x W_r`, takes a softmax and keeps the top `k` experts; the output is `Σ_{i in top-k} g_i · Expert_i(x)` with the gates renormalized. Parameters scale with the number of experts, but FLOPs per token scale only with `k`, so you can grow capacity without growing per-token compute. Memory does not disappear: all experts must be resident or efficiently swapped, which is why expert parallelism and routing balance matter.

**Where it lives:** [t249 · Mixture of Experts lineage: Switch → Mixtral → DeepSeekMoE](../parts/06-sequence-models-transformers.html#t249)

**Q47 · concept.** Why is load balancing needed in MoE, and what is the auxiliary loss?

**Model answer.** The router is trained by the same gradient as everything else, so it can collapse onto a few experts, which wastes capacity and overloads the chosen ones. The Switch-style auxiliary loss is `E · Σ_i f_i · P_i`, where `f_i` is the fraction of tokens routed to expert `i` and `P_i` is its mean router probability; it is minimized when both are uniform. A capacity factor caps tokens per expert and drops overflow, so balance also affects how much is dropped. DeepSeek-V3 adds a bias-based balancing that avoids an auxiliary loss.

**Where it lives:** [t249 · Mixture of Experts lineage: Switch → Mixtral → DeepSeekMoE](../parts/06-sequence-models-transformers.html#t249)

**Q48 · concept.** What are DeepSeekMoE's two main ideas?

**Model answer.** Fine-grained expert segmentation: more, smaller experts so a token's `k` choices can specialize more precisely. Shared experts: a few experts that always fire for every token to capture common knowledge, while routed experts specialize. The result is a better parameter-to-quality ratio at the same active compute, and it is one of the designs that made open MoE models competitive.

**Where it lives:** [t249 · Mixture of Experts lineage: Switch → Mixtral → DeepSeekMoE](../parts/06-sequence-models-transformers.html#t249)

**Q49 · concept.** Explain task arithmetic, TIES, DARE and SLERP in model merging.

**Model answer.** A task vector is `τ = θ_finetuned - θ_base`; adding or subtracting vectors combines or removes capabilities. TIES trims tiny deltas, elects a sign per parameter, and merges only the agreeing ones to reduce interference. DARE randomly drops deltas and rescales the rest, which reduces conflict before merging. SLERP interpolates two models along the sphere instead of linearly. Merging is cheap and needs no data, but it cannot add genuinely new knowledge and interference grows with the number of models.

**Where it lives:** [t250 · Model merging and editing](../parts/06-sequence-models-transformers.html#t250)

**Q50 · concept.** How do ROME and MEMIT edit a fact in a model?

**Model answer.** Causal tracing finds that factual recall concentrates in mid-layer MLP down-projections at the last subject token. ROME computes a rank-one update to that matrix so a chosen key maps to a new value, effectively writing the fact. MEMIT spreads many edits across several layers at once, which scales to thousands of facts. Edits are fast but can damage unrelated behavior, generalize weakly, and are fragile under further fine-tuning.

**Where it lives:** [t250 · Model merging and editing](../parts/06-sequence-models-transformers.html#t250)

**Q51 · concept.** Quantization: PTQ versus QAT, GPTQ versus AWQ, and what actually breaks?

**Model answer.** Post-training quantization rounds a trained model's weights (and maybe activations), while quantization-aware training simulates rounding during training so the model adapts. GPTQ quantizes layer by layer using second-order error compensation; AWQ identifies salient channels from activations and scales them before rounding so the important weights keep precision. The hard part is activation outliers, not weights; W4A16 is common, and KV-cache quantization is a separate decision. Measure task accuracy, not just perplexity.

**Where it lives:** [t251 · Compression and efficiency engineering](../parts/06-sequence-models-transformers.html#t251)

**Q52 · concept.** Pruning versus distillation: what does each buy you?

**Model answer.** Pruning removes weights, heads or whole layers, producing an actually smaller model but often needing recovery fine-tuning; unstructured pruning saves little on real hardware unless you have sparse kernels, so structured pruning is what usually ships. Distillation trains a smaller student on the teacher's logits or outputs, which can compress architecture and transfer dark knowledge, at the cost of a full training run. They compose: prune, then distill to recover.

**Where it lives:** [t251 · Compression and efficiency engineering](../parts/06-sequence-models-transformers.html#t251)

## 8. Transformers Beyond Text

```mermaid
flowchart LR
  I["image"] --> P["patches, e.g. 16x16"]
  P --> T["tokens + positions"]
  T --> TR["Transformer encoder"]
  TR --> H["head: CLS, queries or masks"]
```

**Q53 · concept.** How does a Vision Transformer turn an image into a sequence?

**Model answer.** Split the image into fixed patches, flatten each patch into a vector, project it linearly to the model width, add position embeddings, and run a standard transformer encoder; a CLS token or a pooled output feeds the head. Patches are the tokens, and position is essential because an image has no inherent sequence order. Plain ViT is data-hungry, which is why DeiT used distillation and heavy augmentation, and Swin reintroduced hierarchy.

**Where it lives:** [t252 · Vision Transformer lineage: ViT → DeiT → Swin / PVT / CvT → BEiT → DINOv2 / v3](../parts/06-sequence-models-transformers.html#t252)

**Q54 · concept.** Why does Swin use a hierarchy and shifted windows?

**Model answer.** Vision tasks need multi-scale features, so Swin halves the spatial resolution between stages while doubling channels. Attention is computed inside local windows, giving cost linear in image size instead of quadratic, and shifting the window partition between consecutive blocks lets information cross window boundaries. That combination is much better suited to detection and segmentation than a flat ViT.

**Where it lives:** [t252 · Vision Transformer lineage: ViT → DeiT → Swin / PVT / CvT → BEiT → DINOv2 / v3](../parts/06-sequence-models-transformers.html#t252)

**Q55 · concept.** How does DETR do object detection without anchors or NMS?

**Model answer.** A backbone feeds a transformer encoder-decoder, and a fixed set of learned object queries cross-attends to the image features; each query predicts a class and a box. Training uses bipartite matching (Hungarian algorithm) between predictions and ground truth, then applies the matched classification and box losses, so each object is predicted once and duplicates are suppressed by the loss itself. No anchors, no NMS. It converges slowly; Deformable DETR samples sparse keys, and RT-DETR makes it real-time.

**Where it lives:** [t253 · DETR lineage: DETR → Deformable DETR → RT-DETR → RF-DETR](../parts/06-sequence-models-transformers.html#t253)

**Q56 · concept.** CLIP versus SigLIP: what changed in the loss?

**Model answer.** CLIP trains an image encoder and a text encoder with a symmetric InfoNCE loss: cosine similarities become logits scaled by a temperature, and softmax over the batch treats the other examples as negatives. SigLIP replaces the softmax with a pairwise sigmoid loss, so each image-text pair is an independent binary decision. That removes the global normalization, behaves better at small batch sizes, and is often more efficient.

**Where it lives:** [t254 · Multimodal: fusion → contrastive → LLM-bridged → any-to-any](../parts/06-sequence-models-transformers.html#t254)

**Q57 · concept.** What are the ways to feed an image into a language model?

**Model answer.** Early fusion interleaves image tokens with text tokens and lets the LLM attend to them, sometimes with gated cross-attention (Flamingo). A bridge projects image features into the LLM's embedding space, either with a simple MLP (LLaVA) or a Q-Former that extracts a fixed set of tokens (BLIP-2). Contrastive dual encoders (CLIP) are for retrieval and zero-shot classification rather than generation. Any-to-any models tokenize each modality and generate the next tokens in a shared sequence.

**Where it lives:** [t254 · Multimodal: fusion → contrastive → LLM-bridged → any-to-any](../parts/06-sequence-models-transformers.html#t254)

**Q58 · concept.** What makes SAM promptable, and what did SAM 2 add?

**Model answer.** An image encoder computes features once, a prompt encoder turns points, boxes, masks or text into tokens, and a lightweight mask decoder combines them to output masks; the prompt is part of the input, so one model handles many tasks. It was trained on SA-1B, over a billion masks from 11M images, with a data engine that mixed model-assisted and human annotation. SAM 2 adds a memory bank for video, so masks propagate across frames.

**Where it lives:** [t255 · Segmentation foundation models: SAM → SAM 2 → SAM 3](../parts/06-sequence-models-transformers.html#t255)

**Q59 · concept.** Why is Whisper an encoder-decoder, and what loss does it use?

**Model answer.** A log-mel spectrogram goes through the encoder, and the decoder generates text tokens autoregressively with cross-attention to the audio, so it can handle transcription, translation, timestamps and language identification as different token sequences. It is trained with a plain next-token cross-entropy on 680k hours of weakly supervised audio, not CTC, which is why it can produce punctuation and free-form text without an explicit alignment model. Its zero-shot robustness came from the scale and diversity of the data.

**Where it lives:** [t256 · Speech and audio](../parts/06-sequence-models-transformers.html#t256)

**Q60 · concept.** Where do transformer-based tabular models actually beat gradient boosting?

**Model answer.** FT-Transformer tokenizes each feature (embeddings for categoricals, linear or bucketed projections for numerics) and attends across features, which can capture interactions well but needs enough data. TabPFN is a prior-fitted transformer that performs in-context Bayesian prediction and is excellent on small datasets. On medium and large tabular benchmarks GBDTs remain very strong and fast, so the honest answer is: transform-based models win on small data or when pretraining transfers, and trees win on cost and reliability otherwise.

**Where it lives:** [t257 · Tabular deep learning](../parts/06-sequence-models-transformers.html#t257)
