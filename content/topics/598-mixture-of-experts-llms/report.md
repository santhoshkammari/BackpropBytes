# Mixture-of-Experts LLMs

**Part:** 09 Large Language Models

**Status:** done

## The idea in one line

A Mixture-of-Experts (MoE) layer is a feed-forward block with many copies ("experts") plus a small router. For each token the router picks `k` experts, runs only those, and mixes their outputs by the router weights. The model holds many more parameters, but each token pays for only a slice of them.

## Why it helps: parameters are not FLOPs

A dense transformer uses every weight on every token. Its cost is tied to one number:

```
training FLOPs   ≈ 6 · P · T        (P parameters, T tokens)
inference FLOPs  ≈ 2 · P            per token
```

An MoE breaks that link. `P_total` sets how much the model can store (and how much memory it needs). `P_active` sets how much math one token does. The ratio `P_active / P_total` is the sparsity.

| Model | Total params | Active per token | Experts per layer | Active experts |
|---|---:|---:|---:|---:|
| GShard | 600B | - | - | top-2 |
| GLaM | 1.2T | 96.6B | 64 | 2 |
| Mixtral 8x7B | 46.7B | 12.9B | 8 | 2 |
| DeepSeek-V2 | 236B | 21B | 160 routed + 2 shared | 6 routed |
| DeepSeek-V3 | 671B | 37B | 256 routed + 1 shared | 8 routed |
| Qwen3-235B-A22B | 235B | 22B | 128 | 8 |
| Llama 4 Maverick | 400B | 17B | 128 routed + 1 shared | 1 routed + shared |

The catch is in the last column of the table: **every expert must be in memory even when it is idle**. MoE saves compute, not memory.

## Anatomy of one MoE layer

Attention stays dense. The MoE layer replaces the feed-forward network (FFN) inside a transformer block, and the residual stream and layer norms are unchanged.

```
scores  = x @ W_g            # (T, d) @ (d, N) -> (T, N)
p       = softmax(scores)    # or softmax over the top-k scores only
w, idx  = top_k(p, k)        # (T, k) weights and expert ids
y       = sum_i w_i * E_idx_i(x)   # (T, d)
```

- `T` tokens, hidden size `d`, `N` experts, `k` chosen per token.
- Each expert `E_i` is usually a SwiGLU FFN with its own weights. It is smaller than the dense FFN it replaces (smaller intermediate size), but there are `N` of them.
- The router is one small matrix `W_g` of shape `(d, N)`. That is the only new parameter besides the experts.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: a dense feed-forward block sends every token through one FFN. Bottom: an MoE block sends the token to a router, which picks 2 of 4 experts. Only those 2 run, and their outputs are mixed by the gate weights.">
<defs><marker id="r598a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Dense FFN: every token, every weight</text>
<rect class="bx" x="20" y="40" width="80" height="32" rx="5"/><text class="s" x="60" y="61" text-anchor="middle">token x</text>
<path class="ln" d="M100,56 H140" marker-end="url(#r598a)"/>
<rect class="bxa" x="140" y="36" width="120" height="40" rx="5"/><text class="s" x="200" y="61" text-anchor="middle">one big FFN</text>
<path class="ln" d="M260,56 H300" marker-end="url(#r598a)"/>
<text class="s m" x="310" y="61">y</text>
<line class="gr" x1="20" y1="95" x2="460" y2="95"/>
<text class="h" x="20" y="120">MoE: top-k routing</text>
<rect class="bx" x="20" y="140" width="74" height="32" rx="5"/><text class="s" x="57" y="161" text-anchor="middle">token x</text>
<path class="ln" d="M94,156 H116" marker-end="url(#r598a)"/>
<rect class="bxa" x="116" y="138" width="80" height="36" rx="5"/><text class="s" x="156" y="161" text-anchor="middle">router</text>
<path class="ln" d="M196,156 H214"/>
<path class="ln" d="M214,102 V216"/>
<path class="ln" d="M214,102 H240" marker-end="url(#r598a)"/>
<path class="la" d="M214,140 H240" marker-end="url(#r598a)"/>
<path class="ln" d="M214,178 H240" marker-end="url(#r598a)"/>
<path class="la" d="M214,216 H240" marker-end="url(#r598a)"/>
<rect class="bx" x="240" y="88" width="84" height="28" rx="4"/><text class="s m" x="282" y="107" text-anchor="middle">E1 idle</text>
<rect class="bxa" x="240" y="126" width="84" height="28" rx="4"/><text class="s" x="282" y="145" text-anchor="middle">E2  w = 0.7</text>
<rect class="bx" x="240" y="164" width="84" height="28" rx="4"/><text class="s m" x="282" y="183" text-anchor="middle">E3 idle</text>
<rect class="bxa" x="240" y="202" width="84" height="28" rx="4"/><text class="s" x="282" y="221" text-anchor="middle">E4  w = 0.3</text>
<path class="la" d="M324,140 H370" marker-end="url(#r598a)"/>
<path class="la" d="M324,216 H350 V168 H370" marker-end="url(#r598a)"/>
<rect class="bxo" x="370" y="138" width="80" height="44" rx="5"/><text class="s" x="410" y="157" text-anchor="middle">0.7·E2(x)</text><text class="s" x="410" y="173" text-anchor="middle">+ 0.3·E4(x)</text>
<text class="s m" x="20" y="262">Only the chosen experts do the math.</text>
<text class="s m" x="20" y="282">All N expert weight matrices still sit in memory.</text>
</svg>
<figcaption>The router is a tiny matrix; the experts are the big ones. A token touches k of N experts, so FLOPs are sparse but memory is not.</figcaption>
</figure>

## Routing and top-k gating

### How many experts per token

- **top-1** (Switch Transformer): each token goes to one expert. The cheapest to communicate, and it worked at trillion-parameter scale. But the gate is trivial (weight 1) and a token cannot mix expert views.
- **top-2** (GShard, Mixtral): each token goes to two experts. More compute per token, better quality. Mixtral uses 2 of 8.
- **top-k with many experts** (DeepSeek-V3: 8 of 256; Qwen3: 8 of 128; Llama 4: 1 of 128 plus a shared expert): many small experts, a few active. This is the modern default.

### What the gate computes

Mixtral's gate is the clearest example:

```
G(x) = Softmax(TopK(x · W_g))
y    = sum_i G(x)_i · SwiGLU_i(x)
```

The softmax runs over the top-k logits only, so the k weights sum to 1. DeepSeek-V3 instead uses a sigmoid affinity per expert and normalizes among the selected ones. The original 2017 sparsely-gated layer added learned Gaussian noise to the logits during training ("noisy top-k") so routing kept exploring early on.

Two details that look small but matter:

- **Softmax over all N vs over top-k.** Softmax over all N couples the chosen weights to every unchosen expert. Renormalizing only the top-k decouples them.
- **Gate scale.** Multiplying expert outputs by weights that sum to 1 keeps the output scale stable as `k` changes.

### Router collapse

If one expert wins a little early, it gets more tokens, more gradient, and gets better, so it wins more. The others starve. This positive feedback is called **router collapse**, and it is the reason for every balancing trick in the next section. With expert parallelism it is also a hardware problem: the hot expert's GPU becomes the bottleneck while others idle.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Routing as tensor shapes: x of shape T by d is multiplied by the gate matrix d by N to give scores T by N. Top-2 plus softmax keeps two weights per token, shape T by 2. Those weights mix the outputs of the two chosen experts.">
<defs><marker id="r598b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="84" height="36" rx="4"/><text class="s mono" x="62" y="52" text-anchor="middle">x (T, d)</text>
<text class="s m" x="112" y="53">×</text>
<rect class="bxa" x="126" y="30" width="84" height="36" rx="4"/><text class="s mono" x="168" y="52" text-anchor="middle">W_g (d, N)</text>
<path class="la" d="M210,48 H250" marker-end="url(#r598b)"/>
<rect class="bx" x="250" y="30" width="90" height="36" rx="4"/><text class="s mono" x="295" y="52" text-anchor="middle">s (T, N)</text>
<text class="h" x="20" y="104">One token's scores, N = 4</text>
<rect class="bx" x="20" y="118" width="70" height="30"/><text class="s mono" x="55" y="138" text-anchor="middle">0.05</text>
<rect class="bxa" x="94" y="118" width="70" height="30"/><text class="s mono" x="129" y="138" text-anchor="middle">0.55</text>
<rect class="bx" x="168" y="118" width="70" height="30"/><text class="s mono" x="203" y="138" text-anchor="middle">0.10</text>
<rect class="bxa" x="242" y="118" width="70" height="30"/><text class="s mono" x="277" y="138" text-anchor="middle">0.30</text>
<text class="s m" x="330" y="138">top-2 → keep these</text>
<path class="la" d="M164,148 V176" marker-end="url(#r598b)"/>
<path class="la" d="M312,148 V176" marker-end="url(#r598b)"/>
<rect class="bxo" x="130" y="182" width="70" height="30"/><text class="s mono" x="165" y="202" text-anchor="middle">0.70</text>
<rect class="bxo" x="278" y="182" width="70" height="30"/><text class="s mono" x="313" y="202" text-anchor="middle">0.30</text>
<text class="s m" x="180" y="232">softmax over the 2 kept scores</text>
</svg>
<figcaption>The gate is a linear map plus a top-k and a softmax. The whole routing decision is a few small matrix ops next to the expert FFNs.</figcaption>
</figure>

## Capacity, token dropping and padding

A batch is not perfectly balanced. Some experts get more tokens than others. To keep the tensor shapes fixed (and the all-to-all buffers bounded), GShard and Switch give every expert a buffer:

```
expert capacity = (tokens per batch / number of experts) × capacity factor
```

- Tokens that fit are processed.
- Tokens that overflow are **dropped**: the expert is skipped and the token's representation passes through the residual connection.
- Empty slots are **padding**: the expert still runs on them, wasting FLOPs.

So the capacity factor is a dial. A larger factor means less dropping but more padding, more memory and more communication. Switch typically dropped under 1% of tokens with its auxiliary loss, and the Hugging Face MoE guide suggests top-2 with capacity factor around 1.25 as a starting point.

**Dropless** MoE removes the fixed buffer. MegaBlocks does it with block-sparse matrix multiplication over variable-size expert batches. DeepSeek-V3 also trains without token dropping, then uses redundant expert deployment at inference to absorb skew.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Four experts with capacity 3. Expert 1 receives 5 tokens, so 3 are processed and 2 are dropped. Expert 3 receives 1 token, so 2 slots are padding and still cost compute.">
<defs><marker id="r598c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">capacity = 3 slots per expert</text>
<text class="s m" x="20" y="46">5 tokens arrive at E1, 3 at E2, 1 at E3, 3 at E4</text>
<rect class="bxa" x="30" y="70" width="90" height="30"/><text class="s" x="75" y="90" text-anchor="middle">E1 slot 1</text>
<rect class="bxa" x="30" y="104" width="90" height="30"/><text class="s" x="75" y="124" text-anchor="middle">E1 slot 2</text>
<rect class="bxa" x="30" y="138" width="90" height="30"/><text class="s" x="75" y="158" text-anchor="middle">E1 slot 3</text>
<rect class="bxw" x="30" y="172" width="90" height="26"/><text class="s wa" x="75" y="190" text-anchor="middle">dropped</text>
<rect class="bxw" x="30" y="202" width="90" height="26"/><text class="s wa" x="75" y="220" text-anchor="middle">dropped</text>
<rect class="bxa" x="140" y="70" width="90" height="30"/><text class="s" x="185" y="90" text-anchor="middle">E2 slot 1</text>
<rect class="bxa" x="140" y="104" width="90" height="30"/><text class="s" x="185" y="124" text-anchor="middle">E2 slot 2</text>
<rect class="bxa" x="140" y="138" width="90" height="30"/><text class="s" x="185" y="158" text-anchor="middle">E2 slot 3</text>
<rect class="bxa" x="250" y="70" width="90" height="30"/><text class="s" x="295" y="90" text-anchor="middle">E3 slot 1</text>
<rect class="bx" x="250" y="104" width="90" height="30"/><text class="s m" x="295" y="124" text-anchor="middle">padding</text>
<rect class="bx" x="250" y="138" width="90" height="30"/><text class="s m" x="295" y="158" text-anchor="middle">padding</text>
<rect class="bxa" x="360" y="70" width="90" height="30"/><text class="s" x="405" y="90" text-anchor="middle">E4 slot 1</text>
<rect class="bxa" x="360" y="104" width="90" height="30"/><text class="s" x="405" y="124" text-anchor="middle">E4 slot 2</text>
<rect class="bxa" x="360" y="138" width="90" height="30"/><text class="s" x="405" y="158" text-anchor="middle">E4 slot 3</text>
<text class="s wa" x="30" y="252">Too many tokens: drop (lost compute, keeps the shape).</text>
<text class="s m" x="30" y="268">Too few: pad (wasted compute, keeps the shape).</text>
</svg>
<figcaption>Fixed capacity makes shapes predictable, which the hardware likes. Overflow is dropped and empty slots are padded, so both imbalance directions cost you.</figcaption>
</figure>

## Load balancing

### Auxiliary loss

Switch Transformers use the classic auxiliary loss. For `N` experts and a batch with `T` tokens:

```
f_i = (1/T) · #{tokens sent to expert i}      # fraction of tokens
P_i = (1/T) · Σ_x p_i(x)                      # mean router prob for i
L_aux = α · N · Σ_i f_i · P_i
```

Both vectors are `1/N` when routing is uniform, so `L_aux` is minimized at `1/N` and multiplied by `N` to keep it around 1. Switch uses `α = 1e-2`. Too small and the router collapses; too large and the router is pushed toward a random assignment, which hurts quality.

### Router z-loss

ST-MoE added a loss on the router logits themselves:

```
L_z = (1/B) · Σ_b ( log Σ_j exp(x_{b,j}) )²
```

with coefficient `c_z = 0.001`. It keeps the logits small. Small logits mean small round-off errors in bf16, and the exponential in the softmax is where those errors explode. It stabilizes training without hurting quality.

### Bias-based, auxiliary-loss-free

DeepSeek-V3 follows Loss-Free Balancing (Wang et al., 2024). Each expert has a bias `b_i` that is added to its affinity score *before* the top-k choice:

```
s_i = sigmoid(u_t · e_i) + b_i          # used to pick the top-k
g_i = sigmoid(u_t · e_i) normalized     # used to weight the output
```

After each training step, `b_i` moves by `γ` (0.001): down if expert `i` was overloaded, up if it was underloaded. The bias is not part of the loss, so it adds no gradient that fights the language-modeling objective. A small sequence-wise auxiliary loss (`α = 1e-4`) stays as a safety net.

### Expert Choice

Instead of tokens choosing experts, each expert chooses its top-`C` tokens. Load is balanced by construction, no auxiliary loss needed. Each token can get a different number of experts. The paper reports over 2× faster convergence than Switch top-1 and GShard top-2 in an 8B/64E model.

### Batch-wise vs sequence-wise

A sequence-wise loss enforces balance inside every sequence. A batch-wise (global-batch) loss enforces it only on average. Qwen3 uses a global-batch balancing loss, which lets experts specialize by domain. DeepSeek-V3 argues the same point for its bias method.

| Method | Signal | Gradient? | Used by |
|---|---|---|---|
| Aux loss `α·N·Σ f_i P_i` | token counts + router probs | yes | Switch, GShard, Mixtral |
| Router z-loss | router logit magnitude | yes | ST-MoE |
| Bias update | recent expert load | no | DeepSeek-V3 |
| Expert Choice | experts pick tokens | n/a | research |

## Shared experts and fine-grained experts

DeepSeekMoE made two changes to the standard layer:

1. **Fine-grained expert segmentation.** Split each expert into `m` smaller ones and activate `mK` of them. The same FLOPs, but many more ways to combine experts, so specialization is easier.
2. **Shared expert isolation.** Keep `K_s` experts that every token uses, and let the routed experts specialize. The shared experts absorb common knowledge, so routed experts do not all duplicate it.

DeepSeek-V2 has 2 shared + 160 routed experts and activates 6 routed ones (236B total, 21B active). DeepSeek-V3 has 1 shared + 256 routed and activates 8 (671B total, 37B active). Llama 4 Maverick uses 128 routed experts plus one shared. Qwen3 uses 128 experts, activates 8, and deliberately has no shared expert.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A token goes to the router, which picks 2 of 4 routed experts, and also to one shared expert that always runs. All outputs are added. The shared expert carries common knowledge so the routed experts can specialize.">
<defs><marker id="r598d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="100" width="70" height="32" rx="4"/><text class="s" x="55" y="121" text-anchor="middle">token x</text>
<path class="la" d="M90,116 H120" marker-end="url(#r598d)"/>
<rect class="bxa" x="120" y="98" width="76" height="36" rx="4"/><text class="s" x="158" y="121" text-anchor="middle">router</text>
<path class="la" d="M196,110 H220 V70 H240" marker-end="url(#r598d)"/>
<path class="la" d="M220,116 H240" marker-end="url(#r598d)"/>
<path class="ln" d="M220,122 V162 H240" marker-end="url(#r598d)"/>
<path class="ln" d="M220,128 V196 H240" marker-end="url(#r598d)"/>
<rect class="bxo" x="240" y="54" width="96" height="30" rx="4"/><text class="s" x="288" y="74" text-anchor="middle">E1 routed</text>
<rect class="bxo" x="240" y="100" width="96" height="30" rx="4"/><text class="s" x="288" y="120" text-anchor="middle">E2 routed</text>
<rect class="bx" x="240" y="146" width="96" height="30" rx="4"/><text class="s m" x="288" y="166" text-anchor="middle">E3 routed</text>
<rect class="bx" x="240" y="192" width="96" height="30" rx="4"/><text class="s m" x="288" y="212" text-anchor="middle">E4 routed</text>
<path class="lo" d="M90,108 C100,60 130,40 160,40 H352" marker-end="url(#r598d)"/>
<rect class="bxo" x="352" y="26" width="106" height="30" rx="4"/><text class="s" x="405" y="46" text-anchor="middle">shared expert</text>
<text class="s m" x="30" y="60">always on</text>
<path class="la" d="M336,69 H356 V137"/>
<path class="la" d="M336,115 H356"/>
<path class="la" d="M356,137 H370" marker-end="url(#r598d)"/>
<path class="lo" d="M405,56 V120" marker-end="url(#r598d)"/>
<rect class="bxa" x="370" y="120" width="90" height="34" rx="4"/><text class="s" x="415" y="142" text-anchor="middle">sum</text>
</svg>
<figcaption>The shared expert runs for every token; the routed experts compete for the rest. This frees routed experts to be specialists instead of all learning the same common patterns.</figcaption>
</figure>

## Expert parallelism and the systems view

One expert is a big matrix. With hundreds of experts they do not fit on one device, so **expert parallelism (EP)** spreads them across GPUs (sometimes across nodes).

The cost is movement. A token is created on one GPU but must be processed on the GPU that owns its expert. So each MoE layer does:

1. **Dispatch (all-to-all):** send each token to the GPUs holding its chosen experts.
2. **Expert compute:** each GPU runs its local experts on whatever arrived.
3. **Combine (all-to-all):** send the results back to the token's original GPU.

In vLLM's serving setup, `EP size = TP size × DP size`: attention may be replicated or tensor-parallel, while the expert weights are sharded across the whole EP group. Capacity factor, `k`, and the number of experts per GPU all set the all-to-all volume.

Real system numbers from DeepSeek-V3:

- Training uses EP320 across 8 nodes, with 16-way pipeline parallelism.
- Inference for prefill uses EP32 so each expert gets a large enough batch.
- Cross-node expert communication made the compute-to-communication ratio about 1:1, which is why DeepSeek built DualPipe to overlap them.
- Node-limited routing sends each token to at most 4 nodes, bounding the all-to-all fan-out.

Two more serving tools:

- **Redundant experts**: place extra copies of hot experts so one GPU is not the bottleneck.
- **EPLB (Expert Parallel Load Balancer)** in vLLM: reassign experts to GPUs based on measured load.

On the kernel side, the gathered tokens for one expert are stacked into one matrix multiply ("grouped GEMM"). Fused MoE kernels in vLLM, SGLang and TensorRT-LLM are what make the sparse layer fast instead of a bag of tiny matmuls.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Four GPUs each hold two experts. Tokens are sent by all-to-all dispatch to the GPU that owns their chosen expert, the experts compute, and all-to-all combine returns the results to the starting GPU.">
<defs><marker id="r598e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Experts split across GPUs</text>
<rect class="bx" x="20" y="40" width="100" height="54" rx="4"/><text class="s" x="70" y="60" text-anchor="middle">GPU 0</text><text class="s mono m" x="70" y="80" text-anchor="middle">E1 E2</text>
<rect class="bx" x="132" y="40" width="100" height="54" rx="4"/><text class="s" x="182" y="60" text-anchor="middle">GPU 1</text><text class="s mono m" x="182" y="80" text-anchor="middle">E3 E4</text>
<rect class="bx" x="244" y="40" width="100" height="54" rx="4"/><text class="s" x="294" y="60" text-anchor="middle">GPU 2</text><text class="s mono m" x="294" y="80" text-anchor="middle">E5 E6</text>
<rect class="bx" x="356" y="40" width="100" height="54" rx="4"/><text class="s" x="406" y="60" text-anchor="middle">GPU 3</text><text class="s mono m" x="406" y="80" text-anchor="middle">E7 E8</text>
<path class="la" d="M70,100 V140" marker-end="url(#r598e)"/>
<path class="la" d="M182,100 V140" marker-end="url(#r598e)"/>
<path class="la" d="M294,100 V140" marker-end="url(#r598e)"/>
<path class="la" d="M406,100 V140" marker-end="url(#r598e)"/>
<rect class="bxa" x="20" y="146" width="436" height="40" rx="6"/><text class="s" x="238" y="171" text-anchor="middle">all-to-all dispatch: every token travels to its expert's GPU</text>
<path class="la" d="M70,192 V232" marker-end="url(#r598e)"/>
<path class="la" d="M182,192 V232" marker-end="url(#r598e)"/>
<path class="la" d="M294,192 V232" marker-end="url(#r598e)"/>
<path class="la" d="M406,192 V232" marker-end="url(#r598e)"/>
<rect class="bxo" x="20" y="238" width="436" height="34" rx="6"/><text class="s" x="238" y="260" text-anchor="middle">all-to-all combine: results come back to where the token started</text>
</svg>
<figcaption>Expert parallelism turns a feed-forward layer into two all-to-all exchanges. The math is sparse; the network traffic is not.</figcaption>
</figure>

## How MoE changes serving cost

The short version: **MoE buys FLOPs with memory, and the win depends on batch size and interconnect.**

### Memory

All expert weights must be resident. In bf16:

- Mixtral 8x7B: 46.7B × 2 B ≈ 93 GB of weights, before the KV cache.
- Qwen3-235B-A22B: 235B × 2 B ≈ 470 GB.
- DeepSeek-V3: 671B × 2 B ≈ 1.3 TB in bf16, or ≈ 671 GB at FP8.

A dense model with the same *active* size would need a third of that or less. This is why MoE is a data-center architecture and why quantization matters more for MoE than for dense models: most of the weights are experts.

### Compute

Per token you run the shared part plus `k` experts. Mixtral has 12.9B active parameters, so Mistral describes it as processing input and generating output at the speed and cost of a 12.9B model. A dense 46.7B model would do about 3.6× the math.

### Decode is memory-bound

At batch size 1, each generated token reads the weights it uses. A dense 46.7B model reads ~93 GB per token. Mixtral reads only its ~26 GB of active weights. Fewer bytes moved per token usually means lower latency, which is the real reason MoE is popular for serving.

At large batch, many tokens share each expert read, so the layer becomes compute-bound. Now the problems are imbalance (a hot expert is a straggler) and all-to-all traffic. That is when you need dropless kernels, redundant experts and EPLB. The Hugging Face guide puts it well: MoE pays off in high-throughput settings with many machines; with little VRAM or low traffic, a dense model of the same active size is often better.

### KV cache does not shrink

MoE changes the FFN, not attention. The KV cache is the same as for a dense model with the same hidden size and heads. For long-context serving the cache can dominate memory, and MoE's compute saving buys less than you expect.

### Prefill vs decode

- **Prefill** is a big batched matmul: compute-bound. MoE's FLOP saving shows up directly, but so does expert imbalance.
- **Decode** is one token at a time: memory-bound. MoE's smaller active footprint shows up as lower latency, but only if the expert weights are on the GPU.

### Offloading

Cold experts can live on CPU RAM or NVMe and be copied in when needed. That makes a huge MoE fit on a small machine, at a large latency cost. It is a memory trick, not a speed trick.

| Question | Dense | MoE |
|---|---|---|
| Weights in VRAM | `P` | `P_total` (much larger) |
| Math per token | `2P` | `≈ 2·P_active` |
| KV cache | attention size | same |
| Batch-1 decode | reads all weights | reads active weights |
| Large-batch bottleneck | compute | compute + imbalance + all-to-all |
| Quantization payoff | good | bigger (experts dominate) |

## Training notes

- **Sparse upcycling.** Start from a dense checkpoint, copy the FFN into several experts, and continue training. It reuses sunk cost and is more efficient than training the MoE from scratch (Komatsuzaki et al., 2022).
- **Instability.** Router logits in bf16, big learning rates and rare experts make MoE training jumpy. Standard fixes: compute the router in fp32, use the z-loss, initialize the router small, keep the auxiliary loss modest, and clip updates.
- **Big batches.** More tokens per step means better expert utilization and less all-to-all per token. MoE likes large global batches.
- **Fine-tuning.** Sparse models overfit more easily than dense ones on small tasks. The auxiliary loss can act as a regularizer. Freezing everything except MoE layers can work surprisingly well, since the experts hold most of the parameters.

## What experts learn

It is tempting to say each expert becomes a domain specialist ("the math expert"). The measurements are messier:

- ST-MoE found that encoder experts specialize in shallow patterns, such as punctuation or proper nouns, while decoder experts specialize much less.
- Mixtral's routing analysis found no clean topic split. Consecutive tokens tend to share experts, and the first and last layers look more syntactic than semantic.
- DeepSeek-V3 shows its bias-based balancing produces more specialization than a strong sequence-wise auxiliary loss, because it does not force every sequence to be balanced.

So routing does learn structure, but "expert = topic" is mostly a story, not a measurement.

## A short history

| Year | Work | What changed |
|---|---|---|
| 1991 | Jacobs et al., Adaptive Mixtures of Local Experts | several networks + a gating network |
| 2013 | Eigen et al., deep MoE | stacked MoE layers |
| 2017 | Shazeer et al., Sparsely-Gated MoE | 137B-parameter LSTM, noisy top-k |
| 2020 | GShard | 600B transformer, top-2, capacity, automatic sharding |
| 2021 | Switch Transformer | top-1, trillion parameters, aux loss |
| 2021 | GLaM | 1.2T parameters, 96.6B active, 64 experts |
| 2022 | ST-MoE, Expert Choice | z-loss; experts choose tokens |
| 2023 | Mixtral 8x7B | open-weight MoE goes mainstream |
| 2024 | DeepSeekMoE, DeepSeek-V2, DeepSeek-V3 | fine-grained + shared experts; bias-based balancing |
| 2025 | Qwen3, Llama 4 | many-expert MoE at the frontier |

## Check yourself

1. **Why does Mixtral 8x7B have 46.7B parameters but run like a 13B model?**
   Because only the FFN is replicated into experts. Each token activates 2 of 8 experts, so it uses ~12.9B of the 46.7B parameters for its math. All 46.7B still have to be in memory.

2. **What does the auxiliary load-balancing loss do?**
   It pushes the fraction of tokens per expert (`f_i`) and the mean router probability per expert (`P_i`) toward uniform, by adding `α·N·Σ f_i·P_i` to the training loss. Too weak and routing collapses; too strong and routing becomes noise.

3. **Why is decode memory-bound, and why does MoE help there?**
   One token at a time means arithmetic intensity is low: you are limited by reading weights, not by multiplying. A token uses only `k` experts, so MoE reads fewer weight bytes per token than a dense model of the same total size.

4. **What is expert capacity and what happens when it overflows?**
   Capacity is the fixed number of tokens an expert can process: `(tokens/experts) × capacity factor`. Overflow tokens are dropped (their expert output is skipped and the residual carries them), while unused slots are padded and still cost compute.

5. **Why is expert parallelism expensive?**
   Experts live on different GPUs, so every MoE layer needs an all-to-all dispatch before the expert compute and an all-to-all combine after it. That traffic scales with tokens, `k`, and hidden size, and it can rival the compute itself.

## References

- Jacobs et al., Adaptive Mixtures of Local Experts (1991)
- Shazeer et al., Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer — arXiv:1701.06538
- Lepikhin et al., GShard — arXiv:2006.16668
- Fedus et al., Switch Transformers — arXiv:2101.03961
- Du et al., GLaM: Efficient Scaling of Language Models with Mixture-of-Experts — arXiv:2112.06905
- Zoph et al., ST-MoE: Designing Stable and Transferable Sparse Expert Models — arXiv:2202.08906
- Zhou et al., Mixture-of-Experts with Expert Choice Routing — arXiv:2202.09368
- Gale et al., MegaBlocks: Efficient Sparse Training with Mixture-of-Experts — arXiv:2211.15841
- Komatsuzaki et al., Sparse Upcycling — arXiv:2212.05055
- Jiang et al., Mixtral of Experts — arXiv:2401.04088
- Dai et al., DeepSeekMoE — arXiv:2401.06066
- DeepSeek-AI, DeepSeek-V2 — arXiv:2405.04434
- DeepSeek-AI, DeepSeek-V3 Technical Report — arXiv:2412.19437
- Wang et al., Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts — arXiv:2408.15664
- Yang et al., Qwen3 Technical Report — arXiv:2505.09388
- Meta, Llama 4 blog: https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Hugging Face, "Mixture of Experts Explained": https://huggingface.co/blog/moe
- Mistral AI, "Mixtral of experts": https://mistral.ai/news/mixtral-of-experts/
- vLLM, Expert Parallel Deployment: https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html
