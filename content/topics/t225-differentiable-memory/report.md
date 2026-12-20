# 225 — Side road: differentiable memory: Neural Turing Machines, The Differentiable Everything Insight

**Part:** 06 Sequence Models & Transformers
**Status:** done
**Started:** 2026-12-21
**Method:** Read the primary papers, then follow the same read operation through four notations; keep only what two sources agree on.

## What we are looking at

A recurrent network with a separate, addressable memory matrix: the controller decides what to store and what to fetch, and the memory is read and written through *soft* attention instead of hard addresses. The two subtopics are the machine itself (Neural Turing Machines, the `L2` "scratch paper" idea) and the insight that makes it train: every discrete memory operation is replaced by a differentiable weighted average, so gradients flow from the output all the way back into the addresses.

The surprising part is not that it works. It is that the *read* half of it is ordinary attention, and attention is what survived. NTM writes to memory; the transformer dropped the write and kept the read.

## The one idea

A Turing machine has a tape and a head that jumps to one cell. The jump is not differentiable: you cannot nudge an index by 0.01 and watch the output change smoothly. NTM keeps the tape (a memory matrix) but replaces the jump with a distribution over cells:

```text
w_t ∈ Δ^N        (a weighting over N memory locations, non-negative, sums to 1)
r_t = Σ_i w_t(i) · M_t(i)        read: a convex combination of rows
M_t(i) = M_{t-1}(i) · (1 − w_t(i)·e_t) + w_t(i)·a_t     write: erase, then add
```

Every operation is now a weighted sum or a product of smooth functions, so the whole computation is differentiable with respect to both the memory contents and the controller parameters that produced `w_t`. That is the "differentiable everything" move: replace a discrete choice with its expectation, and let gradient descent optimise through the expectation.

## Deep reads

### 1. Neural Turing Machines (Graves, Wayne, Danihelka, 2014)

**URL:** https://arxiv.org/abs/1410.5401

- The NTM is a neural-network controller coupled to a memory bank. The controller sees the input and emits the output; the memory is touched by *heads*, which are just extra controller outputs that parameterise read and write operations.
- The paper's own framing: "every component of the architecture is differentiable, making it straightforward to train with gradient descent". It achieves this with "'blurry' read and write operations that interact to a greater or lesser degree with all the elements in memory (rather than addressing a single element, as in a normal Turing machine or digital computer)."
- **Read.** Let `M_t` be the `N × M` memory matrix (`N` locations, `M` elements per location) and `w_t` the normalised weighting from a read head, with `Σ_i w_t(i) = 1` and `0 ≤ w_t(i) ≤ 1`. The read vector is `r_t ← Σ_i w_t(i) M_t(i)`. This is "clearly differentiable with respect to both the memory and the weighting".
- **Write.** Inspired by LSTM input and forget gates, a write is two steps. Erase: `M̃_t(i) ← M_{t−1}(i)[1 − w_t(i)e_t]`, where `e_t ∈ (0,1)^M`. Add: `M_t(i) ← M̃_t(i) + w_t(i)a_t`, where `a_t` is the add vector. A location is fully reset only when both the weighting and the erase element are 1; if either is 0, memory is unchanged. Multiple write heads commute because the operations are elementwise.
- **Two addressing mechanisms.**
  - *Content-based:* the head emits a key `k_t` and a positive key strength `β_t`; the weighting is `w^c_t(i) = exp(β_t K[k_t, M_t(i)]) / Σ_j exp(β_t K[k_t, M_t(j)])`, with cosine similarity `K[u,v] = u·v / (‖u‖‖v‖)`. This is a softmax over key–memory similarity, and it is exactly the attention score shape.
  - *Location-based:* interpolate the content weighting with the previous one using a gate `g_t` (`w^g_t ← g_t w^c_t + (1 − g_t) w_{t−1}`), then rotate it by a shift distribution `s_t` (a circular convolution `w̃_t(i) ← Σ_j w^g_t(j) s_t(i−j)`), then sharpen with `γ_t ≥ 1` (`w_t(i) ← w̃_t(i)^γ_t / Σ_j w̃_t(j)^γ_t`).
- The gate `g_t` chooses between content and location: `g=0` keeps the old address, `g=1` jumps by content. The shift lets a head iterate `n, n+1, n+2, …`; sharpening stops the weighting from smearing over neighbours as it shifts.
- **Experiments.** Copy (8-bit random vectors, lengths randomised 1–20), repeat copy, associative recall, dynamic n-grams, priority sort (20 input vectors, output the 16 highest-priority ones). All are supervised sequence tasks trained with RMSProp and a cross-entropy objective.
- **Copy generalisation.** The network trained on length ≤ 20 continued to copy far longer sequences; the memory of 128 locations was the limiting factor, and at length 120 there was "one global error" (a duplicated vector pushing the rest back one step). An LSTM baseline degrades sharply beyond length 20.
- **Parameter count.** "The number of parameters does not increase with the number of memory locations" (Table 1–3 settings are controller/LSTM sizes plus a `128 × 20` memory). Memory is data, not weights.
- **Why it matters here.** The copy solution is an algorithm: content-address the start, then shift-and-read through consecutive rows. The network learned a loop and a data structure (an array), not a lookup table.

<figure class="dg">
<svg viewBox="0 0 460 288" role="img" aria-label="NTM structure: a controller between input and output, a read head and a write head below it, and a memory matrix. Read returns a weighted sum of memory rows. Write erases and adds.">
<defs><marker id="r225aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r225ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r225ac" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Neural Turing Machine (2014)</text>
<text class="mono" x="20" y="65">x_t</text>
<path class="ln" d="M44,60 H138" marker-end="url(#r225aa)"/>
<rect class="bxa" x="140" y="40" width="180" height="40" rx="6"/>
<text x="230" y="65" text-anchor="middle">controller</text>
<path class="ln" d="M320,60 H336" marker-end="url(#r225aa)"/>
<text class="mono" x="340" y="65">y_t</text>
<rect class="bxa" x="130" y="108" width="90" height="28" rx="4"/>
<text class="s" x="175" y="127" text-anchor="middle">read head</text>
<rect class="bxo" x="240" y="108" width="90" height="28" rx="4"/>
<text class="s" x="285" y="127" text-anchor="middle">write head</text>
<path class="la" d="M195,80 V106" marker-end="url(#r225ab)"/>
<path class="lo" d="M265,80 V106" marker-end="url(#r225ac)"/>
<rect class="bx" x="100" y="180" width="260" height="70" rx="4"/>
<path class="gr" d="M100,197 H360 M100,215 H360 M100,232 H360"/>
<path class="gr" d="M152,180 V250 M204,180 V250 M256,180 V250 M308,180 V250"/>
<path class="la" d="M175,178 V138" marker-end="url(#r225ab)"/>
<path class="lo" d="M285,138 V178" marker-end="url(#r225ac)"/>
<text class="s ac" x="181" y="162">r = Σ w_i M_i</text>
<text class="s ok" x="291" y="162">erase + add</text>
<text class="s m" x="230" y="270" text-anchor="middle">memory M: N locations × W</text>
</svg>
<figcaption>The controller emits a weighting per head. A read is a weighted sum of memory rows; a write erases then adds, and both are differentiable.</figcaption>
</figure>

### 2. Differentiable Neural Computer (Graves et al., Nature 2016)

**URL:** https://www.nature.com/articles/nature20101 (open manuscript: https://arxiv.org/abs/1603.08861)

- DNC is the NTM grown into a usable computer: an LSTM controller plus a memory matrix, with read and write heads whose weightings are distributions over rows. The read is literally `r = Σ_i M[i, ·] w[i]`.
- **Three attentions**, where NTM had content + location:
  1. *Content lookup.* A key is compared to each location by cosine similarity; the scores become a weighting. Because a partially matching key can still focus a location, this gives key–value retrieval: the value read includes information that was not in the key. This is what made graph data work.
  2. *Temporal links.* An `N × N` matrix `L` records write order: `L[i,j] ≈ 1` if `i` was the next location written after `j`. Multiplying `Lw` shifts focus forward to locations written after those in `w`; `Lᵀw` shifts backward. This recovers a sequence in the order it was presented, regardless of where it sits in memory.
  3. *Allocation.* A usage vector `u ∈ [0,1]^N` tracks how full each location is. The write head gets a weighting over unused locations; free gates can lower usage after a read, so memory is reused. The paper notes this lets a DNC trained with one memory size run with a larger memory without retraining.
- **Why not just NTM.** The DNC paper's comparison section is the cleanest critique: NTM cannot keep allocated blocks from overlapping and interfering; it cannot free locations for reuse on long sequences; and it preserves order only while the head keeps iterating through consecutive locations, losing it as soon as a content jump happens. DNC's allocation, free gates and temporal links fix exactly those three.
- **bAbI results** (20 synthetic QA tasks, mean error over 20 runs, Table 1 best results): DNC 3.8–4.3%, NTM 20.1%, LSTM 25.2%, MemN2N 7.5% (joint) / 4.2% (single task). DNC failed 2 tasks at the >5% threshold; NTM failed 16 and the LSTM 15. Hyper-parameters: memory `256 × 64` or `256 × 32`, 4 or 8 read heads.
- **Graph tasks.** Shortest path, path traversal and inference on random graphs; a DNC trained on 256 locations was tested across memory sizes and still used all the memory it was given. The authors read this as memory being independent of processing.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="The three DNC attentions: content lookup by cosine similarity, temporal links that move forward or backward through write order, and allocation that hands the write head unused locations based on a usage vector.">
<defs><marker id="r225ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">DNC (2016): three attentions</text>
<text class="s m" x="20" y="50">1. content lookup</text>
<text class="s mono" x="180" y="50">w ∝ softmax(β · cos(k, M_i))</text>
<rect class="bx" x="180" y="60" width="24" height="16"/>
<rect class="bxa" x="204" y="60" width="24" height="16"/>
<rect class="bx" x="228" y="60" width="24" height="16"/>
<rect class="bx" x="252" y="60" width="24" height="16"/>
<rect class="bx" x="276" y="60" width="24" height="16"/>
<rect class="bx" x="300" y="60" width="24" height="16"/>
<text class="s m" x="336" y="72">key match</text>
<text class="s m" x="20" y="116">2. temporal links</text>
<rect class="bx" x="180" y="100" width="36" height="24"/>
<text class="s mono" x="198" y="117" text-anchor="middle">1</text>
<rect class="bx" x="236" y="100" width="36" height="24"/>
<text class="s mono" x="254" y="117" text-anchor="middle">2</text>
<rect class="bx" x="292" y="100" width="36" height="24"/>
<text class="s mono" x="310" y="117" text-anchor="middle">3</text>
<rect class="bx" x="348" y="100" width="36" height="24"/>
<text class="s mono" x="366" y="117" text-anchor="middle">4</text>
<path class="la" d="M216,112 H234" marker-end="url(#r225ba)"/>
<path class="la" d="M272,112 H290" marker-end="url(#r225ba)"/>
<path class="la" d="M328,112 H346" marker-end="url(#r225ba)"/>
<text class="s ac" x="180" y="142">L w → next</text>
<text class="s ac" x="286" y="142">Lᵀ w → prev</text>
<text class="s m" x="20" y="182">3. allocation</text>
<text class="s" x="180" y="182">usage u</text>
<rect class="bxw" x="180" y="190" width="30" height="18"/>
<text class="s mono" x="195" y="204" text-anchor="middle">1</text>
<rect class="bxw" x="212" y="190" width="30" height="18"/>
<text class="s mono" x="227" y="204" text-anchor="middle">1</text>
<rect class="bx" x="244" y="190" width="30" height="18"/>
<text class="s mono" x="259" y="204" text-anchor="middle">0</text>
<rect class="bx" x="276" y="190" width="30" height="18"/>
<text class="s mono" x="291" y="204" text-anchor="middle">0</text>
<text class="s" x="180" y="228">alloc a</text>
<rect class="bx" x="180" y="236" width="30" height="18"/>
<text class="s mono" x="195" y="250" text-anchor="middle">0</text>
<rect class="bx" x="212" y="236" width="30" height="18"/>
<text class="s mono" x="227" y="250" text-anchor="middle">0</text>
<rect class="bxo" x="244" y="236" width="30" height="18"/>
<text class="s mono" x="259" y="250" text-anchor="middle">.5</text>
<rect class="bxo" x="276" y="236" width="30" height="18"/>
<text class="s mono" x="291" y="250" text-anchor="middle">.5</text>
<text class="s m" x="330" y="204">free gates</text>
<text class="s m" x="330" y="220">lower usage</text>
</svg>
<figcaption>Content finds a location by its value, links recover the order of writes, and allocation reuses locations that are no longer needed.</figcaption>
</figure>

### 3. Memory Networks (Weston, Chopra, Bordes, 2014) and End-to-End Memory Networks (Sukhbaatar et al., 2015)

**URLs:** https://arxiv.org/abs/1410.3916, https://arxiv.org/abs/1503.08895

- Memory Networks put a long-term memory next to a learned controller and split the job into four components: `I` (input feature map), `G` (generalisation, which updates memory), `O` (output feature map, which reads it) and `R` (response). The motivating task is question answering over a set of stored sentences: store the text, read the relevant slots, answer.
- End-to-End Memory Networks make the read soft and train the whole thing with backpropagation. The memory is a set of vectors; a question vector is compared with each slot, the scores go through softmax, and the output is the weighted sum of the slot contents. Stacking several such layers gives multiple *hops* over the same memory.
- That is the same operation as NTM's read, with the memory being a bag of sentences rather than a tape, and with no write head during inference. The family now has two branches: a controller that addresses external storage (memory networks), and a controller that addresses its own input (attention).

### 4. Attention: Bahdanau 2014 → Transformer 2017

**URLs:** https://arxiv.org/abs/1409.0473, https://arxiv.org/abs/1706.03762

- Bahdanau, Cho and Bengio use attention in an RNN encoder–decoder for translation: the decoder builds a context vector as a weighted sum of encoder states, with weights from a small alignment network. It is NTM's read, with the encoder states as memory and no write.
- The Transformer removes recurrence entirely: `Attention(Q,K,V) = softmax(QKᵀ/√d_k)V`. Every token is a query against every other token, all positions in parallel. Multi-head attention is several read heads at once.
- The line from NTM to attention is therefore short and literal: `r = Σ_i w_i M_i` with `w = softmax(scores)` is `softmax(QKᵀ)V` with the memory rows as keys and values. The difference is what is addressed: NTM addresses an external, writable matrix one time step at a time; the Transformer addresses the token sequence all at once, and the "memory" is whatever is in context.

<figure class="dg">
<svg viewBox="0 0 460 292" role="img" aria-label="A central box holds the read equation, read equals sum of w i times M i. Four boxes around it name the family: NTM 2014, Memory Networks 2014, DNC 2016 and Transformer 2017, each connected to the centre.">
<rect class="bxa" x="140" y="116" width="180" height="60" rx="8"/>
<text class="mono" x="230" y="142" text-anchor="middle">read = Σ w_i M_i</text>
<text class="s m" x="230" y="162" text-anchor="middle">w = softmax(scores)</text>
<rect class="bx" x="20" y="34" width="150" height="36" rx="5"/>
<text class="s" x="95" y="57" text-anchor="middle">NTM (2014)</text>
<rect class="bx" x="290" y="34" width="150" height="36" rx="5"/>
<text class="s" x="365" y="57" text-anchor="middle">Transformer (2017)</text>
<rect class="bx" x="20" y="222" width="150" height="36" rx="5"/>
<text class="s" x="95" y="245" text-anchor="middle">Memory Networks (2014)</text>
<rect class="bx" x="290" y="222" width="150" height="36" rx="5"/>
<text class="s" x="365" y="245" text-anchor="middle">DNC (2016)</text>
<path class="ln" d="M95,70 V92 H170 V114"/>
<path class="ln" d="M365,70 V92 H290 V114"/>
<path class="ln" d="M95,222 V200 H170 V178"/>
<path class="ln" d="M365,222 V200 H290 V178"/>
</svg>
<figcaption>Four names, one read: a normalised weighting over stored rows, followed by a weighted sum.</figcaption>
</figure>

### 5. What came after: the memory keeps coming back

- **MANN** (Santoro et al., 2016, arXiv:1605.06065): a memory-augmented network for one-shot learning; the memory is a key–value store read by content, so a new example can be written once and reused.
- **RAG** (Lewis et al., 2020, arXiv:2005.11401): parametric memory (a seq2seq model) plus non-parametric memory (a dense vector index of Wikipedia) accessed by a neural retriever. The abstract's own framing is "differentiable access to explicit non-parametric memory".
- **MemGPT** (Packer et al., 2023, arXiv:2310.08560): virtual context management with OS-style memory tiers, moving data between a small context window and larger storage.
- **Memory layers** (Berges et al., 2024, arXiv:2412.09764): a trainable key–value lookup that adds parameters without adding FLOPs; scaled to 128B memory parameters and 1T tokens.
- **Titans** (Behrouz et al., 2024, arXiv:2501.00663): a neural long-term memory module alongside attention, which is framed as short-term memory.
- **Test-time training** (Sun et al., 2024, arXiv:2407.04620): the hidden state itself is a model, and the update rule is a step of self-supervised learning on the input.

The wheel turns: external memory → attention over context → context too small → retrieval and memory layers again.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A timeline on a vertical line: 2014 NTM and Memory Networks, 2015 End-to-End Memory Networks, 2016 DNC, 2017 Transformer, 2020 RAG, 2024 memory layers, Titans and test-time training.">
<text class="h" x="20" y="20">One idea, many names</text>
<path class="ln" d="M90,38 V212"/>
<circle class="fa" cx="90" cy="48" r="4"/>
<text class="s mono m" x="78" y="52" text-anchor="end">2014</text>
<text class="s" x="104" y="52">NTM, Memory Networks</text>
<circle class="fa" cx="90" cy="82" r="4"/>
<text class="s mono m" x="78" y="86" text-anchor="end">2015</text>
<text class="s" x="104" y="86">End-to-End Memory Networks</text>
<circle class="fa" cx="90" cy="116" r="4"/>
<text class="s mono m" x="78" y="120" text-anchor="end">2016</text>
<text class="s" x="104" y="120">DNC</text>
<circle class="fa" cx="90" cy="150" r="4"/>
<text class="s mono m" x="78" y="154" text-anchor="end">2017</text>
<text class="s" x="104" y="154">Transformer</text>
<circle class="fa" cx="90" cy="184" r="4"/>
<text class="s mono m" x="78" y="188" text-anchor="end">2020</text>
<text class="s" x="104" y="188">RAG</text>
<circle class="fa" cx="90" cy="218" r="4"/>
<text class="s mono m" x="78" y="222" text-anchor="end">2024</text>
<text class="s" x="104" y="222">memory layers, Titans, TTT</text>
</svg>
<figcaption>The external-memory idea never disappeared; it returned as retrieval and as extra memory layers once context windows became the bottleneck.</figcaption>
</figure>

## The differentiable everything insight

The phrase names a general recipe, not just NTM:

1. **Write the discrete operation as a distribution.** A head that would pick index `i` becomes a weighting `w` over all `i`.
2. **Make the result an expectation.** Read `= Σ_i w_i M_i`, write `= M · (1 − w e) + w a`, address `= softmax(scores)`.
3. **Let the loss see through it.** Because every step is a sum/product of differentiable functions, `∂L/∂M` and `∂L/∂θ_controller` both exist, and the memory contents and the addressing policy are learned by the same gradient descent.

The same recipe shows up whenever a network must make a choice that used to be symbolic: softmax instead of argmax, attention instead of indexing, gating instead of branching, a weighted sum instead of a pointer. The cost is that every "choice" is really a mixture, which is why sharpening (`γ`), temperature (`β`) and sparsity tricks exist: a fully soft mixture leaks.

## Equations, in one place

```text
read:        r_t = Σ_i w_t(i) M_t(i),   Σ_i w_t(i) = 1,  0 ≤ w_t(i) ≤ 1
erase:       M̃_t(i) = M_{t−1}(i) · (1 − w_t(i) e_t)
add:         M_t(i) = M̃_t(i) + w_t(i) a_t
content:     w^c_t(i) = softmax_i(β_t · cos(k_t, M_t(i)))
interpolate: w^g_t = g_t w^c_t + (1 − g_t) w_{t−1}
shift:       w̃_t(i) = Σ_j w^g_t(j) s_t(i − j)      (circular)
sharpen:     w_t(i) = w̃_t(i)^γ_t / Σ_j w̃_t(j)^γ_t
attention:   Attn(Q,K,V) = softmax(QKᵀ / √d_k) V
```

The last line is the first line with `M = V`, `w = softmax(QKᵀ/√d_k)`, and all positions processed in parallel.

## What survived and what did not

**Survived:**
- The read: weighted sum over memory, softmax weights. This is attention, and it is the core of the transformer.
- Content-based addressing: keys that partially match still retrieve the full value.
- The multi-head idea: several read heads read different things at once.
- External memory as a concept: retrieval, KV caches, memory layers, agent memory.

**Faded (for a while):**
- The writable memory matrix with allocation, free gates and temporal links. It is sequential (one controller step at a time), hard to train, and does not parallelise across a sequence the way attention does.
- The Turing-machine framing as an engineering goal. The models are not general computers; they are RNNs with a scratchpad that helps on algorithmic tasks.

**Came back:**
- Retrieval-augmented generation and vector stores: the memory is outside the weights again.
- Memory layers and test-time memory: extra key–value capacity that is not a dense FFN.
- Agent memory (MemGPT-style tiers): the OS analogy is explicit.

## Gotchas

- **A soft address is not an address.** The weighting can spread over many locations, so writes interfere and reads blur. NTM's sharpening and DNC's allocation are patches for exactly this.
- **Memory size caps generalisation.** NTM's copy generalised to length 120 only because it had 128 locations; beyond that the shifts wrapped around and overwrote.
- **Parameters vs memory.** In NTM the memory adds no parameters, only activations and compute. In the transformer the "memory" is the token activations, and its size is the context length.
- **Sequential cost.** An NTM/DNC must run its controller for every time step; a transformer processes all positions in parallel during training. This is the practical reason the write-head branch lost.
- **Differentiable ≠ interpretable.** The heads can be inspected (the papers do), but nothing forces them to learn a clean algorithm; the copy/sort analyses worked because the tasks were simple.

## Open questions

- Is external writable memory still needed, or is a long enough attention window plus retrieval enough?
- Can allocation and temporal links be made parallel, or do they inherently need sequential state?
- Memory layers and test-time training add capacity without FLOPs; do they recover the NTM's algorithmic generalisation or only more facts?

## Sources

- Graves, Wayne, Danihelka. *Neural Turing Machines.* arXiv:1410.5401, 2014. https://arxiv.org/abs/1410.5401
- Graves et al. *Hybrid computing using a neural network with dynamic external memory.* Nature 538, 471–476 (2016). https://www.nature.com/articles/nature20101
- Weston, Chopra, Bordes. *Memory Networks.* arXiv:1410.3916, 2014. https://arxiv.org/abs/1410.3916
- Sukhbaatar, Szlam, Weston, Fergus. *End-To-End Memory Networks.* arXiv:1503.08895, 2015. https://arxiv.org/abs/1503.08895
- Bahdanau, Cho, Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate.* arXiv:1409.0473, 2014. https://arxiv.org/abs/1409.0473
- Vaswani et al. *Attention Is All You Need.* arXiv:1706.03762, 2017. https://arxiv.org/abs/1706.03762
- Santoro et al. *One-shot Learning with Memory-Augmented Neural Networks.* arXiv:1605.06065, 2016. https://arxiv.org/abs/1605.06065
- Olah, Carter. *Attention and Augmented Recurrent Neural Networks.* Distill, 2016. https://distill.pub/2016/augmented-rnns/
- Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* arXiv:2005.11401, 2020. https://arxiv.org/abs/2005.11401
- Packer et al. *MemGPT: Towards LLMs as Operating Systems.* arXiv:2310.08560, 2023. https://arxiv.org/abs/2310.08560
- Berges et al. *Memory Layers at Scale.* arXiv:2412.09764, 2024. https://arxiv.org/abs/2412.09764
- Behrouz, Zhong, Mirrokni. *Titans: Learning to Memorize at Test Time.* arXiv:2501.00663, 2024. https://arxiv.org/abs/2501.00663
- Sun et al. *Learning to (Learn at Test Time): RNNs with Expressive Hidden States.* arXiv:2407.04620, 2024. https://arxiv.org/abs/2407.04620
- Wikipedia. *Neural Turing machine.* https://en.wikipedia.org/wiki/Neural_Turing_machine
