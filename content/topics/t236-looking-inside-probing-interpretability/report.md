# 236 — Looking inside: probing and interpretability

**Part:** 06 Sequence Models & Transformers
**Section:** Pretraining Paradigms: Encoder, Decoder, Encoder-Decoder
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A trained transformer is a stack of matrix multiplies, but its behavior is not random: heads route information, layers build representations, and some computations are local enough to name. This topic covers the four standard ways of looking inside, in the order their evidence gets stronger:

1. **Attention heatmaps** — where does information get routed? A *description* of a weighted average.
2. **Probing classifiers** — is some property (part of speech, syntax, entity type) *linearly decodable* from a layer? A *correlation*.
3. **BERTology** — what did hundreds of such studies collectively find about BERT-family encoders? An *empirical map*.
4. **Mechanistic interpretability** — which heads, neurons and features implement which algorithm? A *mechanism*, ideally backed by causal interventions.

The single most useful habit in this topic is to name the claim a method can support. "This head attends to the object" is an observation. "This layer encodes syntax" is a probe result. "Removing this head breaks the behavior" is causal. "These two heads implement induction" is a mechanism. Most interpretability errors are a claim of one kind dressed up as another.

## 1. Attention heatmaps and why they lie

### What a heatmap actually plots

For one head in one layer, attention is

```
A = softmax(Q Kᵀ / √d_k)          A[i, j] = how much query i reads key j
head_out = A V W_O                each row is a convex combination of value vectors
```

A heatmap draws `A`. Three properties follow directly from that formula:

- **Every row sums to 1.** Weights are comparable only *within* a row. A 0.3 in a 4-token sentence and a 0.3 in a 400-token document mean different things, and a head that looks "spread out" may simply have more tokens competing for the same mass.
- **The weight is on keys, but the output is built from values.** A head can attend almost entirely to one token whose value vector is nearly annihilated by `W_O`, contributing nothing; a head can attend 2% to a token that carries the decisive feature. The OV circuit, not the heatmap, decides what is written.
- **Attention is one input to the residual stream among many.** Every head's output is *added* to the stream, alongside the token embedding and the MLP. Information can reach a later layer without ever being attended to.

### The layer-mixing problem

By layer 8, the vector being attended to is not the token embedding any more; it is a mixture of everything the previous seven layers wrote. Raw attention at layer 8 therefore shows "which mixed position this mixed position read", not "which input token caused the prediction". Abnar & Zuidema (2020) make exactly this point and propose **attention rollout** (multiply the layer matrices, after adding the residual) and **attention flow** (treat attention as a flow network and compute max-flow) as better approximations of input relevance. Their evaluation: both correlate better with input-ablation importance and input gradients than raw attention does.

### The adversarial-attention argument

Jain & Wallace (2019) ran a broad set of experiments across NLP tasks and found that attention weights are often uncorrelated with gradient-based feature importance, and, more damagingly, that one can find *very different* attention distributions that produce *the same predictions*. If two incompatible heatmaps "explain" the same output equally well, neither is a unique explanation.

Wiegreffe & Pinter (2019) pushed back. Their argument: the adversarial test depends on assumptions about how attention is trained, and it should compare against a uniform-attention baseline, account for seed variance, use frozen pretrained weights, and use an end-to-end adversarial training protocol. They propose four tests and show that even when adversarial distributions can be found, they do not pass a simple diagnostic. The debate did not fully resolve; the practical consensus is narrower:

- Serrano & Smith (2019) manipulated attention in trained classifiers and measured the effect on predictions. They found attention *noisily* predicts importance: sometimes yes, sometimes the gradient ranking is better, and it is by no means a fail-safe indicator.
- Clark et al. (2019) looked at BERT's 144 heads and found that a large fraction of attention mass goes to delimiters ([SEP], [CLS]) and punctuation, while some heads do track syntax (direct objects, determiners, objects of prepositions). A heatmap is a good picture of *that* behavior.

So: attention is a **routing map**, not a **reason**. It shows which roads had traffic; it does not show why the driver chose the destination.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two attention heatmaps for the same four-token input. In the left one the query damaged attends strongly to book; in the right one it attends strongly to the. Both produce the same next-token prediction, so a heatmap shows routing, not the reason for a prediction.">
<text class="h" x="20" y="24">Same prediction, two attention maps</text>
<text class="s" x="20" y="48">tokens:</text>
<text class="s mono" x="80" y="48">1 the</text>
<text class="s mono" x="145" y="48">2 book</text>
<text class="s mono" x="220" y="48">3 arrived</text>
<text class="s mono" x="310" y="48">4 damaged</text>
<text class="s m" x="100" y="72" text-anchor="middle">head 3, layer 8</text>
<text class="s m" x="320" y="72" text-anchor="middle">another head, same logits</text>
<rect class="bx" x="60" y="82" width="20" height="20"/><rect class="bx" x="80" y="82" width="20" height="20"/><rect class="bx" x="100" y="82" width="20" height="20"/><rect class="bx" x="120" y="82" width="20" height="20"/>
<rect class="bx" x="60" y="102" width="20" height="20"/><rect class="bx" x="80" y="102" width="20" height="20"/><rect class="bx" x="100" y="102" width="20" height="20"/><rect class="bx" x="120" y="102" width="20" height="20"/>
<rect class="bx" x="60" y="122" width="20" height="20"/><rect class="bx" x="80" y="122" width="20" height="20"/><rect class="bx" x="100" y="122" width="20" height="20"/><rect class="bx" x="120" y="122" width="20" height="20"/>
<rect class="bx" x="60" y="142" width="20" height="20"/><rect class="fa" x="80" y="142" width="20" height="20"/><rect class="bx" x="100" y="142" width="20" height="20"/><rect class="bx" x="120" y="142" width="20" height="20"/>
<text class="s m" x="54" y="97" text-anchor="end">1</text>
<text class="s m" x="54" y="117" text-anchor="end">2</text>
<text class="s m" x="54" y="137" text-anchor="end">3</text>
<text class="s m" x="54" y="157" text-anchor="end">4</text>
<text class="s m" x="90" y="180" text-anchor="middle">query → key</text>
<rect class="bx" x="280" y="82" width="20" height="20"/><rect class="bx" x="300" y="82" width="20" height="20"/><rect class="bx" x="320" y="82" width="20" height="20"/><rect class="bx" x="340" y="82" width="20" height="20"/>
<rect class="bx" x="280" y="102" width="20" height="20"/><rect class="bx" x="300" y="102" width="20" height="20"/><rect class="bx" x="320" y="102" width="20" height="20"/><rect class="bx" x="340" y="102" width="20" height="20"/>
<rect class="bx" x="280" y="122" width="20" height="20"/><rect class="bx" x="300" y="122" width="20" height="20"/><rect class="bx" x="320" y="122" width="20" height="20"/><rect class="bx" x="340" y="122" width="20" height="20"/>
<rect class="fa" x="280" y="142" width="20" height="20"/><rect class="bx" x="300" y="142" width="20" height="20"/><rect class="bx" x="320" y="142" width="20" height="20"/><rect class="bx" x="340" y="142" width="20" height="20"/>
<text class="s m" x="274" y="97" text-anchor="end">1</text>
<text class="s m" x="274" y="117" text-anchor="end">2</text>
<text class="s m" x="274" y="137" text-anchor="end">3</text>
<text class="s m" x="274" y="157" text-anchor="end">4</text>
<text class="s m" x="310" y="180" text-anchor="middle">query → key</text>
<rect class="bxo" x="60" y="206" width="150" height="46" rx="6"/>
<text class="s" x="135" y="226" text-anchor="middle">next token: “was”</text>
<text class="s m" x="135" y="245" text-anchor="middle">probability 0.71</text>
<rect class="bxo" x="270" y="206" width="150" height="46" rx="6"/>
<text class="s" x="345" y="226" text-anchor="middle">next token: “was”</text>
<text class="s m" x="345" y="245" text-anchor="middle">probability 0.71</text>
<text class="s wa" x="240" y="282" text-anchor="middle">a heatmap shows where the model looked, not why it decided</text>
</svg>
<figcaption>Both heads produce the same output while pointing at different tokens; the attention weight alone cannot be the explanation.</figcaption>
</figure>

### What to do instead

- **Aggregate before interpreting.** Average over a dataset, not one sentence; look at head *types* (positional, syntactic, delimiter), not one cell.
- **Always show a baseline.** Uniform attention, random heads, and a shuffled-label run. If your heatmap looks the same, it explains nothing.
- **Use rollout or flow** when you want input relevance rather than one-hop routing.
- **Weight by value norms** (Kobayashi et al. 2020) or gradients (Chefer et al. 2021), not by the raw probability alone.
- **Validate with an intervention.** Ablate or patch the head and measure the change in logits or accuracy. If the heatmap says "important" and the ablation says "no effect", believe the ablation.

A compact implementation of rollout:

```python
import torch

def attention_rollout(attentions):          # list of (heads, T, T), one per layer
    T = attentions[0].shape[-1]
    R = torch.eye(T)
    for A in attentions:
        A = A.mean(0)                     # average heads
        A = 0.5 * A + 0.5 * torch.eye(T)   # residual: a token keeps half of itself
        A = A / A.sum(-1, keepdim=True)
        R = A @ R                         # compose layers, not one hop
    return R
```

## 2. Probing classifiers: an MRI for neural networks

### The recipe

1. Pick a layer `l` and a token position (the `[CLS]` vector, a mean over tokens, or one vector per token).
2. Run a labeled dataset through the frozen model and collect pairs `(h_l(x_i), y_i)`.
3. Train a small classifier on top of those vectors. A **linear** probe is the default, because it can only draw a hyperplane: if a hyperplane separates the property, the property is present in the representation.
4. Evaluate on held-out data.
5. Train the same probe on a **control task** (random labels, or structurally scrambled inputs) that is equally hard but unrelated.
6. Report **selectivity** = task accuracy − control accuracy, and ideally an information-theoretic measure (code length), not just accuracy.

Alain & Bengio (2016) introduced the idea as "linear classifier probes" attached to every layer to monitor what features are usable at each depth. Hupkes et al. (2020) used diagnostic classifiers, essentially probes, to measure how compositionally sequence-to-sequence models generalize.

### What a probe proves, and what it does not

A high probe accuracy means: **the property is linearly decodable from this representation**. It does not mean:

- the model *uses* that property for its prediction;
- the model *computes* that property in this layer (the information may have arrived earlier and just sat there);
- the representation is *for* that property (it may be a side effect of something else);
- a different probe would not have found it elsewhere.

Hewitt & Liang (2019) call this out sharply: a probe is a supervised model, and if you give it enough capacity it can learn the task *from scratch* rather than detect it in the representation. Their control-task framework makes the probe report a *selectivity* score instead of a raw accuracy. A probe that gets 95% on part-of-speech but nearly the same on a control task with shuffled word order is reading word identity, not context.

Voita & Titov (2020) make the same point information-theoretically: accuracy is not comparable across probe families and datasets, because it conflates "how much information the representation has" with "how easy the probe's job is". They propose **minimum description length (MDL)** probing: measure the code length of the labels given the representation (online code length), so a better representation is one that makes the labels cheaper to describe, independent of probe capacity. Pimentel et al. (2020) apply the same idea to linguistic structure (parsing trees) and get similar conclusions. Belinkov (2022) surveys the whole design space: probe type, data, task, control, and the "correlation vs causation" gap.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A probing pipeline: a frozen layer produces a 768-dimensional vector per token, a linear probe predicts a part of speech, and its accuracy is compared with the same probe on random labels. The difference is selectivity.">
<defs><marker id="r236a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="100" height="44" rx="6"/>
<text class="s" x="70" y="39" text-anchor="middle">frozen layer</text>
<text class="s m" x="70" y="56" text-anchor="middle">weights frozen</text>
<path class="la" d="M120,42 H148" marker-end="url(#r236a)"/>
<rect class="bx" x="150" y="20" width="100" height="44" rx="6"/>
<text class="s" x="200" y="39" text-anchor="middle">hidden h</text>
<text class="s m" x="200" y="56" text-anchor="middle">768 numbers</text>
<path class="la" d="M250,42 H278" marker-end="url(#r236a)"/>
<rect class="bxa" x="280" y="20" width="100" height="44" rx="6"/>
<text class="s" x="330" y="39" text-anchor="middle">linear probe</text>
<text class="s m" x="330" y="56" text-anchor="middle">one plane</text>
<path class="la" d="M380,42 H408" marker-end="url(#r236a)"/>
<rect class="bxo" x="410" y="20" width="54" height="44" rx="6"/>
<text class="s" x="437" y="46" text-anchor="middle">POS</text>
<text class="s m" x="20" y="96">accuracy on held-out sentences</text>
<rect class="bxo" x="20" y="108" width="285" height="26" rx="3"/>
<text class="s" x="30" y="126">task: POS tagging</text>
<text class="s" x="335" y="126">0.95</text>
<rect class="bxw" x="20" y="146" width="165" height="26" rx="3"/>
<text class="s" x="30" y="164">control (random)</text>
<text class="s" x="335" y="164">0.55</text>
<line class="gr" x1="335" y1="108" x2="335" y2="190"/>
<text class="s ac" x="20" y="208">selectivity = 0.95 − 0.55 = 0.40</text>
<text class="s m" x="20" y="236">A probe only counts if it beats a control task.</text>
<text class="s m" x="20" y="258">Accuracy alone can be the probe learning the task.</text>
<text class="s m" x="20" y="284">It still says “decodable”, never “used by the model”.</text>
</svg>
<figcaption>The probe is a tiny classifier on frozen features; subtracting a control task turns raw accuracy into selectivity.</figcaption>
</figure>

### Common confounds

- **Probe capacity.** An MLP probe can memorize the training set. Prefer linear, and report the control.
- **Easy shortcuts.** POS is partly predictable from word identity; a probe can score well without any contextual understanding. Use nonce words or control tasks.
- **Label leakage and splits.** Group by document or speaker, not by random token.
- **Layer and token choice.** `[CLS]` vs mean pooling vs per-token gives different answers; report all of them.
- **Fine-tuning.** Probing a pretrained model and probing a fine-tuned one answer different questions (Merchant et al. 2020; Mosbach et al. 2020). Fine-tuning can both reveal and destroy linguistic knowledge.
- **Seeds and class imbalance.** A 1-point difference is not a finding.

### From correlation to causation

A probe is an observer. To ask whether the model *uses* the property, intervene:

- **Amnesic probing** (Elazar et al. 2021): remove the property from the representation (e.g. erase the concept direction) and check whether the model's behavior changes. If removing POS information leaves parsing accuracy untouched, the parser was not using that information.
- **Activation patching / causal mediation** (Vig et al. 2020): run a clean input and a corrupted input, patch one component's activation, and measure how much of the clean output is recovered.
- **Concept erasure** (LEACE, Belrose et al. 2023): a closed-form least-squares way to remove a linear concept from representations, which makes "remove and retest" cleaner than ad-hoc projections.

That gives a full probing argument: *decodable* (probe) → *selective* (control) → *causal* (intervention).

## 3. BERTology: the layer-by-layer map

"BERTology" is the informal name for the empirical study of what BERT-like encoders learn. Rogers, Kovaleva and Rumshisky (2020) surveyed over 150 studies in the first primer.

### The layer story

Tenney et al. (2019) used *edge probing*: train a small classifier on the span representations from a given layer for a series of tasks, then look at where each task peaks. The ordering they found mirrors the classical NLP pipeline: POS tagging → parsing → NER → semantic role labeling → coreference. They also observed the model revising lower-level decisions using higher-level context (a word's POS representation changes after coreference information arrives), so the pipeline is not strictly feed-forward.

Jawahar et al. (2019) reach a compatible summary from a different angle: lower layers encode surface/phrase-level features, middle layers encode syntax, and upper layers encode semantics. This "surface → syntax → semantics" gradient is the most repeatable BERTology finding, and it matches the probing results in the previous section.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A twelve-layer BERT drawn bottom to top: layers 1 to 3 hold surface features, layers 4 to 9 syntax, layers 10 to 12 semantics. A probe curve rises for POS early, parsing in the middle and coreference late.">
<text class="h" x="20" y="24">Where each kind of knowledge peaks</text>
<rect class="bx" x="40" y="40" width="150" height="24" rx="3"/>
<text class="s" x="115" y="57" text-anchor="middle">layers 10–12</text>
<text class="s m" x="205" y="57">semantics: coreference, roles</text>
<rect class="bx" x="40" y="66" width="150" height="24" rx="3"/>
<text class="s" x="115" y="83" text-anchor="middle">layers 4–9</text>
<text class="s m" x="205" y="83">syntax: dependency, phrase structure</text>
<rect class="bx" x="40" y="92" width="150" height="24" rx="3"/>
<text class="s" x="115" y="109" text-anchor="middle">layers 1–3</text>
<text class="s m" x="205" y="109">surface: words, POS, morphology</text>
<path class="ln" d="M28,120 V36" marker-end="url(#r236b)"/>
<defs><marker id="r236b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="136">input</text>
<text class="s m" x="40" y="182">probe accuracy</text>
<path class="lo" d="M60,260 C120,250 140,200 180,190 C220,180 240,230 280,240 C320,250 340,210 380,170 C410,140 425,130 440,128"/>
<text class="s ok" x="60" y="282">POS</text>
<text class="s ok" x="215" y="282">parsing</text>
<text class="s ok" x="380" y="282">coreference</text>
<line class="gr" x1="60" y1="290" x2="440" y2="290"/>
<text class="s m" x="60" y="310">layer 1</text>
<text class="s m" x="440" y="310" text-anchor="end">layer 12</text>
<text class="s m" x="20" y="326">Sketch of the shape, not exact numbers.</text>
</svg>
<figcaption>The pipeline order is visible in the probe curves: each task peaks later than the one below it.</figcaption>
</figure>

### The head story

- **Heads are redundant.** Michel et al. (2019) showed that a large percentage of attention heads can be removed at test time with little loss, and some layers reduce to a single head. "Are sixteen heads better than one?" often: no.
- **Some heads are specialists.** Voita et al. (2019) classify encoder heads into positional, syntactic and rare-word heads; the syntactic ones do most of the work and the rest prune.
- **Attention patterns repeat.** Kovaleva et al. (2019) found a limited set of attention patterns reused across many heads, evidence of overparametrization; disabling certain heads can even improve fine-tuned accuracy.
- **Attention mass goes to delimiters.** Clark et al. (2019): [SEP], [CLS] and punctuation absorb a lot of attention, so "head 7 looks at the verb" needs a baseline against that.
- **Syntax is linearly accessible.** Hewitt & Manning (2019) fit a linear transform such that squared L2 distance between transformed word vectors predicts tree distance (and a separate transform predicts depth). The syntactic tree is embedded in the representation geometry, not just decodable by a nonlinear classifier.

### The representation story

- Knowledge is **distributed**: no single neuron or head owns a linguistic feature; ablating one unit often barely moves the metric.
- Neurons are **polysemantic**: one unit fires for several unrelated things (see superposition, below).
- Representations are **contextual and anisotropic**: the same word has different vectors in different sentences, and the vector cloud occupies a narrow cone, so cosine similarities need calibration.
- BERT is **overparameterized**: far more heads/parameters than the tasks need, which is why pruning, distillation and quantization work.

### Caveats

BERTology is observational and encoder-centric. Its conclusions are averages over models, datasets and probe designs, and they often fail to transfer to decoder-only LLMs or to a specific fine-tuned checkpoint. Treat it as a first map, not a law.

## 4. Mechanistic interpretability: reverse-engineering the circuits

### The goal

BERTology says "layer 8 knows syntax". Mechanistic interpretability asks the smaller, harder question: *which components, connected how, implement which algorithm?* The unit is the **circuit**: a subgraph of heads, MLPs and the paths between them that is sufficient for a behavior.

### The residual stream and QK/OV

Elhage et al. (2021, "A Mathematical Framework for Transformer Circuits") give the vocabulary used everywhere since. The **residual stream** is a shared communication channel of width `d`; each attention head and MLP *reads* from it and *writes* back into it. An attention head decomposes into:

- a **QK circuit** `W_Qᵀ W_K`: a bilinear form that decides *where* to attend (query token × key token → score);
- an **OV circuit** `W_V W_O`: a linear map that decides *what* to copy into the output.

Heads compose: the output of a lower head can become the query, key or value of a higher head (Q-, K-, V-composition). This is why a heatmap at layer 8 is misleading: the "key" being matched may have been written by a head at layer 3.

### Induction heads

The canonical circuit (Olsson et al. 2022, "In-context Learning and Induction Heads") is the **induction head**, which completes `[A][B] ... [A] → [B]`. It is built from two heads:

1. a **previous-token head** that attends to position `i−1` and copies that token into the current position's key;
2. an **induction head** that matches the current token against that shifted key, and whose OV circuit copies the token *after* the earlier occurrence.

Olsson et al. found induction heads emerging during training as a visible phase change, and argued they are a key mechanism behind in-context learning: a model with induction heads can learn a new mapping from examples in its context without weight updates. Later work ("The Dual-Route Model of Induction", 2025) shows there is more than one route to the same behavior; the mechanism is real but not unique.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Induction head on the sequence for Harry Potter another Harry. The previous-token head copies Harry forward to the position after it. The induction head matches the later Harry to that shifted key and copies Potter as the next prediction.">
<defs><marker id="r236c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r236d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="80" width="46" height="34" rx="4"/>
<text class="s" x="43" y="102" text-anchor="middle">for</text>
<rect class="bxa" x="74" y="80" width="52" height="34" rx="4"/>
<text class="s" x="100" y="102" text-anchor="middle">Harry</text>
<rect class="bxo" x="134" y="80" width="56" height="34" rx="4"/>
<text class="s" x="162" y="102" text-anchor="middle">Potter</text>
<rect class="bx" x="218" y="80" width="64" height="34" rx="4"/>
<text class="s" x="250" y="102" text-anchor="middle">another</text>
<rect class="bxa" x="290" y="80" width="52" height="34" rx="4"/>
<text class="s" x="316" y="102" text-anchor="middle">Harry</text>
<rect class="bxo dash" x="352" y="80" width="76" height="34" rx="4"/>
<text class="s ok" x="390" y="102" text-anchor="middle">Potter</text>
<text class="s m" x="390" y="70" text-anchor="middle">predict</text>
<path class="la" d="M100,76 C112,36 150,36 162,76" marker-end="url(#r236c)"/>
<text class="s ac" x="131" y="30" text-anchor="middle">head 1: shift</text>
<path class="lo" d="M316,118 C280,196 196,196 162,118" marker-end="url(#r236d)"/>
<text class="s ok" x="250" y="212" text-anchor="middle">head 2: match “Harry”, copy what followed it</text>
<text class="s m" x="20" y="150">earlier</text>
<text class="s m" x="250" y="150" text-anchor="middle">now</text>
</svg>
<figcaption>Two heads in sequence: one shifts the earlier token forward, the other matches it and copies the token that followed.</figcaption>
</figure>

### Superposition and polysemanticity

Elhage et al. (2022, "Toy Models of Superposition") explain why neurons are messy. A layer has `d` dimensions but the data may contain far more than `d` independent features. If the features are *sparse* (few active at once), the model can pack more than `d` of them into `d` dimensions by storing them as nearly-orthogonal directions; the interference between them costs little because they rarely fire together. In toy models this produces phase transitions: as sparsity increases, the model switches from one feature per dimension to packed configurations (features at 90°, 120°, even pentagon arrangements). Polysemantic neurons are the visible symptom of a compressed, overcomplete feature basis.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Left: five feature directions packed into a two-dimensional plane as a pentagon, with one active. Right: a neuron that responds to two unrelated features because both are stored in overlapping directions.">
<text class="h" x="20" y="24">More features than dimensions</text>
<line class="gr" x1="60" y1="180" x2="240" y2="180"/>
<line class="gr" x1="150" y1="70" x2="150" y2="235"/>
<path class="la" d="M150,180 L222,128" marker-end="url(#r236e)"/>
<path class="la" d="M150,180 L195,98" marker-end="url(#r236e)"/>
<path class="la" d="M150,180 L105,98" marker-end="url(#r236e)"/>
<path class="la" d="M150,180 L78,128" marker-end="url(#r236e)"/>
<path class="la" d="M150,180 L150,106" marker-end="url(#r236e)"/>
<defs><marker id="r236e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="230" y="124">f1</text>
<text class="s ac" x="200" y="90">f2</text>
<text class="s ac" x="96" y="90">f3</text>
<text class="s ac" x="66" y="124">f4</text>
<text class="s ac" x="150" y="98">f5</text>
<text class="s m" x="150" y="224" text-anchor="middle">2 dimensions, 5 features</text>
<rect class="bx" x="290" y="80" width="160" height="70" rx="6"/>
<text class="s" x="370" y="106" text-anchor="middle">one neuron</text>
<text class="s m" x="370" y="126" text-anchor="middle">fires for “academic”</text>
<text class="s m" x="370" y="142" text-anchor="middle">and “the color blue”</text>
<path class="ln" d="M290,115 H262" marker-end="url(#r236e)"/>
<text class="s wa" x="370" y="182" text-anchor="middle">polysemantic by compression,</text>
<text class="s wa" x="370" y="200" text-anchor="middle">not by mistake</text>
<text class="s m" x="20" y="246">Sparse features can share a space:</text>
<text class="s m" x="20" y="264">interference stays small because they rarely fire together.</text>
</svg>
<figcaption>Superposition packs many sparse features into few dimensions; a single neuron then responds to unrelated concepts.</figcaption>
</figure>

### Sparse autoencoders and dictionary learning

If activations are a sparse mixture of features, we can try to recover the dictionary. A **sparse autoencoder** (SAE) learns an overcomplete basis:

```
f = ReLU(W_enc h + b_enc)          # many features, most zero
ĥ = W_dec f + b_dec               # reconstruct the activation
loss = ||h − ĥ||² + λ ||f||₁      # reconstruct, but with few active features
```

Cunningham et al. (2023) showed SAEs find features in language models that are more interpretable than individual neurons. Bricken et al. (2023, "Towards Monosemanticity") applied them to a one-layer transformer and found clean features (Arabic script, DNA, code). Templeton et al. (2024, "Scaling Monosemanticity") scaled the approach to Claude 3 Sonnet and extracted **34 million features**, including a multimodal "Golden Gate Bridge" feature that could be steered: turning it up made the model talk about the bridge. Gemma Scope (Lieberum et al. 2024) released open SAEs for every layer of Gemma 2. SAEs are now the main tool for turning polysemantic activations into a usable feature vocabulary, but they are not free: reconstruction is imperfect, features can be split or merged, and "interpretable" still needs a human or an automated judge.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A sparse autoencoder: a dense 768-dimensional activation goes through an encoder to a sparse feature vector where only two of many features fire, and a decoder reconstructs the activation. The loss balances reconstruction error and sparsity.">
<defs><marker id="r236f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Sparse autoencoder on one layer</text>
<rect class="bx" x="26" y="48" width="24" height="24"/><rect class="bx" x="26" y="72" width="24" height="24"/><rect class="bx" x="26" y="96" width="24" height="24"/><rect class="bx" x="26" y="120" width="24" height="24"/><rect class="bx" x="26" y="144" width="24" height="24"/><rect class="bx" x="26" y="168" width="24" height="24"/>
<text class="s m" x="38" y="208" text-anchor="middle">h (768)</text>
<path class="la" d="M66,108 H112" marker-end="url(#r236f)"/>
<text class="s m" x="89" y="100" text-anchor="middle">W_enc</text>
<rect class="bx" x="120" y="48" width="20" height="20"/><rect class="bx" x="120" y="72" width="20" height="20"/><rect class="fa" x="120" y="96" width="20" height="20"/><rect class="bx" x="120" y="120" width="20" height="20"/><rect class="bx" x="120" y="144" width="20" height="20"/><rect class="fa" x="120" y="168" width="20" height="20"/>
<text class="s m" x="130" y="208" text-anchor="middle">f (4096)</text>
<path class="la" d="M156,108 H202" marker-end="url(#r236f)"/>
<text class="s m" x="179" y="100" text-anchor="middle">W_dec</text>
<rect class="bx" x="210" y="48" width="24" height="24"/><rect class="bx" x="210" y="72" width="24" height="24"/><rect class="bx" x="210" y="96" width="24" height="24"/><rect class="bx" x="210" y="120" width="24" height="24"/><rect class="bx" x="210" y="144" width="24" height="24"/><rect class="bx" x="210" y="168" width="24" height="24"/>
<text class="s m" x="222" y="208" text-anchor="middle">ĥ (768)</text>
<text class="s" x="270" y="72">most features are 0:</text>
<text class="s m" x="270" y="92">only a few fire per token,</text>
<text class="s m" x="270" y="110">so each can mean one thing.</text>
<text class="s mono" x="270" y="148">loss = ‖h − ĥ‖² + λ‖f‖₁</text>
<text class="s m" x="270" y="172">reconstruction  +  sparsity</text>
</svg>
<figcaption>An overcomplete, sparse bottleneck forces the model to spend its features on distinct concepts.</figcaption>
</figure>

### Causal methods: from observation to intervention

- **Activation patching / causal mediation** (Vig et al. 2020; Meng et al. 2022): run a clean prompt and a corrupted prompt, replace one component's activation with its clean value, and measure how much of the correct output comes back. This is the workhorse of circuit analysis.
- **ROME** (Meng et al. 2022): causal tracing localizes factual associations to mid-layer MLPs, and a rank-one edit can change a fact without retraining.
- **ACDC** (Conmy et al. 2023): automate circuit discovery by iteratively ablating edges and keeping those that matter.
- **Attribution patching** (Syed et al. 2023): replace expensive per-edge ablation with a linear approximation, making circuit discovery far cheaper.
- **Causal abstraction** (Geiger et al. 2021): interpretability as finding a high-level causal model and an alignment between its variables and network states, validated by *interchange interventions*. This puts "the model computes X" on a formal footing.
- **Tuned lens** (Belrose et al. 2023): train an affine probe per layer to decode intermediate states into the vocabulary; the prediction trajectory shows where the answer forms. The cheaper **logit lens** does the same with the existing unembedding.

### Case studies

- **IOI in GPT-2 small** (Wang et al. 2022): a circuit of name-mover, duplicate-token, S-inhibition and induction heads implements "identify the indirect object and output it".
- **Grokking** (Nanda et al. 2023): on modular addition, the network first memorizes, then builds a Fourier-multiplication circuit plus a trigonometric identity; progress measures show the generalization circuit taking over.
- **FFN as key-value memories** (Geva et al. 2020): each feed-forward layer writes patterns that can be read as "keys" (context patterns) and "values" (next-token distributions).

### Limits

Mechanistic interpretability is powerful and still mostly small-scale. Circuits are laborious to find, SAE features are incomplete and not guaranteed to be the right basis, and causal claims are sensitive to the corruption scheme. Bolukbasi et al. (2021) showed "interpretability illusions": a BERT explanation can look meaningful while depending on artifacts. The field's open-problems paper (Sharkey et al. 2025) lists the main gaps: evaluation, scaling, composition, and connecting mechanisms to behavior. The honest summary is what a circuit paper must show: the circuit is *faithful* (ablating it breaks the behavior), *complete* (no important path is missing), and *minimal* (each part matters).

## The claims ladder

| Method | Question it answers | Kind of evidence | It cannot claim |
|---|---|---|---|
| Attention heatmap | Where was information routed? | Description | Why the prediction was made |
| Probing classifier | Is property `y` decodable from layer `l`? | Correlation | That the model uses `y` |
| BERTology | What do many analyses agree on? | Empirical generalization | A mechanism, or causation |
| Activation patching | Does component `c` causally affect the output? | Intervention | How `c` computes it |
| Circuit / SAE | Which components/features implement the behavior? | Mechanism | Completeness at scale |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A ladder of interpretability methods: attention heatmaps at the bottom describe routing, probes above them show what is decodable, BERTology summarizes many studies, activation patching tests causation, and circuits with sparse autoencoders reach a mechanism.">
<text class="h" x="20" y="24">Each rung supports a stronger claim</text>
<rect class="bx" x="30" y="196" width="420" height="30" rx="4"/>
<text class="s" x="44" y="216">attention heatmaps</text>
<text class="s m" x="436" y="216" text-anchor="end">routing</text>
<rect class="bx" x="30" y="158" width="420" height="30" rx="4"/>
<text class="s" x="44" y="178">probing classifiers</text>
<text class="s m" x="436" y="178" text-anchor="end">what is decodable</text>
<rect class="bx" x="30" y="120" width="420" height="30" rx="4"/>
<text class="s" x="44" y="140">BERTology</text>
<text class="s m" x="436" y="140" text-anchor="end">the map so far</text>
<rect class="bxa" x="30" y="82" width="420" height="30" rx="4"/>
<text class="s" x="44" y="102">patching, ablation</text>
<text class="s m" x="436" y="102" text-anchor="end">causes</text>
<rect class="bxo" x="30" y="44" width="420" height="30" rx="4"/>
<text class="s" x="44" y="64">circuits, SAEs</text>
<text class="s m" x="436" y="64" text-anchor="end">mechanism</text>
<path class="ln" d="M18,196 V60" marker-end="url(#r236g)"/>
<defs><marker id="r236g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="244">A claim at the top of the ladder needs evidence from the top, not a nicer color map.</text>
</svg>
<figcaption>The same four lenses as a ladder: each rung trades breadth for a stronger kind of claim.</figcaption>
</figure>

## Practical checklist

- **Name the claim first.** Explain, diagnose, audit, or edit? Each wants different evidence.
- **Baseline everything.** Uniform attention, random labels, shuffled inputs, ablated components.
- **Prefer interventions to pictures.** A heatmap is a hypothesis; patching is a test.
- **Report the probe's control.** Accuracy without selectivity is not a probe result.
- **Check the corruption.** Patching results depend on how you corrupt the input; try two schemes.
- **Average over seeds and inputs.** Single-example circuit stories are anecdotes.
- **Distrust a feature until it steers.** An SAE feature that fires for a concept should also cause the concept when activated.
- **Write down what would falsify the claim.** "This head is the coreference head" is falsified if patching it does nothing.

## Sources

1. Jain & Wallace, *Attention is not Explanation* (NAACL 2019), arXiv:1902.10186.
2. Wiegreffe & Pinter, *Attention is not not Explanation* (EMNLP 2019), arXiv:1908.04626.
3. Serrano & Smith, *Is Attention Interpretable?* (ACL 2019), arXiv:1906.03731.
4. Abnar & Zuidema, *Quantifying Attention Flow in Transformers* (ACL 2020), arXiv:2005.00928.
5. Clark et al., *What Does BERT Look At? An Analysis of BERT's Attention* (BlackboxNLP 2019), arXiv:1906.04341.
6. Kobayashi et al., *Attention is Not Only a Weight: Analyzing Transformers with Vector Norms* (EMNLP 2020), arXiv:2004.10102.
7. Chefer et al., *Transformer Interpretability Beyond Attention Visualization* (CVPR 2021), arXiv:2012.09838.
8. Alain & Bengio, *Understanding Intermediate Layers Using Linear Classifier Probes* (2016), arXiv:1610.01644.
9. Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks* (EMNLP 2019), arXiv:1909.03368.
10. Voita & Titov, *Information-Theoretic Probing with Minimum Description Length* (EMNLP 2020), arXiv:2003.12298.
11. Pimentel et al., *Information-Theoretic Probing for Linguistic Structure* (ACL 2020), arXiv:2004.03061.
12. Belinkov, *Probing Classifiers: Promises, Shortcomings, and Advances* (Computational Linguistics 2022), arXiv:2102.12452.
13. Tenney et al., *BERT Rediscovers the Classical NLP Pipeline* (ACL 2019), arXiv:1905.05950.
14. Rogers, Kovaleva & Rumshisky, *A Primer in BERTology: What We Know About How BERT Works* (TACL 2020), arXiv:2002.12327.
15. Michel et al., *Are Sixteen Heads Really Better than One?* (NeurIPS 2019), arXiv:1905.10650.
16. Voita et al., *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned* (ACL 2019), arXiv:1905.09418.
17. Kovaleva et al., *Revealing the Dark Secrets of BERT* (EMNLP 2019), arXiv:1908.08593.
18. Hewitt & Manning, *A Structural Probe for Finding Syntax in Word Representations* (NAACL 2019).
19. Jawahar et al., *What Does BERT Learn about the Structure of Language?* (ACL 2019).
20. Elhage et al., *A Mathematical Framework for Transformer Circuits* (Anthropic, 2021), transformer-circuits.pub/2021/framework/index.html.
21. Olsson et al., *In-context Learning and Induction Heads* (2022), arXiv:2209.11895.
22. Elhage et al., *Toy Models of Superposition* (2022), arXiv:2209.10652.
23. Wang et al., *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small* (2022), arXiv:2211.00593.
24. Meng et al., *Locating and Editing Factual Associations in GPT* (NeurIPS 2022), arXiv:2202.05262.
25. Vig et al., *Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias* (2020), arXiv:2004.12265.
26. Geiger et al., *Causal Abstractions of Neural Networks* (NeurIPS 2021), arXiv:2106.02997.
27. Nanda et al., *Progress Measures for Grokking via Mechanistic Interpretability* (ICLR 2023), arXiv:2301.05217.
28. Conmy et al., *Towards Automated Circuit Discovery for Mechanistic Interpretability* (NeurIPS 2023), arXiv:2304.14997.
29. Syed et al., *Attribution Patching Outperforms Automated Circuit Discovery* (2023), arXiv:2310.10348.
30. Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models* (2023), arXiv:2309.08600.
31. Bricken et al., *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning* (Anthropic, 2023), transformer-circuits.pub/2023/monosemantic-features/index.html.
32. Templeton et al., *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet* (Anthropic, 2024), transformer-circuits.pub/2024/scaling-monosemanticity/index.html.
33. Belrose et al., *Eliciting Latent Predictions from Transformers with the Tuned Lens* (2023), arXiv:2303.08112.
34. Geva et al., *Transformer Feed-Forward Layers Are Key-Value Memories* (EMNLP 2021), arXiv:2012.14913.
35. Lieberum et al., *Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2* (2024), arXiv:2408.05147.
36. Sharkey et al., *Open Problems in Mechanistic Interpretability* (2025), arXiv:2501.16496.
37. Elazar et al., *Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals* (TACL 2021).
38. Belrose et al., *LEACE: Perfect Linear Concept Erasure in Closed Form* (NeurIPS 2023), arXiv:2306.03819.
39. Heimersheim & Nanda, *How to Use and Interpret Activation Patching* (2024), arXiv:2404.15255.
40. Bolukbasi et al., *An Interpretability Illusion for BERT* (2021).
