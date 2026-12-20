# 233 — Speculative decoding lineage

**Part:** 09 Large Language Models > Inference & Serving > Speculative decoding lineage
**Status:** done
**Started:** 2026-12-20
**Method:** Primary papers and engine docs → cross-checked numbers → source notes → report

Speculative decoding is one idea with many costumes: a cheap drafter proposes several tokens, the target model scores all of them in one parallel pass, and a rejection rule decides how many to keep. Done exactly, the output distribution does not change; the only win is fewer serial target passes. The lineage is the history of better drafters and better ways to verify them.

## The bottleneck: one token per target pass

Autoregressive decode is serial: token 10 waits for token 9. Each step reads the whole model (weights plus KV cache) to produce one token, so the arithmetic per byte moved is tiny and the step is memory-bandwidth-bound, not compute-bound (Leviathan et al., §1: https://arxiv.org/abs/2211.17192; Hugging Face, assisted generation: https://huggingface.co/blog/assisted-generation). Batching amortizes the weight read across requests and raises throughput, but every request still needs one serial step per token.

Prefill already shows that the hardware can score many positions at once. Speculative decoding reuses that ability during decode: spend spare compute on a cheap guess, then check the guess with one target pass.

It does not reduce total arithmetic. It increases it (Leviathan et al., §3.4). It only pays when there is spare compute and the serial step is the thing you are buying back.

## The core loop: draft, verify, accept

With γ draft guesses:

1. The drafter q runs γ times autoregressively and proposes x1 … xγ.
2. The target p runs once on prefix + all γ guesses. Causality gives p at every one of the γ+1 positions in that single pass.
3. Walk left to right. Accept while the rejection test passes. At the first failure, discard that token and everything after it, and sample a correction from the residual distribution.
4. If all γ are accepted, sample one extra "bonus" token from p at position γ+1.

So one target pass returns between 1 and γ+1 tokens. The worst case is the same as ordinary decoding; the best case is γ+1 tokens for one target step (Leviathan et al., Algorithm 1: https://arxiv.org/abs/2211.17192).

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Top: standard decoding runs the target model four times in a row, one token each. Bottom: speculative decoding runs four cheap draft steps, then one target pass that verifies five positions and outputs four tokens.">
<defs><marker id="p233a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">standard: one token per target pass</text>
<rect class="bx" x="20" y="34" width="64" height="34" rx="5"/><text class="s" x="52" y="55" text-anchor="middle">target</text>
<path class="ln" d="M84,51 H98" marker-end="url(#p233a)"/>
<rect class="bx" x="100" y="34" width="64" height="34" rx="5"/><text class="s" x="132" y="55" text-anchor="middle">target</text>
<path class="ln" d="M164,51 H178" marker-end="url(#p233a)"/>
<rect class="bx" x="180" y="34" width="64" height="34" rx="5"/><text class="s" x="212" y="55" text-anchor="middle">target</text>
<path class="ln" d="M244,51 H258" marker-end="url(#p233a)"/>
<rect class="bx" x="260" y="34" width="64" height="34" rx="5"/><text class="s" x="292" y="55" text-anchor="middle">target</text>
<text class="s m" x="336" y="55">4 serial passes</text>
<text class="s m" x="336" y="72">→ 4 tokens</text>
<text class="h" x="20" y="122">speculative: draft, then verify once</text>
<rect class="bx" x="20" y="134" width="50" height="30" rx="5"/><text class="s" x="45" y="153" text-anchor="middle">draft</text>
<rect class="bx" x="74" y="134" width="50" height="30" rx="5"/><text class="s" x="99" y="153" text-anchor="middle">draft</text>
<rect class="bx" x="128" y="134" width="50" height="30" rx="5"/><text class="s" x="153" y="153" text-anchor="middle">draft</text>
<rect class="bx" x="182" y="134" width="50" height="30" rx="5"/><text class="s" x="207" y="153" text-anchor="middle">draft</text>
<path class="ln" d="M232,149 H246" marker-end="url(#p233a)"/>
<rect class="bxa" x="248" y="134" width="176" height="30" rx="5"/><text class="s" x="336" y="153" text-anchor="middle">target verifies 5 positions</text>
<text class="s m" x="20" y="186">4 cheap passes + 1 target pass</text>
<text class="s ok" x="20" y="212">→ 3 accepted + 1 bonus = 4 tokens</text>
</svg>
<figcaption>The target pass is the expensive serial step. Speculation replaces four of them with four cheap drafts and one parallel check.</figcaption>
</figure>

## The acceptance rule that keeps the output exact

For each drafted token x, compare the draft probability q(x) with the target probability p(x):

- accept x with probability min(1, p(x)/q(x));
- otherwise reject it and sample from p′(x) = norm(max(0, p(x) − q(x))).

Then P(output = x) = min(p(x), q(x)) + (1 − α)·p′(x) = p(x), where α = Σx min(p(x), q(x)). The output is exactly the target distribution, not an approximation (Leviathan et al., §A.1: https://arxiv.org/abs/2211.17192; Chen et al. call the same scheme speculative sampling: https://arxiv.org/abs/2302.01318).

The acceptance rate is therefore the overlap of the two distributions:

α = E[min(p, q)] = 1 − D_LK(p, q), where D_LK(p, q) = ½ Σx |p(x) − q(x)|.

Under greedy decoding the rule collapses to: accept the draft token if the target's argmax equals it.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Flow of one speculative token. Sample x from the draft q. If a uniform r is below min(1, p(x) over q(x)), keep x. Otherwise reject it and the rest of the block, and sample the correction from the normalized positive difference of p and q.">
<defs><marker id="p233b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p233c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="p233d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="120" y="20" width="240" height="34" rx="5"/><text class="s" x="240" y="41" text-anchor="middle">sample x from the draft q(x)</text>
<path class="ln" d="M240,54 V74" marker-end="url(#p233b)"/>
<rect class="bx" x="110" y="76" width="260" height="38" rx="5"/><text class="s" x="240" y="100" text-anchor="middle">r &lt; min(1, p(x) / q(x)) ?</text>
<path class="lo" d="M170,114 L110,146" marker-end="url(#p233c)"/>
<text class="s ok" x="60" y="134">yes</text>
<rect class="bxo" x="20" y="148" width="180" height="34" rx="5"/><text class="s" x="110" y="169" text-anchor="middle">keep x, try the next draft</text>
<path class="lw" d="M310,114 L370,146" marker-end="url(#p233d)"/>
<text class="s wa" x="372" y="134">no</text>
<rect class="bxw" x="280" y="148" width="180" height="34" rx="5"/><text class="s" x="370" y="169" text-anchor="middle">drop x and everything after</text>
<path class="ln" d="M370,182 V202" marker-end="url(#p233b)"/>
<rect class="bx" x="230" y="204" width="240" height="34" rx="5"/><text class="s" x="350" y="225" text-anchor="middle">sample from norm(max(0, p − q))</text>
</svg>
<figcaption>Accept with the probability ratio; the rejected slot is refilled from the part of the target that the draft did not already cover.</figcaption>
</figure>

## The math: from acceptance rate to speedup

Assume, for the estimate, that per-token acceptance is i.i.d. with mean α. The number of tokens produced per target pass is a capped geometric variable, and its mean is (Leviathan et al., Equation 1: https://arxiv.org/abs/2211.17192):

E[tokens] = (1 − α^(γ+1)) / (1 − α)

If a draft step costs c times a target step, the walltime speedup is:

S(α, γ, c) = (1 − α^(γ+1)) / ((1 − α)(γc + 1))

There is a gain for some γ only when α > c (Leviathan et al., Corollary 3.9). A draft that costs as much as the target can never pay, no matter how accurate it is.

Worked numbers, c = 0.05 (a draft about 5% of the target's step cost):

| α | γ | E[tokens] | S |
|---:|---:|---:|---:|
| 0.5 | 4 | 1.94 | 1.61× |
| 0.6 | 4 | 2.31 | 1.92× |
| 0.8 | 1 | 1.80 | 1.71× |
| 0.8 | 2 | 2.44 | 2.22× |
| 0.8 | 4 | 3.36 | 2.80× |
| 0.8 | 8 | 4.33 | 3.09× |
| 0.5 | 8 | 2.00 | 1.43× |

The last row shows why γ is a tuning knob, not "more is better": at α = 0.5 the extra draft work costs more than the tokens it wins. Optimal γ grows with α and shrinks with c.

α is not a constant in practice. It depends on the prompt, the position in the sequence, the temperature and how well the draft matches the target. Engines therefore report a mean acceptance length (tokens per target pass) and per-request acceptance, and use dynamic or adaptive speculation when the workload shifts (vLLM speculative decoding docs: https://docs.vllm.ai/en/latest/features/speculative_decoding/).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Expected tokens per target pass against acceptance rate alpha, for gamma 1, 2, 4 and 8. Every curve starts at 1 when alpha is 0. At alpha 0.8 the values are 1.8, 2.44, 3.36 and 4.33. More draft tokens help only when alpha is high.">
<text class="h" x="20" y="22">tokens per target pass = (1 − α^(γ+1)) / (1 − α)</text>
<path class="ln" d="M70,250 H430"/>
<path class="ln" d="M70,250 V40"/>
<text class="s m" x="70" y="270" text-anchor="middle">0</text>
<text class="s m" x="160" y="270" text-anchor="middle">0.25</text>
<text class="s m" x="250" y="270" text-anchor="middle">0.5</text>
<text class="s m" x="340" y="270" text-anchor="middle">0.75</text>
<text class="s m" x="430" y="270" text-anchor="middle">1</text>
<text class="s m" x="60" y="254" text-anchor="end">1</text>
<text class="s m" x="60" y="201" text-anchor="end">3</text>
<text class="s m" x="60" y="149" text-anchor="end">5</text>
<text class="s m" x="60" y="96" text-anchor="end">7</text>
<text class="s m" x="60" y="44" text-anchor="end">9</text>
<text class="s m" x="250" y="292" text-anchor="middle">acceptance rate α</text>
<polyline class="ln" points="70,250 106,247 142,245 178,242 214,240 250,237 286,234 322,232 358,229 394,226 430,224"/>
<polyline class="lo" points="70,250 106,247 142,244 178,240 214,235 250,230 286,225 322,219 358,212 394,205 430,198"/>
<polyline class="lw" points="70,250 106,247 142,243 178,239 214,233 250,225 286,216 322,203 358,188 394,169 430,145"/>
<polyline class="la" points="70,250 106,247 142,243 178,239 214,233 250,224 286,211 322,192 358,163 394,115 430,40"/>
<text class="s m" x="436" y="228">γ=1</text>
<text class="s ok" x="436" y="202">γ=2</text>
<text class="s wa" x="436" y="149">γ=4</text>
<text class="s ac" x="436" y="44">γ=8</text>
</svg>
<figcaption>Diminishing returns: each extra draft token multiplies the remaining chance of a miss, so the gap between γ = 4 and γ = 8 only opens when α is high.</figcaption>
</figure>

## Draft sources: the lineage

Every method differs mainly in where the draft comes from.

### A smaller draft model

The original: a small LM with the same tokenizer, often about two orders of magnitude fewer parameters than the target. Leviathan et al. report α between 0.5 and 0.9 in that regime and 2–3× on T5-XXL; Chen et al. report 2–2.5× on Chinchilla 70B in a distributed setup (https://arxiv.org/abs/2302.01318). The draft's weights and KV cache cost memory, and the draft must run on the same hardware to be cheap.

DistillSpec trains the draft to match the target better, using on-policy draft data and a task-tuned divergence, for 10–45% over standard speculative decoding (https://arxiv.org/abs/2310.08461).

### Model-free drafts: n-gram, prompt lookup, suffix

If the output tends to copy the input (summarization, extraction, code editing, RAG), the draft can be a string match. Prompt lookup decoding finds the last n tokens earlier in the context and proposes what followed (https://github.com/apoorvumang/prompt-lookup-decoding). It reports about 2.4× on summarization and context QA with Mistral-7B, and 2–4× on input-grounded tasks overall, with no extra model.

Even a bigram draft has non-zero α: Leviathan et al. measured α ≈ 0.2 on English–German translation, enough for 1.25× at γ = 3. Modern engines generalize this to n-gram caches and suffix automata that also match earlier responses, not just the prompt (vLLM `ngram` and `suffix` methods: https://docs.vllm.ai/en/latest/features/speculative_decoding/). Lookahead decoding is the model-free cousin that is exact without a draft at all, trading FLOPs for fewer steps: up to 1.8× on MT-bench and 4× with strong scaling on code completion (https://arxiv.org/abs/2402.02057).

### Heads on the target: Medusa

Medusa skips the separate model and bolts several decoding heads onto the target's last hidden state. Head i predicts the token i+1 positions ahead. At generation time the heads fan out into a candidate tree, and tree attention verifies all branches in one target pass. A "typical acceptance" scheme keeps the longest plausible prefix instead of applying strict rejection sampling, which raises acceptance at a small quality cost (Medusa-1 is described as lossless; the typical-acceptance path is deliberately a relaxation). The reference training config uses 3 heads. Reported: 2.2× for Medusa-1 (frozen backbone) and 2.3–3.6× for Medusa-2 (joint training) (https://arxiv.org/abs/2401.10774; README: https://github.com/FasterDecoding/Medusa).

The trade: no second model to host, but extra heads to train and a tree to verify, and the acceptance rule is no longer exactly the target distribution unless strict rejection is used.

### Feature-level drafts: EAGLE → EAGLE-2 → EAGLE-3

EAGLE drafts at the feature level instead of the token level: a small head autoregresses over the target's second-to-top-layer hidden states, with the token sequence advanced by one time step to resolve feature uncertainty. The head is tiny next to the target (0.24B for a 7B Vicuna, 0.99B for LLaMA2-Chat 70B) and the method is claimed lossless. On LLaMA2-Chat 70B it reports 2.7–3.5× latency speedup and doubled throughput (https://arxiv.org/abs/2401.15077).

EAGLE-2 makes the draft tree dynamic: the head is well calibrated, so its confidence approximates acceptance and the tree grows where the head is confident. It reports 3.05–4.26×, 20–40% faster than EAGLE-1, still lossless (https://arxiv.org/abs/2406.16858).

EAGLE-3 drops feature prediction for direct token prediction and fuses low-, mid- and high-level target features, trained with "training-time test" so the draft sees the same multi-step input at training and inference. It reports up to 6.5×, about 1.4× over EAGLE-2, and 1.38× throughput at batch size 64 in SGLang (https://arxiv.org/abs/2503.01840). EAGLE-style drafts are the default high-gain method in vLLM and SGLang (vLLM EAGLE docs: https://docs.vllm.ai/en/latest/features/speculative_decoding/eagle/).

### Native MTP and self-speculation

Some models are trained with multi-token prediction heads, so the draft is already inside the checkpoint; engines expose it as an MTP speculative method (SGLang: https://docs.sglang.ai/advanced_features/speculative_decoding.html). Self-speculation goes further and uses the target itself with a cheap modification: UNO reuses the target transformer with a trained LoRA adapter as the draft, so there is no second model at all (same SGLang docs).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Five draft sources feed one target verifier: a small draft model, n-gram or suffix matching, Medusa heads, an EAGLE feature head, and native multi-token-prediction or self-speculation. The verifier returns an accepted prefix plus one bonus token.">
<defs><marker id="p233e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">the same verifier, five draft sources</text>
<rect class="bx" x="20" y="34" width="80" height="42" rx="5"/><text class="s" x="60" y="52" text-anchor="middle">draft model</text><text class="s m" x="60" y="68" text-anchor="middle">small LM</text>
<rect class="bx" x="108" y="34" width="80" height="42" rx="5"/><text class="s" x="148" y="52" text-anchor="middle">n-gram</text><text class="s m" x="148" y="68" text-anchor="middle">free</text>
<rect class="bx" x="196" y="34" width="80" height="42" rx="5"/><text class="s" x="236" y="52" text-anchor="middle">Medusa</text><text class="s m" x="236" y="68" text-anchor="middle">extra heads</text>
<rect class="bx" x="284" y="34" width="80" height="42" rx="5"/><text class="s" x="324" y="52" text-anchor="middle">EAGLE</text><text class="s m" x="324" y="68" text-anchor="middle">feature head</text>
<rect class="bx" x="372" y="34" width="88" height="42" rx="5"/><text class="s" x="416" y="52" text-anchor="middle">MTP / self</text><text class="s m" x="416" y="68" text-anchor="middle">built in</text>
<path class="ln" d="M60,76 V128" marker-end="url(#p233e)"/>
<path class="ln" d="M148,76 V128" marker-end="url(#p233e)"/>
<path class="ln" d="M236,76 V128" marker-end="url(#p233e)"/>
<path class="ln" d="M324,76 V128" marker-end="url(#p233e)"/>
<path class="ln" d="M416,76 V128" marker-end="url(#p233e)"/>
<rect class="bxa" x="20" y="130" width="440" height="44" rx="5"/><text class="s" x="240" y="149" text-anchor="middle">target model: one pass over every candidate</text><text class="s m" x="240" y="165" text-anchor="middle">tree attention masks invalid paths</text>
<path class="ln" d="M240,174 V206" marker-end="url(#p233e)"/>
<rect class="bxo" x="110" y="208" width="260" height="38" rx="5"/><text class="s" x="240" y="231" text-anchor="middle">accepted prefix + one bonus token</text>
<text class="s m" x="20" y="278">the verifier and the acceptance rule never change;</text>
<text class="s m" x="20" y="294">only the drafter's cost and accuracy do.</text>
</svg>
<figcaption>The design space is the draft source. Verification, rejection sampling and KV rollback are shared machinery.</figcaption>
</figure>

## Tree verification: many candidates, one target pass

A single draft chain wastes work when the draft is unsure. Tree methods propose several continuations at each depth and verify the whole tree at once. SpecInfer formalized this with token trees from multiple small models and tree-based parallel verification, reporting 1.5–2.8× on distributed inference and 2.6–3.5× with offloading (https://arxiv.org/abs/2305.09781). Medusa and EAGLE-2 use the same trick with one drafter.

The mechanism is an attention mask. Each candidate token may attend only to itself and its ancestors, never to siblings. One target forward pass then computes the correct distribution for every path, and the verifier keeps the longest accepted path. KV rows for rejected branches are discarded before the next step.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: a candidate tree with root r, children a and b, and leaves a1, a2, b1. The path r to a to a1 is accepted. Right: the tree-attention mask for rows r, a, a1, a2, b, b1. Filled cells mark a token attending to itself and its ancestors, for example a2 attends to r, a and a2 but not to a1 or b.">
<defs><marker id="p233f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">candidate tree</text>
<rect class="bxo" x="46" y="34" width="34" height="24" rx="4"/><text class="s mono" x="63" y="51" text-anchor="middle">r</text>
<path class="lo" d="M63,58 V84" marker-end="url(#p233f)"/>
<path class="ln" d="M80,46 H108 V96" marker-end="url(#p233f)"/>
<rect class="bxo" x="26" y="86" width="34" height="24" rx="4"/><text class="s mono" x="43" y="103" text-anchor="middle">a</text>
<rect class="bx" x="108" y="86" width="34" height="24" rx="4"/><text class="s mono" x="125" y="103" text-anchor="middle">b</text>
<path class="lo" d="M36,110 L22,136" marker-end="url(#p233f)"/>
<path class="ln" d="M50,110 L58,136" marker-end="url(#p233f)"/>
<path class="ln" d="M125,110 V136" marker-end="url(#p233f)"/>
<rect class="bxo" x="5" y="138" width="34" height="24" rx="4"/><text class="s mono" x="22" y="155" text-anchor="middle">a1</text>
<rect class="bx" x="41" y="138" width="34" height="24" rx="4"/><text class="s mono" x="58" y="155" text-anchor="middle">a2</text>
<rect class="bx" x="108" y="138" width="34" height="24" rx="4"/><text class="s mono" x="125" y="155" text-anchor="middle">b1</text>
<text class="s ok" x="20" y="196">accepted: r → a → a1</text>
<text class="s m" x="20" y="216">a2, b, b1: dropped, KV freed</text>
<text class="h" x="250" y="22">tree attention mask</text>
<rect class="fa" x="281" y="71" width="14" height="14"/>
<rect class="bx dash" x="297" y="71" width="14" height="14"/>
<rect class="bx dash" x="313" y="71" width="14" height="14"/>
<rect class="bx dash" x="329" y="71" width="14" height="14"/>
<rect class="bx dash" x="345" y="71" width="14" height="14"/>
<rect class="bx dash" x="361" y="71" width="14" height="14"/>
<text class="s mono m" x="274" y="82" text-anchor="end">r</text>
<rect class="fa" x="281" y="87" width="14" height="14"/>
<rect class="fa" x="297" y="87" width="14" height="14"/>
<rect class="bx dash" x="313" y="87" width="14" height="14"/>
<rect class="bx dash" x="329" y="87" width="14" height="14"/>
<rect class="bx dash" x="345" y="87" width="14" height="14"/>
<rect class="bx dash" x="361" y="87" width="14" height="14"/>
<text class="s mono m" x="274" y="98" text-anchor="end">a</text>
<rect class="fa" x="281" y="103" width="14" height="14"/>
<rect class="fa" x="297" y="103" width="14" height="14"/>
<rect class="fa" x="313" y="103" width="14" height="14"/>
<rect class="bx dash" x="329" y="103" width="14" height="14"/>
<rect class="bx dash" x="345" y="103" width="14" height="14"/>
<rect class="bx dash" x="361" y="103" width="14" height="14"/>
<text class="s mono m" x="274" y="114" text-anchor="end">a1</text>
<rect class="fa" x="281" y="119" width="14" height="14"/>
<rect class="fa" x="297" y="119" width="14" height="14"/>
<rect class="bx dash" x="313" y="119" width="14" height="14"/>
<rect class="fa" x="329" y="119" width="14" height="14"/>
<rect class="bx dash" x="345" y="119" width="14" height="14"/>
<rect class="bx dash" x="361" y="119" width="14" height="14"/>
<text class="s mono m" x="274" y="130" text-anchor="end">a2</text>
<rect class="fa" x="281" y="135" width="14" height="14"/>
<rect class="bx dash" x="297" y="135" width="14" height="14"/>
<rect class="bx dash" x="313" y="135" width="14" height="14"/>
<rect class="bx dash" x="329" y="135" width="14" height="14"/>
<rect class="fa" x="345" y="135" width="14" height="14"/>
<rect class="bx dash" x="361" y="135" width="14" height="14"/>
<text class="s mono m" x="274" y="146" text-anchor="end">b</text>
<rect class="fa" x="281" y="151" width="14" height="14"/>
<rect class="bx dash" x="297" y="151" width="14" height="14"/>
<rect class="bx dash" x="313" y="151" width="14" height="14"/>
<rect class="bx dash" x="329" y="151" width="14" height="14"/>
<rect class="fa" x="345" y="151" width="14" height="14"/>
<rect class="fa" x="361" y="151" width="14" height="14"/>
<text class="s mono m" x="274" y="162" text-anchor="end">b1</text>
<text class="s m" x="250" y="196">row = token being scored,</text>
<text class="s m" x="250" y="214">column = token it may attend to</text>
<text class="s m" x="250" y="240">filled = ancestor or self</text>
</svg>
<figcaption>Tree attention is a causal mask over a branching sequence: every leaf's score is correct for its own path, so one target pass verifies all of them.</figcaption>
</figure>

## When it speeds up serving

The vLLM docs state the target regime plainly: speculative decoding reduces inter-token latency under medium-to-low QPS, memory-bound workloads (https://docs.vllm.ai/en/latest/features/speculative_decoding/). The conditions:

- **High acceptance.** Code, structured output, extraction, summarization and document QA (copy-heavy tasks) accept far better than open-ended creative chat. Lower temperature usually raises α.
- **Cheap draft.** A tiny head or an n-gram lookup costs little; a draft nearly as large as the target can lose even with good acceptance.
- **Spare compute.** Decode is memory-bound at small batch, so extra verify tokens are nearly free. Once the batch saturates compute, verification competes with real work and throughput can fall.
- **Long enough outputs.** The draft and verify overhead has to be amortized over many tokens.

Concrete serving measurements show the gap between methods: on one H100 with Llama-3.1-8B-Instruct on MT-bench, SGLang reports 158 tokens/s without speculation, 244 with EAGLE-2 and 373 with EAGLE-3 (https://docs.sglang.ai/advanced_features/speculative_decoding.html). Those are vendor benchmarks; the ordering is the durable part, not the exact numbers.

What to measure in production: mean acceptance length, acceptance rate per request, draft overhead, tokens/s and p50/p99 latency, at the batch sizes you actually serve.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Quadrants of batch size against acceptance rate. Low batch and high acceptance is the latency sweet spot. Low batch and low acceptance only helps when the draft is nearly free. High batch and high acceptance can still raise throughput. High batch and low acceptance usually loses.">
<text class="h" x="20" y="22">where speculation pays</text>
<path class="ln" d="M80,250 H450"/>
<path class="ln" d="M80,250 V40"/>
<text class="s m" x="265" y="272" text-anchor="middle">batch size → decode becomes compute-bound</text>
<text class="s m" x="20" y="146">acceptance →</text>
<text class="s ok" x="96" y="70">latency sweet spot</text>
<text class="s m" x="96" y="88">high α, small batch</text>
<text class="s ac" x="270" y="70">still can raise throughput</text>
<text class="s m" x="270" y="88">high α, big batch</text>
<text class="s m" x="96" y="190">only if the draft is free</text>
<text class="s m" x="96" y="208">low α, small batch</text>
<text class="s wa" x="270" y="190">usually a loss</text>
<text class="s m" x="270" y="208">verify cost, little accepted</text>
<line class="gr" x1="80" y1="140" x2="450" y2="140"/>
<line class="gr" x1="265" y1="40" x2="265" y2="250"/>
<text class="s m" x="450" y="256" text-anchor="end">more batch</text>
<text class="s m" x="84" y="50">more α</text>
</svg>
<figcaption>The win is a product of acceptance, draft cost and spare compute, not a property of speculative decoding alone.</figcaption>
</figure>

## Costs and failure modes

- **Memory.** Draft weights, draft KV cache and tree KV slots all compete with the target's KV cache. A big draft can force a smaller batch.
- **Compute.** Verification does γ+1 positions of target work per pass. The arithmetic increase is (1 − α)(γĉ + γ + 1) / (1 − α^(γ+1)), where ĉ is the draft's relative arithmetic cost (Leviathan et al., Theorem 3.11).
- **Mismatch.** The draft needs the target's tokenizer and chat template; otherwise the tokens are wrong before verification starts.
- **Lossy shortcuts.** Typical acceptance and relaxed verification raise acceptance but no longer preserve the target distribution exactly. Exact rejection sampling does (up to floating point; vLLM notes numerics can still change outputs: https://docs.vllm.ai/en/latest/features/speculative_decoding/).
- **Complexity.** Batched verification with different sampling params, KV rollback, tree masks and per-request draft state are why serving engines own the implementation.

## The lineage in one line

Draft-model speculative decoding (2022–23) → n-gram and prompt lookup (2023) → tree verification / SpecInfer (2023–24) → Medusa heads (2024) → EAGLE feature drafts (2024) → EAGLE-2 dynamic trees (2024) → native MTP and self-speculation (2024–25) → EAGLE-3 training-time test (2025) → dynamic and adaptive speculation in vLLM / SGLang / TensorRT-LLM (2025–26).

## Sources

- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. https://arxiv.org/abs/2211.17192
- Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* 2023. https://arxiv.org/abs/2302.01318
- Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* 2024. https://arxiv.org/abs/2401.10774 · https://github.com/FasterDecoding/Medusa
- Li et al. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.* ICML 2024. https://arxiv.org/abs/2401.15077
- Li et al. *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees.* EMNLP 2024. https://arxiv.org/abs/2406.16858
- Li et al. *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test.* NeurIPS 2025. https://arxiv.org/abs/2503.01840 · https://github.com/SafeAILab/EAGLE
- Miao et al. *SpecInfer: Accelerating Generative LLM Serving with Tree-based Speculative Inference and Verification.* ASPLOS 2024. https://arxiv.org/abs/2305.09781
- Zhou et al. *DistillSpec: Improving Speculative Decoding via Knowledge Distillation.* 2023. https://arxiv.org/abs/2310.08461
- Xia et al. *Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding.* ACL 2024 Findings. https://arxiv.org/abs/2401.07851
- Fu et al. *Break the Sequential Dependency of LLM Inference Using Lookahead Decoding.* 2024. https://arxiv.org/abs/2402.02057
- Saxena. *Prompt Lookup Decoding.* 2023. https://github.com/apoorvumang/prompt-lookup-decoding
- vLLM docs, Speculative Decoding. https://docs.vllm.ai/en/latest/features/speculative_decoding/
- SGLang docs, Speculative Decoding. https://docs.sglang.ai/advanced_features/speculative_decoding.html
- Hugging Face blog, *Assisted Generation.* https://huggingface.co/blog/assisted-generation
