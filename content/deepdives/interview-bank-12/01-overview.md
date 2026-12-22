# Interview Question Bank: Part 12 MLOps

Part 12 is the production lifecycle: why models rot, data foundations, experiments, testing and CI/CD, compute, deployment and serving, monitoring and drift, LLMOps, and system design. This bank turns that into practice. Every question is original, has a short model answer, and links to the part 12 section (or long read) that explains the idea in full.

## How to use it

- **Answer before you read.** Cover the answer, say yours out loud in about 60 seconds, then compare.
- **Score each one.** 2 = complete and correct, 1 = right idea but a gap, 0 = missed. Anything below 2, open the linked topic and re-answer tomorrow.
- **Interviewers follow up.** For every answer, be ready for "why?" and "when would that be wrong?".
- **Bands are independent.** Drill the one you need; no need to go in order.

## The five bands

| Band | Questions | What it covers |
|---|---|---|
| [A — Lifecycle and data foundations](02-lifecycle-data.html) | Q1–Q12 | MLOps vs DevOps, model rot, maturity levels, technical debt, lakes and warehouses, data versioning, feature stores, orchestration, data-centric AI |
| [B — Experiments, testing and the platform](03-experiments-testing-platform.html) | Q13–Q26 | Tracking, registry, HPO, offline eval, A/B traps, the three pipelines, continuous training, behavioral and data tests, validation gates, IaC |
| [C — Compute, deployment and serving](04-compute-deployment-serving.html) | Q27–Q40 | GPU memory, roofline, KV cache, containers, Kubernetes, spot, serving modes, serialization, batching, percentiles, Little's law, canary vs blue-green vs A/B, optimization |
| [D — Monitoring, drift and LLMOps](05-monitoring-llmops.html) | Q41–Q52 | Drift types, PSI/KS/KL, label-less evaluation, CUSUM, observability, triage at 2 AM, LLMOps, LLM evals, judge biases, RAG vs fine-tuning |
| [E — Math, coding and system design](06-math-coding-system-design.html) | Q53–Q60 | Sample size, GPU and KV arithmetic, queueing, PSI and CUSUM code, a point-in-time join, fraud detection, a RAG assistant |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Part 12 splits into five interview bands: A lifecycle and data, Q1 to Q12; B experiments and testing, Q13 to Q26; C compute and serving, Q27 to Q40; D monitoring and LLMOps, Q41 to Q52; E math, coding and system design, Q53 to Q60.">
<defs><marker id="ib12Ov" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="22" text-anchor="middle">60 questions, five bands</text>
<rect class="bxa" x="120" y="36" width="240" height="34" rx="6"/>
<text x="240" y="58" text-anchor="middle">Part 12 · MLOps</text>
<path class="ln" d="M240,70 V88"/>
<path class="ln" d="M52,88 H428"/>
<path class="ln" d="M52,88 V106" marker-end="url(#ib12Ov)"/>
<path class="ln" d="M146,88 V106" marker-end="url(#ib12Ov)"/>
<path class="ln" d="M240,88 V106" marker-end="url(#ib12Ov)"/>
<path class="ln" d="M334,88 V106" marker-end="url(#ib12Ov)"/>
<path class="ln" d="M428,88 V106" marker-end="url(#ib12Ov)"/>
<rect class="bx" x="10" y="108" width="84" height="96" rx="6"/>
<text class="h" x="52" y="130" text-anchor="middle">A</text>
<text class="s" x="52" y="150" text-anchor="middle">lifecycle</text>
<text class="s" x="52" y="166" text-anchor="middle">&amp; data</text>
<text class="s m" x="52" y="188" text-anchor="middle">Q1–12</text>
<rect class="bx" x="104" y="108" width="84" height="96" rx="6"/>
<text class="h" x="146" y="130" text-anchor="middle">B</text>
<text class="s" x="146" y="150" text-anchor="middle">experiments</text>
<text class="s" x="146" y="166" text-anchor="middle">&amp; testing</text>
<text class="s m" x="146" y="188" text-anchor="middle">Q13–26</text>
<rect class="bx" x="198" y="108" width="84" height="96" rx="6"/>
<text class="h" x="240" y="130" text-anchor="middle">C</text>
<text class="s" x="240" y="150" text-anchor="middle">compute &amp;</text>
<text class="s" x="240" y="166" text-anchor="middle">serving</text>
<text class="s m" x="240" y="188" text-anchor="middle">Q27–40</text>
<rect class="bx" x="292" y="108" width="84" height="96" rx="6"/>
<text class="h" x="334" y="130" text-anchor="middle">D</text>
<text class="s" x="334" y="150" text-anchor="middle">monitoring</text>
<text class="s" x="334" y="166" text-anchor="middle">&amp; LLMOps</text>
<text class="s m" x="334" y="188" text-anchor="middle">Q41–52</text>
<rect class="bx" x="386" y="108" width="84" height="96" rx="6"/>
<text class="h" x="428" y="130" text-anchor="middle">E</text>
<text class="s" x="428" y="150" text-anchor="middle">math, code,</text>
<text class="s" x="428" y="166" text-anchor="middle">design</text>
<text class="s m" x="428" y="188" text-anchor="middle">Q53–60</text>
<text class="s m" x="240" y="228" text-anchor="middle">Each answer links to the part 12 section that explains it.</text>
<text class="s m" x="240" y="244" text-anchor="middle">Start with the band you would fail today.</text>
</svg>
<figcaption>The whole part, grouped by what an interview actually asks about.</figcaption>
</figure>

## Ground rules for the answers

- **Numbers are worked, not remembered.** Every count, threshold and memory figure here is derived from a stated formula or taken from the official documentation, and the arithmetic is shown so you can check it.
- **Version matters.** Where a fact changed recently (MLOps levels, vLLM throughput, judge agreement), the answer says what it refers to.
- **Short is the point.** A model answer is what you would say in an interview, not a blog post. The linked topic is the long version.
- **Say the trade-off.** Most MLOps questions have no single right answer; an answer that names the constraint (latency, cost, freshness, risk) and picks one beats a list of tools.
