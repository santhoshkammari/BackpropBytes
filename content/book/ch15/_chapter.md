# Chapter 15: ML Systems & Production

This chapter is about everything around the model: data, training loops, deployment, MLOps, monitoring, hardware and LLM apps.
After it, you can design an ML system end to end, ship a model safely, keep it healthy in production, and pick hardware and cloud setups that fit the budget.

```mermaid
flowchart LR
    accTitle: Chapter 15: ML Systems & Production
    accDescr: Flowchart: 1. ML System Design problem to ML formulation three metric layers retrieve then rank; 2. Data Infrastructure lakehouse and pipelines feature stores validation gates; 3. ...
  S1["1. ML System Design<br/>problem to ML formulation<br/>three metric layers<br/>retrieve then rank"]
  S2["2. Data Infrastructure<br/>lakehouse and pipelines<br/>feature stores<br/>validation gates"]
  S3["3. Model Development<br/>baselines and tracking<br/>reproducibility and HPO<br/>registry and A/B tests"]
  S4["4. Deployment and Serving<br/>ONNX and serving modes<br/>quantize, prune, distill<br/>canary and blue-green"]
  S5["5. MLOps<br/>code, data, model CI<br/>continuous training<br/>maturity levels 0 to 2"]
  S6["6. Monitoring and Observability<br/>three kinds of drift<br/>PSI, KS, KL<br/>logs, metrics, traces"]
  S7["7. Infrastructure and Cloud<br/>VRAM math<br/>FSDP, tensor, pipeline<br/>spot and cloud choice"]
  S8["8. AI Engineering with Foundation Models<br/>RAG and prompts as code<br/>evaluation layers<br/>caching and routing"]
  S9["9. Nice to Know<br/>technical debt<br/>feedback loops<br/>regulation and build vs buy"]
  S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9
```

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Chapter map. Design leads to data, then model development, then deployment, then monitoring. MLOps closes the loop from monitoring back to data and retraining. Foundation-model apps are the other path from design: integrate instead of train. Infrastructure runs underneath training and serving. Nice-to-know topics surround the whole system."><title>Chapter map. Design leads to data, then model development, then deployment, then monitoring. MLOps closes the loop from monitoring back to data and retraining. Foundation-model apps are the other path from design: integrate instead of train. Infrastructure runs underneath training and serving. Nice-to-know topics surround the whole system.</title><desc>Sections 1 to 4 and 6 follow one model from idea to production, MLOps closes the loop, and the rest wrap around it.</desc>
<defs><marker id="b1500a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1500b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1500c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">How the nine sections fit</text>
<rect class="bx dash" x="10" y="32" width="460" height="290" rx="10"/>
<rect class="bxa" x="24" y="44" width="128" height="48" rx="6"/><text x="36" y="64">1 design</text><text class="s m" x="36" y="83">problem → ML</text>
<rect class="bxa" x="176" y="44" width="128" height="48" rx="6"/><text x="188" y="64">2 data</text><text class="s m" x="188" y="83">feature stores</text>
<rect class="bxa" x="328" y="44" width="128" height="48" rx="6"/><text x="340" y="64">3 model dev</text><text class="s m" x="340" y="83">baselines, HPO</text>
<rect class="bxa" x="328" y="148" width="128" height="48" rx="6"/><text x="340" y="168">4 deploy</text><text class="s m" x="340" y="187">serve, canary</text>
<rect class="bxo" x="176" y="148" width="128" height="48" rx="6"/><text x="188" y="168">6 monitor</text><text class="s m" x="188" y="187">drift, alerts</text>
<rect class="bx" x="24" y="148" width="128" height="48" rx="6"/><text x="36" y="168">8 LLM apps</text><text class="s m" x="36" y="187">RAG, prompts</text>
<path class="la" d="M152,68 H174" marker-end="url(#b1500a)"/>
<path class="la" d="M304,68 H326" marker-end="url(#b1500a)"/>
<path class="la" d="M392,92 V146" marker-end="url(#b1500a)"/>
<path class="la" d="M328,172 H306" marker-end="url(#b1500a)"/>
<path class="lo" d="M240,148 V94" marker-end="url(#b1500c)"/>
<text class="s ok" x="248" y="118">5 MLOps:</text>
<text class="s ok" x="248" y="134">retrain loop</text>
<path class="ln dash" d="M88,92 V146" marker-end="url(#b1500b)"/>
<text class="s m" x="96" y="118">or</text>
<text class="s m" x="96" y="134">integrate</text>
<rect class="bx" x="24" y="236" width="432" height="40" rx="6"/>
<text class="s" x="240" y="261" text-anchor="middle">7 infrastructure: GPUs, VRAM, parallelism, cloud cost</text>
<path class="ln" d="M392,234 V198" marker-end="url(#b1500b)"/>
<text class="s m" x="384" y="222" text-anchor="end">runs training and serving</text>
<text class="s m" x="240" y="308" text-anchor="middle">9 around it all: debt, feedback loops, rules, teams</text>
</svg>
<figcaption>Sections 1 to 4 and 6 follow one model from idea to production, MLOps closes the loop, and the rest wrap around it.</figcaption>
</figure>
