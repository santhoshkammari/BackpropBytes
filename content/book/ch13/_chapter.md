# Chapter 13: Probabilistic & Bayesian ML

This chapter teaches you to reason with uncertainty: Bayes' theorem, graphical models, MCMC and variational inference, sequential models, Gaussian Processes and Bayesian Optimization.
After it, you can update beliefs with data, pick an inference method, track hidden states over time, write models in a PPL, tune expensive models with Bayesian Optimization, and report how much to trust a prediction.

```mermaid
flowchart LR
    accTitle: Chapter 13: Probabilistic & Bayesian ML
    accDescr: Flowchart: 1. Bayesian Fundamentals; 2. Probabilistic Models & Inference; 3. Sequential Models & PPLs; 4. Gaussian Processes & Bayesian Optimization; 5. Nice to Know; Prior, ...
  S1["1. Bayesian Fundamentals"] --> S2["2. Probabilistic Models & Inference"]
  S2 --> S3["3. Sequential Models & PPLs"]
  S3 --> S4["4. Gaussian Processes & Bayesian Optimization"]
  S4 --> S5["5. Nice to Know"]
  S1 --- A1["Prior, likelihood, posterior"]
  S1 --- A2["Beta-Binomial updating"]
  S1 --- A3["MAP equals regularization"]
  S2 --- B1["Bayesian networks, MRFs"]
  S2 --- B2["MCMC: MH, Gibbs, HMC, NUTS"]
  S2 --- B3["VI and the ELBO"]
  S3 --- C1["HMMs: forward, Viterbi"]
  S3 --- C2["Kalman and particle filters"]
  S3 --- C3["PyMC, Stan, NumPyro, Pyro"]
  S4 --- D1["Kernels: Matérn-5/2"]
  S4 --- D2["Sparse GPs"]
  S4 --- D3["Acquisition: EI, UCB"]
  S5 --- E1["Bayesian deep learning"]
  S5 --- E2["Causal inference"]
  S5 --- E3["Conformal prediction"]
```

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Chapter 13 map: Bayesian fundamentals lead to models and inference. Inference feeds sequential models and PPLs, and Gaussian processes and Bayesian optimization. Both of those lead to the nice-to-know section."><title>Chapter 13 map: Bayesian fundamentals lead to models and inference. Inference feeds sequential models and PPLs, and Gaussian processes and Bayesian optimization. Both of those lead to the nice-to-know section.</title><desc>Numbers give the reading order; each arrow points from a section to a section that builds on it.</desc>
<defs><marker id="b1300aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1300ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="120" y="14" width="240" height="50" rx="5"/>
<text x="240" y="35.5" text-anchor="middle">1 Bayesian fundamentals</text>
<text class="s m" x="240" y="52.5" text-anchor="middle">prior × likelihood → posterior</text>
<rect class="bxa" x="140" y="112" width="200" height="50" rx="5"/>
<text x="240" y="133.5" text-anchor="middle">2 Models &amp; inference</text>
<text class="s m" x="240" y="150.5" text-anchor="middle">graphs, MCMC, VI</text>
<rect class="bx" x="10" y="226" width="210" height="50" rx="5"/>
<text x="115" y="247.5" text-anchor="middle">3 Sequential &amp; PPLs</text>
<text class="s m" x="115" y="264.5" text-anchor="middle">HMM, Kalman, PyMC</text>
<rect class="bx" x="260" y="226" width="210" height="50" rx="5"/>
<text x="365" y="247.5" text-anchor="middle">4 GPs &amp; Bayes. Opt.</text>
<text class="s m" x="365" y="264.5" text-anchor="middle">kernels, EI, UCB</text>
<rect class="bx" x="140" y="336" width="200" height="50" rx="5"/>
<text x="240" y="357.5" text-anchor="middle">5 Nice to know</text>
<text class="s m" x="240" y="374.5" text-anchor="middle">BNNs, causal, conformal</text>
<path class="la" d="M240,64 V110" marker-end="url(#b1300aa)"/>
<text class="s ac" x="250" y="92">posterior hard to compute</text>
<path class="ln" d="M180,162 L128,224" marker-end="url(#b1300ab)"/>
<text class="s m" x="146" y="200" text-anchor="end">Bayes over time</text>
<path class="ln" d="M300,162 L352,224" marker-end="url(#b1300ab)"/>
<text class="s m" x="334" y="200">Laplace, EP, VI</text>
<path class="ln" d="M115,276 L190,334" marker-end="url(#b1300ab)"/>
<text class="s m" x="140" y="318" text-anchor="end">BNNs</text>
<path class="ln" d="M365,276 L290,334" marker-end="url(#b1300ab)"/>
<text class="s m" x="340" y="318">Laplace, EP</text>
</svg>
<figcaption>Numbers give the reading order; each arrow points from a section to a section that builds on it.</figcaption>
</figure>
