# Chapter 4: ML Fundamentals & Core Concepts

This chapter covers what happens when a model learns: the kinds of ML, the end-to-end workflow, bias and variance, honest evaluation, model selection, optimization, and the scikit-learn API.
After it, you can frame an ML problem, pick and tune a model, measure it with the right metric, and spot overfitting and data leakage before they reach production.

```mermaid
flowchart LR
    accTitle: Chapter 4: ML Fundamentals & Core Concepts
    accDescr: Flowchart: 1. ML Overview and Workflow; 2. Bias-Variance and Overfitting; 3. Cross-Validation; 4. Evaluation Metrics; 5. Model Selection; 6. ML Optimization; ...
  S1["1. ML Overview and Workflow"] --> S2["2. Bias-Variance and Overfitting"]
  S2 --> S3["3. Cross-Validation"]
  S3 --> S4["4. Evaluation Metrics"]
  S4 --> S5["5. Model Selection"]
  S5 --> S6["6. ML Optimization"]
  S6 --> S7["7. Scikit-learn"]
  S7 --> S8["8. Nice to Know"]
  S1 -.- K1["Three families, inductive bias, data leakage"]
  S2 -.- K2["Bias, variance, noise; regularization; double descent"]
  S3 -.- K3["Stratified, time series, group, nested CV"]
  S4 -.- K4["Precision, recall, ROC and PR-AUC, calibration"]
  S5 -.- K5["Baselines, Optuna, AIC and BIC, SHAP"]
  S6 -.- K6["SGD, momentum, AdamW, schedules, clipping"]
  S7 -.- K7["fit, predict, transform; Pipeline; ColumnTransformer"]
  S8 -.- K8["Curse of dimensionality, PAC, conformal prediction"]
```

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Chapter map: the eight sections run in order from ML overview to nice to know. Dashed links show ideas reused later: learning curves from bias-variance and nested CV from cross-validation feed model selection, and data leakage from the overview is fixed by pipelines in scikit-learn."><title>Chapter map: the eight sections run in order from ML overview to nice to know. Dashed links show ideas reused later: learning curves from bias-variance and nested CV from cross-validation feed model selection, and data leakage from the overview is fixed by pipelines in scikit-learn.</title><desc>The sections run top to bottom; dashed links show where an early idea comes back later in the chapter.</desc>
<defs><marker id="b0400a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0400b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="44">frame</text>
<rect class="bx" x="100" y="26" width="180" height="28" rx="5"/><text class="s" x="190" y="44" text-anchor="middle">1 ML overview, workflow</text>
<path class="ln" d="M190,54 V68" marker-end="url(#b0400a)"/>
<text class="s m" x="20" y="88">diagnose</text>
<rect class="bx" x="100" y="70" width="180" height="28" rx="5"/><text class="s" x="190" y="88" text-anchor="middle">2 Bias-variance</text>
<path class="ln" d="M190,98 V112" marker-end="url(#b0400a)"/>
<text class="s m" x="20" y="132">validate</text>
<rect class="bx" x="100" y="114" width="180" height="28" rx="5"/><text class="s" x="190" y="132" text-anchor="middle">3 Cross-validation</text>
<path class="ln" d="M190,142 V156" marker-end="url(#b0400a)"/>
<text class="s m" x="20" y="176">measure</text>
<rect class="bx" x="100" y="158" width="180" height="28" rx="5"/><text class="s" x="190" y="176" text-anchor="middle">4 Evaluation metrics</text>
<path class="ln" d="M190,186 V200" marker-end="url(#b0400a)"/>
<text class="s m" x="20" y="220">choose</text>
<rect class="bxo" x="100" y="202" width="180" height="28" rx="5"/><text class="s" x="190" y="220" text-anchor="middle">5 Model selection</text>
<path class="ln" d="M190,230 V244" marker-end="url(#b0400a)"/>
<text class="s m" x="20" y="264">train</text>
<rect class="bx" x="100" y="246" width="180" height="28" rx="5"/><text class="s" x="190" y="264" text-anchor="middle">6 ML optimization</text>
<path class="ln" d="M190,274 V288" marker-end="url(#b0400a)"/>
<text class="s m" x="20" y="308">build</text>
<rect class="bx" x="100" y="290" width="180" height="28" rx="5"/><text class="s" x="190" y="308" text-anchor="middle">7 Scikit-learn</text>
<path class="ln" d="M190,318 V332" marker-end="url(#b0400a)"/>
<text class="s m" x="20" y="352">go deeper</text>
<rect class="bx" x="100" y="334" width="180" height="28" rx="5"/><text class="s" x="190" y="352" text-anchor="middle">8 Nice to know</text>
<path class="la dash" d="M280,128 H300 V210 H284" marker-end="url(#b0400b)"/>
<path class="la dash" d="M280,84 H330 V222 H284" marker-end="url(#b0400b)"/>
<path class="la dash" d="M280,40 H370 V304 H284" marker-end="url(#b0400b)"/>
<text class="s ac" x="297" y="169" text-anchor="middle" transform="rotate(-90 297 169)">nested CV</text>
<text class="s ac" x="326" y="150" text-anchor="middle" transform="rotate(-90 326 150)">learning curves</text>
<text class="s ac" x="366" y="172" text-anchor="middle" transform="rotate(-90 366 172)">leakage → Pipeline</text>
<text class="s m" x="20" y="390">Dashed: an idea reused by a later section.</text>
</svg>
<figcaption>The sections run top to bottom; dashed links show where an early idea comes back later in the chapter.</figcaption>
</figure>
