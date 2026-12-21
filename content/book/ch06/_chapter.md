# Chapter 6: Unsupervised Learning

This chapter is about finding structure in data that has no labels: groups, low-dimensional shape, and odd points.
After it, you can pick and tune a clustering method, compress or plot high-dimensional data, build an anomaly detector, and explain how EM fits a Gaussian mixture.

```mermaid
flowchart LR
    accTitle: Chapter 6: Unsupervised Learning
    accDescr: Flowchart: 1. Clustering; 2. Dimensionality Reduction; 3. Anomaly Detection; 4. EM and Gaussian Mixtures; 5. Nice to Know; K-Means and K-Means++; ...
  S1["1. Clustering"] --> S2["2. Dimensionality Reduction"]
  S2 --> S3["3. Anomaly Detection"]
  S3 --> S4["4. EM and Gaussian Mixtures"]
  S4 --> S5["5. Nice to Know"]
  S1 --- K1["K-Means and K-Means++"]
  S1 --- K2["DBSCAN, HDBSCAN, hierarchical"]
  S1 --- K3["Silhouette, ARI, stability"]
  S2 --- K4["Curse of dimensionality"]
  S2 --- K5["PCA via SVD"]
  S2 --- K6["t-SNE vs UMAP"]
  S3 --- K7["Learn normal, flag different"]
  S3 --- K8["Isolation Forest, LOF"]
  S3 --- K9["PR-AUC, drift"]
  S4 --- K10["E-step and M-step"]
  S4 --- K11["ELBO guarantee"]
  S4 --- K12["BIC, singularity guard"]
  S5 --- K13["Association rules, topics"]
  S5 --- K14["Semi-supervised learning"]
  S5 --- K15["Interview gotchas"]
```

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Chapter 6 map. Dimensionality reduction feeds clustering: reduce first. Clustering hands GMM to section 4, which fits it with EM. GMM low likelihood feeds anomaly detection, and so does the autoencoder idea from dimensionality reduction. Section 5 builds on all four, for example BERTopic is UMAP plus HDBSCAN."><title>Chapter 6 map. Dimensionality reduction feeds clustering: reduce first. Clustering hands GMM to section 4, which fits it with EM. GMM low likelihood feeds anomaly detection, and so does the autoencoder idea from dimensionality reduction. Section 5 builds on all four, for example BERTopic is UMAP plus HDBSCAN.</title><desc>Numbers give the reading order; each arrow shows an idea one section hands to another.</desc>
<defs><marker id="b0600a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0600a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="40" width="180" height="50" rx="5"/>
<text x="100" y="61.5" text-anchor="middle">1 Clustering</text>
<text class="s m" x="100" y="77.8" text-anchor="middle">K-Means, HDBSCAN</text>
<rect class="bxa" x="290" y="40" width="180" height="50" rx="5"/>
<text x="380" y="61.5" text-anchor="middle">2 Dim reduction</text>
<text class="s m" x="380" y="77.8" text-anchor="middle">PCA, t-SNE, UMAP</text>
<rect class="bx" x="10" y="170" width="180" height="50" rx="5"/>
<text x="100" y="191.5" text-anchor="middle">4 EM and GMM</text>
<text class="s m" x="100" y="207.8" text-anchor="middle">E-step, M-step</text>
<rect class="bx" x="290" y="170" width="180" height="50" rx="5"/>
<text x="380" y="191.5" text-anchor="middle">3 Anomaly detection</text>
<text class="s m" x="380" y="207.8" text-anchor="middle">IForest, LOF</text>
<rect class="bx dash" x="10" y="300" width="460" height="66" rx="5"/>
<text x="240" y="321.5" text-anchor="middle">5 Nice to know</text>
<text class="s m" x="240" y="337.8" text-anchor="middle">BERTopic = UMAP + HDBSCAN</text>
<text class="s m" x="240" y="353.8" text-anchor="middle">spectral, fuzzy, semi-supervised</text>
<line class="la" x1="290" y1="65" x2="192" y2="65" marker-end="url(#b0600a1)"/>
<text class="s ac" x="240" y="56" text-anchor="middle">reduce first</text>
<line class="la" x1="100" y1="90" x2="100" y2="168" marker-end="url(#b0600a1)"/>
<text class="s ac" x="108" y="126">GMM is fit</text>
<text class="s ac" x="108" y="142">by EM</text>
<line class="ln" x1="380" y1="90" x2="380" y2="168" marker-end="url(#b0600a2)"/>
<text class="s m" x="372" y="126" text-anchor="end">autoencoder</text>
<text class="s m" x="372" y="142" text-anchor="end">≈ PCA</text>
<line class="la" x1="190" y1="195" x2="288" y2="195" marker-end="url(#b0600a1)"/>
<text class="s ac" x="240" y="186" text-anchor="middle">low</text>
<text class="s ac" x="240" y="214" text-anchor="middle">likelihood</text>
<line class="ln dash" x1="100" y1="220" x2="100" y2="298" marker-end="url(#b0600a2)"/>
<line class="ln dash" x1="380" y1="220" x2="380" y2="298" marker-end="url(#b0600a2)"/>
<text class="s m" x="240" y="266" text-anchor="middle">all four feed in</text>
<text class="s m" x="10" y="22">groups, shape, odd points</text>
</svg>
<figcaption>Numbers give the reading order; each arrow shows an idea one section hands to another.</figcaption>
</figure>
