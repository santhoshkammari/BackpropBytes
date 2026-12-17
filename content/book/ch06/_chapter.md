# Chapter 6: Unsupervised Learning

This chapter is about finding structure in data that has no labels: groups, low-dimensional shape, and odd points.
After it, you can pick and tune a clustering method, compress or plot high-dimensional data, build an anomaly detector, and explain how EM fits a Gaussian mixture.

```mermaid
flowchart LR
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
