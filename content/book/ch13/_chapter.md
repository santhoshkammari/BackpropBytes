# Chapter 13: Probabilistic & Bayesian ML

This chapter teaches you to reason with uncertainty: Bayes' theorem, graphical models, MCMC and variational inference, sequential models, Gaussian Processes and Bayesian Optimization.
After it, you can update beliefs with data, pick an inference method, track hidden states over time, write models in a PPL, tune expensive models with Bayesian Optimization, and report how much to trust a prediction.

```mermaid
flowchart LR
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
