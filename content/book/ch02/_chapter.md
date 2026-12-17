# Chapter 2: Mathematical Foundations

This chapter gives you the math that ML runs on: notation, linear algebra, calculus, probability, optimization, information theory and numerical computing.
After it, you can read an ML formula symbol by symbol, see where loss functions and regularization come from, and spot the numerical traps that turn training into NaN.

```mermaid
flowchart LR
  S1["1. Mathematical Notation<br/>symbols as code<br/>reading attention"] --> S2["2. Linear Algebra<br/>matrices as transforms<br/>PCA and SVD"]
  S2 --> S3["3. Calculus<br/>chain rule<br/>backprop and autodiff"]
  S3 --> S4["4. Probability and Statistics<br/>Bayes theorem<br/>MLE gives losses"]
  S4 --> S5["5. Optimization<br/>convexity<br/>KKT and duality"]
  S5 --> S6["6. Information Theory<br/>entropy and KL<br/>mutual information"]
  S6 --> S7["7. Numerical Computing<br/>floating point<br/>log-sum-exp, mixed precision"]
  S7 --> S8["8. Nice to Know<br/>field guide<br/>interview gotchas"]
```
