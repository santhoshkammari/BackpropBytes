# Chapter 2: Mathematical Foundations

This chapter gives you the math that ML runs on: notation, linear algebra, calculus, probability, optimization, information theory and numerical computing.
After it, you can read an ML formula symbol by symbol, see where loss functions and regularization come from, and spot the numerical traps that turn training into NaN.

```mermaid
flowchart LR
    accTitle: Chapter 2: Mathematical Foundations
    accDescr: Flowchart: 1. Mathematical Notation symbols as code reading attention; 2. Linear Algebra matrices as transforms PCA and SVD; 3. Calculus chain rule backprop and autodiff; 4. ...
  S1["1. Mathematical Notation<br/>symbols as code<br/>reading attention"] --> S2["2. Linear Algebra<br/>matrices as transforms<br/>PCA and SVD"]
  S2 --> S3["3. Calculus<br/>chain rule<br/>backprop and autodiff"]
  S3 --> S4["4. Probability and Statistics<br/>Bayes theorem<br/>MLE gives losses"]
  S4 --> S5["5. Optimization<br/>convexity<br/>KKT and duality"]
  S5 --> S6["6. Information Theory<br/>entropy and KL<br/>mutual information"]
  S6 --> S7["7. Numerical Computing<br/>floating point<br/>log-sum-exp, mixed precision"]
  S7 --> S8["8. Nice to Know<br/>field guide<br/>interview gotchas"]
```

<figure class="dg">
<svg viewBox="0 0 480 446" role="img" aria-label="Map of chapter 2. Notation feeds linear algebra and probability. Linear algebra leads to calculus through matrices; probability leads to information theory through entropy. Calculus gives gradients, information theory gives cross-entropy, and probability gives losses through MLE; all three meet in optimization. Optimization leads to numerical computing for stable math, and to the nice-to-know section for deeper topics."><title>Map of chapter 2. Notation feeds linear algebra and probability. Linear algebra leads to calculus through matrices; probability leads to information theory through entropy. Calculus gives gradients, information theory gives cross-entropy, and probability gives losses through MLE; all three meet in optimization. Optimization leads to numerical computing for stable math, and to the nice-to-know section for deeper topics.</title><desc>Linear algebra, calculus, probability and information theory all feed optimization; numerical computing makes it run safely on real hardware.</desc>
<defs><marker id="b0200a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0200b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="12" width="180" height="48" rx="6"/><text class="h" x="240" y="33" text-anchor="middle">1. Notation</text><text class="s m" x="240" y="51" text-anchor="middle">symbols as code</text>
<rect class="bxa" x="20" y="100" width="180" height="48" rx="6"/><text class="h" x="110" y="121" text-anchor="middle">2. Linear algebra</text><text class="s m" x="110" y="139" text-anchor="middle">matrices, SVD</text>
<rect class="bxa" x="280" y="100" width="180" height="48" rx="6"/><text class="h" x="370" y="121" text-anchor="middle">4. Probability</text><text class="s m" x="370" y="139" text-anchor="middle">Bayes, MLE</text>
<rect class="bxa" x="20" y="196" width="180" height="48" rx="6"/><text class="h" x="110" y="217" text-anchor="middle">3. Calculus</text><text class="s m" x="110" y="235" text-anchor="middle">chain rule, backprop</text>
<rect class="bxa" x="280" y="196" width="180" height="48" rx="6"/><text class="h" x="370" y="217" text-anchor="middle">6. Information</text><text class="s m" x="370" y="235" text-anchor="middle">entropy, KL</text>
<rect class="bxo" x="150" y="292" width="180" height="48" rx="6"/><text class="h" x="240" y="313" text-anchor="middle">5. Optimization</text><text class="s m" x="240" y="331" text-anchor="middle">convexity, KKT</text>
<rect class="bxw" x="20" y="388" width="180" height="48" rx="6"/><text class="h" x="110" y="409" text-anchor="middle">7. Numerical</text><text class="s m" x="110" y="427" text-anchor="middle">floats, log-sum-exp</text>
<rect class="bx" x="280" y="388" width="180" height="48" rx="6"/><text class="h" x="370" y="409" text-anchor="middle">8. Nice to know</text><text class="s m" x="370" y="427" text-anchor="middle">field guide</text>
<path class="ln" d="M190,60 L122,97" marker-end="url(#b0200a)"/><path class="ln" d="M290,60 L358,97" marker-end="url(#b0200a)"/>
<text class="s m" x="240" y="90" text-anchor="middle">symbols</text>
<path class="ln" d="M110,148 V194" marker-end="url(#b0200a)"/><text class="s m" x="102" y="176" text-anchor="end">matrices</text>
<path class="ln" d="M370,148 V194" marker-end="url(#b0200a)"/><text class="s m" x="378" y="176">entropy of p</text>
<path class="la" d="M110,244 L188,289" marker-end="url(#b0200b)"/><text class="s ac" x="142" y="282" text-anchor="end">gradients</text>
<path class="la" d="M370,244 L292,289" marker-end="url(#b0200b)"/><text class="s ac" x="338" y="282">cross-entropy</text>
<path class="la" d="M280,130 C242,150 240,220 240,290" marker-end="url(#b0200b)"/><text class="s ac" x="234" y="182" text-anchor="end">MLE → losses</text>
<path class="ln" d="M200,340 L122,385" marker-end="url(#b0200a)"/><text class="s m" x="132" y="360" text-anchor="end">stable math</text>
<path class="ln dash" d="M280,340 L358,385" marker-end="url(#b0200a)"/><text class="s m" x="338" y="360">deeper</text>
</svg>
<figcaption>Linear algebra, calculus, probability and information theory all feed optimization; numerical computing makes it run safely on real hardware.</figcaption>
</figure>
