# Probability & Statistics

## Idea

Probability is the language ML models think in. With one spam filter example, this section shows how a few probability rules give loss functions (MLE), regularization (MAP), Bayesian updates and honest model comparison.

## Picture

```mermaid
flowchart TD
    accTitle: Probability & Statistics
    accDescr: Flowchart: Sample space and events; Conditional probability P(A|B) is not P(B|A); Bayes theorem prior, likelihood, posterior; Random variables PMF, PDF, CDF; Distribution toolkit ...
  A["Sample space and events"] --> B["Conditional probability<br/>P(A|B) is not P(B|A)"]
  B --> C["Bayes theorem<br/>prior, likelihood, posterior"]
  C --> D["Random variables<br/>PMF, PDF, CDF"]
  D --> E["Distribution toolkit<br/>Bernoulli, Gaussian, Beta"]
  E --> F["Expectation and variance"]
  F --> G["LLN and CLT<br/>why SGD works"]
  E --> H["MLE gives loss functions"]
  H --> I["MAP gives regularization"]
  I --> J["Bayesian inference<br/>conjugacy, MCMC, VI"]
  G --> K["Hypothesis testing<br/>p-values, A/B tests"]
```

**TL;DR:** Probability is language ML models think in. Every prediction is distribution. Every loss function is negative log-likelihood in costume. Bayes' theorem updates beliefs when data arrives. Runs spam filters to GPT. Distributions = toolkit: know which one fits, stop being person who calls `model.fit()`, become person who knows what happens inside. MLE derives loss functions. MAP gives regularization. CLT explains why SGD works. Section is probabilistic backbone for rest of book.

## The Topic I Kept Putting Off

I dodged probability long time. Could train models and tune hyperparameters, but when someone asked me to derive loss from first principles or explain why L2 regularization matches Gaussian prior, I changed subject. Worked until colleague asked why fraud detector's 99.5% accuracy meant nothing — and I had no answer.

So I learned like practitioners learn: hit wall, find math explaining wall, move forward. Same plan here.

**Probability** = mathematics of uncertainty. **Statistics** = drawing conclusions from data under uncertainty. Together, foundation of ML. Every model output is probability distribution. Every loss function is likelihood in disguise. Every regularization term is prior belief about parameters. Every training run is optimization over probabilistic objective. You can use ML without this. Many do. Ceiling comes fast.

Prereqs: basic Python, NumPy, earlier notation. If you know derivative and matrix, good. We define rest on way.

One running example for whole section: build **spam filter**. Start with three emails. Make filter smarter step by step. Each concept stays only if it improves filter. End state: see how few probability rules connect to loss functions, regularization, Bayesian inference, even GPT architecture. Go.

## The Language of Uncertainty

Start with three emails in inbox. One from friend. One newsletter. One sells discount pharmaceuticals. We want classifier labeling each spam or not-spam. Need language for uncertain outcomes. Language = probability.

### Sample Space, Events, and Probabilities

**sample space** Ω = set of all possible outcomes. For one email: {spam, not-spam}. For three emails: every label combination — eight total. **Event** = any subset of sample space: "at least one email is spam" is event. "all three are spam" is another.

Probability assigns number from 0 to 1 to each event. Three axioms run whole show: probabilities non-negative, probability of whole sample space is 1, probabilities of mutually exclusive events add. Done. Every theorem here — Bayes' theorem, law of total probability, rest — comes from those three rules. Big structure. Tiny foundation.

If roughly 45% of email is spam, assign P(spam) = 0.45 for random email. But what does number *mean*? Depends on who answers.

### Two Philosophies: Frequentist and Bayesian

**Frequentist**: P(spam) = 0.45 means if you drew huge number of random emails, about 45% would be spam. Probability = long-run frequency. One-off event probabilities do not fit strict frequentist view; specific email either is spam or isn't.

**Bayesian**: P(spam) = 0.45 means given what I know now, belief this email is spam is 0.45. Probability = state of knowledge, not physical frequency. Lets you reason about one-off events, update beliefs with evidence, put distributions over parameters.

In ML, split matters. MLE is frequentist — find parameters that best explain observed data. MAP and full Bayesian inference are Bayesian — add priors, produce parameter distributions. Most practitioners use whatever builds better model. I lean Bayesian for regularization and uncertainty. I still use MLE every day. Math stays same.

Back to spam filter. Three emails. Features observed: contains "free," has attachment, sender in contacts. Now we need partial information — know something, update belief. That is conditional probability.

## Conditional Probability — Where the Mistakes Live

Suppose email contains "free." Does belief about spam change? Yes. Emails with "free" are more likely spam. **Conditional probability** formalizes this: P(A|B) = probability of A given B happened.

Definition: P(A|B) = P(A ∩ B) / P(B). Read it like this: among cases where B happened, what fraction also had A? Denominator P(B) shrinks universe to outcomes where B is true. Simple ratio. Core tool of probabilistic reasoning.

For spam filter: P(spam | "free") = P(spam AND "free") / P("free"). If 40% of all emails are spam-with-"free" and 50% contain "free," then P(spam | "free") = 0.40 / 0.50 = 0.80. Knowing "free" pushes spam belief from 0.45 to 0.80. Conditioning.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A unit square of all emails split into contains free (half) and no free (half). Spam and free is 0.40, not spam and free 0.10, spam and no free 0.05, not spam and no free 0.45. Inside the free column, spam is 0.40 of 0.50, so 0.80."><title>A unit square of all emails split into contains free (half) and no free (half). Spam and free is 0.40, not spam and free 0.10, spam and no free 0.05, not spam and no free 0.45. Inside the free column, spam is 0.40 of 0.50, so 0.80.</title><desc>Conditioning on “free” keeps only the left column; spam fills 0.40 of its 0.50, so P(spam | free) = 0.80.</desc>
<text class="s" x="80" y="40" text-anchor="middle">“free”</text>
<text class="s m" x="180" y="40" text-anchor="middle">no “free”</text>
<rect class="bxw" x="30" y="50" width="100" height="160" rx="0"/>
<text class="s" x="80" y="126.2" text-anchor="middle">spam</text>
<text class="s" x="80" y="142.2" text-anchor="middle">0.40</text>
<rect class="bx" x="30" y="210" width="100" height="40" rx="0"/>
<text class="s" x="80" y="234.2" text-anchor="middle">0.10</text>
<rect class="bxw" x="130" y="50" width="100" height="20" rx="0"/>
<text class="s" x="180" y="64.2" text-anchor="middle">0.05</text>
<rect class="bx" x="130" y="70" width="100" height="180" rx="0"/>
<text class="s" x="180" y="156.2" text-anchor="middle">not spam</text>
<text class="s" x="180" y="172.2" text-anchor="middle">0.45</text>
<rect class="la" x="27" y="47" width="106" height="206" rx="3"/>
<text class="s ac" x="80" y="272" text-anchor="middle">P(free) = 0.50</text>
<text class="s m" x="180" y="272" text-anchor="middle">0.50</text>
<text class="s m" x="20" y="292">areas = probabilities, total 1</text>
<text class="s ac" x="260" y="70">Condition on “free”:</text>
<text class="s ac" x="260" y="88">keep only that column</text>
<text class="mono" x="260" y="124">P(spam | free)</text>
<text class="mono" x="260" y="146">= 0.40 / 0.50</text>
<text class="mono ok" x="260" y="168">= 0.80</text>
<text class="s m" x="260" y="204">before: P(spam) = 0.45</text>
<text class="s m" x="260" y="222">(0.40 + 0.05)</text>
</svg>
<figcaption>Conditioning on “free” keeps only the left column; spam fills 0.40 of its 0.50, so P(spam | free) = 0.80.</figcaption>
</figure>

### The Trap: P(A|B) ≠ P(B|A)

I mixed up P(A|B) and P(B|A) for years. Not definition problem. Gut-swap problem. Common trap. Name: **prosecutor's fallacy**. It has sent innocent people to prison.

P(contains "free" | spam) is high — spammers love "free." But P(spam | contains "free") asks different question. Legitimate emails use it too — free trials, free shipping, "feel free to reach out." Probability of feature given class = **likelihood**. Probability of class given feature = **posterior**. Not same. Bayes' theorem converts between them.

In ML terms: P(data | model) = likelihood — easy from model. P(model | data) = posterior — what you want. Every training run wrestles with this split.

**The swap test:** See P(A|B)? Pause. Ask: "Am I secretly thinking P(B|A)?" This error breaks more probabilistic reasoning than anything else. Shows up in diagnoses, courts, spam filters, model evaluation.

### Independence and Conditional Independence

Events A and B are **independent** if knowing one tells nothing about other: P(A|B) = P(A), equivalently P(A ∩ B) = P(A) · P(B). Two coin flips are independent. First flip landing heads tells nothing about second.

ML uses independence assumptions hard. Naive Bayes — engine behind many early spam filters — assumes features are **conditionally independent** given class label. That means: P(has "free", has attachment, not in contacts | spam) = P(has "free" | spam) · P(has attachment | spam) · P(not in contacts | spam). Wild assumption. "free" and attachments are clearly correlated in spam. Naive Bayes still works surprisingly well because classification boundary can be decent even when probability estimates are garbage.

**Conditional independence** is subtler: A and B are conditionally independent given C if P(A, B | C) = P(A|C) · P(B|C). Two symptoms may be correlated overall but conditionally independent given disease. Bayesian networks are built on this — factor huge joint distributions into small tractable pieces.

### The Chain Rule and Autoregressive Models

**Chain rule of probability** breaks any joint distribution into product of conditionals: P(A, B, C) = P(A) · P(B|A) · P(C|A, B). For n variables: P(x₁, x₂, ..., xₙ) = P(x₁) · P(x₂|x₁) · P(x₃|x₁,x₂) · ... · P(xₙ|x₁,...,xₙ₋₁). Not assumption. Mathematical identity. Always true.

GPT works this way. It factors text-sequence probability as: P(token₁) · P(token₂|token₁) · P(token₃|token₁,token₂) · ... Each token prediction conditions on previous tokens. Chain rule guarantees factorization is exact — no information lost. Model job: estimate each conditional well. WaveNet does same for audio. PixelCNN for images. Autoregressive models = chain rule turned into architecture.

Spam filter could use chain rule too. Instead of assuming independent features, model P(has "free", has attachment, not in contacts | spam) = P(has "free" | spam) · P(has attachment | has "free", spam) · P(not in contacts | has "free", has attachment, spam). More accurate. But needs exponentially more data to estimate conditionals. Naive Bayes assumption is wrong, but it keeps data requirements manageable. Every modeling choice is tradeoff.

## Bayes' Theorem — The One Equation

We built to this. Know P(A|B) = P(A ∩ B) / P(B). Also know P(B|A) = P(A ∩ B) / P(A). Both share P(A ∩ B) in numerator. Set equal. Rearrange:

**P(A|B) = P(B|A) · P(A) / P(B)**

That is Bayes' theorem. It flips conditional — turns P(B|A) into P(A|B). In ML notation, with parameters θ and data D:

**P(θ|D) = P(D|θ) · P(θ) / P(D)**

| **Term** | **Name** | **Role** |
|---|---|---|
| P(θ\|D) | **Posterior** | What you believe about θ after seeing data |
| P(D\|θ) | **Likelihood** | How probable the data is under a specific θ |
| P(θ) | **Prior** | What you believed about θ before seeing data |
| P(D) | **Evidence (marginal likelihood)** | Normalizing constant — sum of likelihood × prior over all θ |

### The Courtroom Analogy

Think courtroom. **Prior** = "innocent until proven guilty" before evidence. **Likelihood** = testimony: if defendant did crime, how probable is this evidence? **Posterior** = jury verdict: after evidence, how confident are we in guilt? Bayes' theorem is rational update from starting assumption to verdict, weighted by evidence strength.

With little evidence, prior dominates — jury should lean innocence. With overwhelming evidence, likelihood dominates — data overwhelms prior. Same behavior we want in ML: cautious with small datasets, data-driven with large ones.

Same pattern in weather. Prior = yesterday's forecast. Evidence = today's satellite data. Posterior = updated forecast. Rain probability jumping from 30% to 70% after new radar? Bayes' theorem working.

### The Medical Test Example (Base Rate Fallacy)

This example made Bayes click for me. Result shocked me first time.

Disease affects 1 in 1,000 people. Test has 99% sensitivity (P(positive|disease) = 0.99) and 95% specificity (P(negative|no disease) = 0.95). You test positive. Probability you actually have disease?

Most people — doctors too, studies show — guess 95% or 99%. Real answer: about 2%.

```python
import numpy as np

# Bayes' theorem: the medical test that humbles everyone
prevalence = 0.001           # P(disease) — the base rate
sensitivity = 0.99           # P(positive | disease) — true positive rate
specificity = 0.95           # P(negative | no disease)
false_positive_rate = 1 - specificity  # P(positive | no disease) = 0.05

# Law of total probability: P(positive)
p_positive = (sensitivity * prevalence) + (false_positive_rate * (1 - prevalence))

# Bayes' theorem: P(disease | positive)
p_disease_given_positive = (sensitivity * prevalence) / p_positive

print(f"P(positive)         = {p_positive:.5f}")
print(f"P(disease|positive) = {p_disease_given_positive:.4f}")
# P(disease|positive) ≈ 0.0194 — less than 2%!

# The counting approach makes it vivid:
n = 100_000
sick = int(n * prevalence)                        # 100 actually sick
healthy = n - sick                                 # 99,900 healthy
true_positives = int(sick * sensitivity)           # 99 caught correctly
false_positives = int(healthy * false_positive_rate)  # 4,995 false alarms

print(f"\nOut of {n:,} people:")
print(f"  Actually sick who test positive:  {true_positives}")
print(f"  Healthy who test positive:        {false_positives}")
print(f"  Total positive tests:             {true_positives + false_positives}")
print(f"  Chance you're actually sick:      {true_positives/(true_positives+false_positives):.1%}")
```

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Out of 100,000 people, 100 are sick and 99 of them test positive. 99,900 are healthy and 4,995 of them test positive. So of 5,094 positive tests only 99 are sick, about 1.9 percent."><title>Out of 100,000 people, 100 are sick and 99 of them test positive. 99,900 are healthy and 4,995 of them test positive. So of 5,094 positive tests only 99 are sick, about 1.9 percent.</title><desc>The rare sick group gives 99 true alarms; the huge healthy group gives 4,995 false ones, so a positive test means sick only about 2% of the time.</desc>
<defs><marker id="b0204b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="16" width="140" height="34" rx="5"/>
<text class="s" x="240" y="37.2" text-anchor="middle">100,000 people</text>
<path class="ln" d="M210,50 L120,78" marker-end="url(#b0204b)"/>
<path class="ln" d="M270,50 L360,78" marker-end="url(#b0204b)"/>
<text class="s m" x="150" y="64" text-anchor="end">0.1%</text>
<text class="s m" x="330" y="64">99.9%</text>
<rect class="bxa" x="50" y="80" width="140" height="34" rx="5"/>
<text class="s" x="120" y="101.2" text-anchor="middle">100 sick</text>
<rect class="bx" x="290" y="80" width="140" height="34" rx="5"/>
<text class="s" x="360" y="101.2" text-anchor="middle">99,900 healthy</text>
<path class="ln" d="M100,114 L66,142" marker-end="url(#b0204b)"/>
<path class="ln" d="M140,114 L174,142" marker-end="url(#b0204b)"/>
<path class="ln" d="M340,114 L306,142" marker-end="url(#b0204b)"/>
<path class="ln" d="M380,114 L414,142" marker-end="url(#b0204b)"/>
<text class="s m" x="70" y="130" text-anchor="end">99%</text>
<text class="s m" x="352" y="130" text-anchor="end">5%</text>
<rect class="bxo" x="14" y="144" width="100" height="34" rx="5"/>
<text class="s" x="64" y="165.2" text-anchor="middle">99 +</text>
<rect class="bx" x="126" y="144" width="100" height="34" rx="5"/>
<text class="s m" x="176" y="165.2" text-anchor="middle">1 −</text>
<rect class="bxw" x="254" y="144" width="100" height="34" rx="5"/>
<text class="s" x="304" y="165.2" text-anchor="middle">4,995 +</text>
<rect class="bx" x="366" y="144" width="100" height="34" rx="5"/>
<text class="s m" x="416" y="165.2" text-anchor="middle">94,905 −</text>
<line class="gr" x1="20" y1="198" x2="460" y2="198"/>
<text class="s" x="20" y="222">all 5,094 positive tests:</text>
<rect class="bxo" x="20" y="234" width="9" height="30"/>
<rect class="bxw" x="29" y="234" width="431" height="30"/>
<text class="s wa" x="36" y="254">false alarms 4,995</text>
<text class="s ok" x="20" y="282">truly sick: 99 (thin green part)</text>
<text class="mono ok" x="20" y="306">P(sick | +) = 99 / 5,094 ≈ 1.9%</text>
</svg>
<figcaption>The rare sick group gives 99 true alarms; the huge healthy group gives 4,995 false ones, so a positive test means sick only about 2% of the time.</figcaption>
</figure>

Intuition: disease is so rare that 5% false-positive rate on huge healthy population creates far more positive tests than 99% true-positive rate on tiny sick population. False alarms swamp real cases. **Base rate** matters enormously. Ignoring it is **base rate fallacy**.

Back to spam filter. If only 0.1% of emails are spam in some corporate inbox, even filter with 99% precision can generate mountain of false positives. That is why class imbalance wrecks naive accuracy metrics. Model predicting "not spam" always hits 99.9% accuracy. Precision and recall exist to fight this — Bayesian reasoning applied to classifier evaluation.

### The Law of Total Probability

Used this above without naming it. If events B₁, B₂, ..., Bₙ partition sample space — mutually exclusive and exhaustive — then for any event A:

P(A) = P(A|B₁)·P(B₁) + P(A|B₂)·P(B₂) + ... + P(A|Bₙ)·P(Bₙ)

We computed P(positive) by summing two cases: sick and healthy. That is law of total probability. In ML, it appears whenever you marginalize: P(y) = Σₓ P(y|x)·P(x). Sum out latent variable in EM, VAEs, mixture models? Same law.

## Random Variables — Turning Events into Numbers

Spam filter currently thinks in events: "this email is spam." But computation — optimization, differentiation, training — needs numbers. **Random variable** is bridge: function assigning number to each outcome. X = 1 if spam, X = 0 if not-spam. Now math works.

### Discrete vs. Continuous

**Discrete** random variables take countable values: number of spam emails in batch, number of heads in 10 coin flips. **Continuous** random variables take uncountably many values in interval: spam probability from logistic regression (any number in [0, 1]), or loss on one training example (any non-negative real number).

### PMF, PDF, CDF

Discrete random variable is described by **probability mass function** (PMF): P(X = x) for each value x. Values are non-negative and sum to one. Spam/not-spam variable has two-point PMF: P(X=1) = 0.45, P(X=0) = 0.55.

Continuous random variable is described by **probability density function** (PDF): f(x). Key point: PDF is *not* probability. It can be greater than 1. Probabilities come from integrating PDF over interval: P(a < X < b) = ∫f(x)dx from a to b. Probability of one exact value is zero for continuous variable. Weird. Necessary.

**Cumulative distribution function** (CDF) works for both types: F(x) = P(X ≤ x). Starts at 0, ends at 1, never decreases. CDF is underrated — tells what fraction lies below threshold, powers percentiles, enables inverse-CDF sampling.

### Joint, Marginal, and Conditional Distributions

With two random variables X and Y, **joint distribution** P(X, Y) describes every (x, y) pair. **Marginal** P(X) sums out Y: P(X=x) = Σ\_y P(X=x, Y=y). **Conditional** P(Y|X) gives Y's distribution for specific X.

This maps straight to ML's basic split. **Discriminative models** learn P(Y|X) — given features, predict label. Logistic regression, neural networks, SVMs. **Generative models** learn joint P(X, Y), so they model how data is generated. Naive Bayes, GANs, VAEs, diffusion models. Generative path lets you sample new data and detect outliers, but it requires modeling P(X) — whole input distribution — which is harder.

## The Distribution Toolkit

Every ML model either assumes distribution or implicitly defines one. Gaussian noise assumption gives MSE. Bernoulli assumption gives cross-entropy. Choosing distribution is modeling decision with real consequences. Knowing options separates hyperparameter tuner from model designer.

### Reference: Which Distribution When

| **Distribution** | **Type** | **Support** | **Use Case** | **ML Connection** |
|---|---|---|---|---|
| **Bernoulli** | Discrete | {0, 1} | Single yes/no outcome | Binary classifier output → cross-entropy loss |
| **Binomial** | Discrete | {0,...,n} | Count of successes in n trials | Correct predictions in a batch |
| **Categorical** | Discrete | {1,...,K} | One draw from K classes | Softmax output → categorical cross-entropy |
| **Multinomial** | Discrete | Count vectors | Counts across K categories | Bag-of-words document model |
| **Poisson** | Discrete | {0,1,2,...} | Event counts in fixed interval | Word counts, rate modeling |
| **Geometric** | Discrete | {1,2,3,...} | Trials until first success | Samples until rare event |
| **Gaussian** | Continuous | (-∞, ∞) | Measurements, sums of effects | Weight init, noise model, MSE loss |
| **Multivariate Gaussian** | Continuous | ℝᵈ | Correlated continuous data | GMMs, VAE latent space, GPs |
| **Beta** | Continuous | [0, 1] | Probability of a probability | Conjugate prior for Bernoulli/Binomial |
| **Dirichlet** | Continuous | Simplex | Distribution over distributions | LDA topics, prior for Categorical |
| **Exponential** | Continuous | [0, ∞) | Time between events | Survival analysis |
| **Gamma** | Continuous | (0, ∞) | Positive quantities | Prior for Poisson rate, precision |
| **Student-t** | Continuous | (-∞, ∞) | Gaussian with heavier tails | Robust regression, small-sample testing |
| **Chi-squared** | Continuous | [0, ∞) | Sum of squared Gaussians | Goodness-of-fit, feature selection |
| **Uniform** | Continuous | [a, b] | All values equally likely | Uninformative prior, random init |

### The Gaussian — Why It's Everywhere

**Gaussian (normal) distribution** is parameterized by mean μ and variance σ²: f(x) = (1/√(2πσ²)) · exp(-(x-μ)²/(2σ²)). Symmetric. Bell-shaped. Everywhere. Not coincidence — Central Limit Theorem says sums of many independent effects converge to Gaussian no matter original distribution.

ML uses Gaussians constantly. Neural network weights often start from N(0, σ²) with carefully chosen σ (He initialization uses σ² = 2/n\_in). Assume Gaussian noise on regression targets, you get MSE loss — not design taste, mathematical derivation we see in MLE section. VAEs force latent space Gaussian so sampling stays smooth. Batch normalization pushes activations toward N(0, 1). Gaussian processes place Gaussian prior over whole functions.

**68-95-99.7 rule**: ~68% within 1σ of mean, ~95% within 2σ, ~99.7% within 3σ. Quick outlier check: beyond 3σ is suspicious. Beyond 5σ is almost certainly bad data or different distribution.

### The Multivariate Gaussian and Mahalanobis Distance

In d dimensions, **multivariate Gaussian** is parameterized by mean vector μ and covariance matrix Σ (d×d, symmetric positive definite). PDF: f(x) = (1/√((2π)ᵈ·det(Σ))) · exp(-½(x-μ)ᵀΣ⁻¹(x-μ)).

Σ controls probability-cloud shape. Diagonal → dimensions uncorrelated, cloud axis-aligned. Off-diagonal entries → correlations, cloud tilts. Eigenvectors of Σ are principal axes; eigenvalues are variance along each axis. That is what PCA computes: eigenvectors of sample covariance matrix, then project data onto max-variance directions.

Exponent (x-μ)ᵀΣ⁻¹(x-μ) is **Mahalanobis distance** — distance metric accounting for correlations and different scales. Euclidean distance treats all dimensions same. Mahalanobis stretches and rotates space until Gaussian becomes sphere, then measures Euclidean distance there. Right metric for outlier detection in correlated data.

### The Beta Distribution — Modeling Probabilities

**Beta distribution** Beta(α, β) lives on [0, 1]. Perfect for modeling probability itself. Probability that spam filter's true accuracy is 0.85? That question needs distribution on [0, 1]. Beta is tool.

Shape depends on α and β. α = β = 1 gives uniform — total ignorance. α > 1 and β > 1 gives bell shape. Think α as pseudo-counts of successes, β as pseudo-counts of failures. Beta(10, 2) says "seen something like 10 successes and 2 failures" — peak near 0.83.

Beautiful part: Beta is **conjugate prior** for Bernoulli and Binomial likelihoods. Start with Beta(α, β), observe k successes in n trials, posterior is Beta(α+k, β+n-k). No integrals. No MCMC. Add counts. Done. We use this for spam filter soon.

### The Dirichlet — Multivariate Beta

**Dirichlet distribution** Dir(α₁,...,αK) generalizes Beta to K dimensions. It produces vectors on probability simplex — non-negative, sum to one. It is conjugate prior for Categorical and Multinomial likelihoods. All αk > 1 favors uniform-ish distributions. All αk < 1 favors sparse distributions. In Latent Dirichlet Allocation (LDA), Dirichlet prior over topic-word distributions literally gives model its name.

### Bernoulli, Binomial, Categorical, Poisson — and Your Loss Functions

Back to spam filter. Each email is Bernoulli trial: spam (1) with probability p, not-spam (0) with probability 1-p. **Bernoulli distribution** is simplest: P(X=x) = pˣ(1-p)¹⁻ˣ for x ∈ {0, 1}.

Now good part. Take negative log: -[y·log(p) + (1-y)·log(1-p)]. Familiar? That is **binary cross-entropy loss**. Loss used in every binary classifier is negative log-likelihood of Bernoulli. Not invented. Derived. MLE section makes derivation explicit.

**Categorical distribution** generalizes Bernoulli to K classes. Softmax output of neural network defines Categorical, and its negative log-likelihood is **categorical cross-entropy loss**. **Binomial** counts successes in n Bernoulli trials. **Poisson** models event counts at constant rate and shows up in NLP word-count models.

### The Rest of the Family

**Exponential** models time between events — memoryless, used in survival analysis. **Gamma** generalizes it and serves as conjugate prior for Poisson rate. **Chi-squared** is Gamma special case — sum of squared standard normals — behind goodness-of-fit tests. **Student-t** looks like Gaussian with heavier tails; it approaches Gaussian as degrees of freedom grow and is standard for small-sample hypothesis tests. **Uniform** is maximum-entropy when range is all you know.

### Code: Sampling and Inspecting Distributions

```python
import numpy as np
from scipy import stats

np.random.seed(42)
n_samples = 10_000

samples = {
    'Bernoulli (p=0.3)':      np.random.binomial(1, 0.3, n_samples),
    'Binomial (n=20, p=0.4)': np.random.binomial(20, 0.4, n_samples),
    'Poisson (λ=5)':          np.random.poisson(5, n_samples),
    'Gaussian (μ=0, σ=1)':    np.random.normal(0, 1, n_samples),
    'Beta (α=2, β=5)':        np.random.beta(2, 5, n_samples),
    'Exponential (λ=1.5)':    np.random.exponential(1/1.5, n_samples),
}

for name, data in samples.items():
    print(f"{name:30s}  mean={np.mean(data):.3f}  std={np.std(data):.3f}  "
          f"min={np.min(data):.3f}  max={np.max(data):.3f}")
```

## Expectation, Variance, and Friends

### Expected Value

**Expected value** E[X] is weighted average of all possible values, weighted by probabilities. Discrete: E[X] = Σ x·P(X=x). Continuous: E[X] = ∫ x·f(x) dx. Think center of mass of distribution.

**Linearity of expectation** is one of probability's strongest tools: E[aX + bY] = a·E[X] + b·E[Y]. Holds *always*, even if X and Y are dependent. That is why expected mini-batch loss equals average of individual expected losses. No independence assumption needed.

### Variance and Standard Deviation

**Variance** measures spread: Var(X) = E[(X - E[X])²] = E[X²] - (E[X])². **Standard deviation** σ = √Var(X) lives in same units as X. Key properties: Var(aX + b) = a²·Var(X) — scaling squares, shifts disappear. For independent variables: Var(X + Y) = Var(X) + Var(Y). That is why averaging n independent samples cuts variance by factor n — variance of sample mean is σ²/n.

### Covariance, Correlation, and the Covariance Matrix

**Covariance** measures how two variables move together: Cov(X, Y) = E[(X-E[X])(Y-E[Y])] = E[XY] - E[X]·E[Y]. Positive: rise together. Negative: one rises, other falls. Zero: no *linear* relationship — nonlinear dependence can still exist.

**Correlation** normalizes to [-1, 1]: ρ(X,Y) = Cov(X,Y)/(σ\_X·σ\_Y). Scale-invariant measure of linear association.

For random vector X = [X₁,...,Xd], **covariance matrix** Σ has entry (i,j) = Cov(Xᵢ, Xⱼ). Symmetric. Positive semi-definite. Diagonal entries are variances. PCA decomposes this matrix: eigenvectors give principal components, eigenvalues give variance explained. When you whiten data by multiplying by Σ^(-½), dimensions become uncorrelated with unit variance — common preprocessing that helps optimization converge faster.

## The Two Theorems That Make ML Work

### Law of Large Numbers → Monte Carlo

**Law of Large Numbers** says sample mean converges to true mean as n grows. Take n i.i.d. samples from any distribution with mean μ. As n → ∞, average (1/n)·Σ Xᵢ → μ with probability 1.

This justifies using averages as estimators. Also why more training data helps: empirical risk (average training loss) converges to true risk (expected loss on data distribution). It is also foundation of **Monte Carlo methods** — if integral is intractable, sample and average. MCMC, importance sampling, every simulation-based method in ML stands on this.

### Central Limit Theorem → Why SGD Works

**Central Limit Theorem (CLT)** goes deeper. Take n i.i.d. samples from *any* distribution with mean μ and finite variance σ². Distribution of sample mean is approximately Gaussian with mean μ and variance σ²/n, no matter original distribution. As n grows, approximation tightens.

CLT explains why Gaussians appear everywhere — heights, measurement errors, test scores are sums of many small independent effects. ML consequence is direct: gradients in mini-batch SGD are averages over `batch_size` samples. By CLT, stochastic gradient is approximately Gaussian around true gradient. Noise variance drops as 1/`batch_size`. Double batch size, halve gradient-noise variance. Returns diminish. Some noise even helps escape sharp minima.

```python
import numpy as np

# CLT in action: averages of wildly non-Gaussian data become Gaussian
np.random.seed(42)
n_experiments = 10_000

# Source: heavily skewed Exponential (definitely not Gaussian)
lam = 2.0
true_mean = 1 / lam   # 0.5
true_var = 1 / lam**2  # 0.25

for batch_size in [1, 5, 30, 100]:
    means = np.array([
        np.mean(np.random.exponential(1/lam, batch_size))
        for _ in range(n_experiments)
    ])
    clt_predicted_std = np.sqrt(true_var / batch_size)
    print(f"batch_size={batch_size:3d}  "
          f"mean={np.mean(means):.4f} (true={true_mean:.4f})  "
          f"std={np.std(means):.4f} (CLT={clt_predicted_std:.4f})")
    # As batch_size grows, std shrinks and distribution becomes more Gaussian
```

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Density of the mean of batch_size samples from an exponential with mean 0.5. Batch 1 is skewed with its peak at 0. Batch 5, 30 and 100 become narrow bell curves centred on 0.5 with std 0.224, 0.091 and 0.05."><title>Density of the mean of batch_size samples from an exponential with mean 0.5. Batch 1 is skewed with its peak at 0. Batch 5, 30 and 100 become narrow bell curves centred on 0.5 with std 0.224, 0.091 and 0.05.</title><desc>Averages of skewed data turn into a bell centred on the true mean, and the bell narrows as std = 0.5 / √batch_size.</desc>
<path class="ln" d="M50,30 V240 H440"/>
<text class="s m" x="50" y="258" text-anchor="middle">0</text>
<text class="s m" x="176.667" y="258" text-anchor="middle">0.5</text>
<text class="s m" x="303.333" y="258" text-anchor="middle">1</text>
<text class="s m" x="430" y="258" text-anchor="middle">1.5</text>
<text class="s m" x="176.667" y="278" text-anchor="middle">mean of the batch</text>
<path class="gr dash" d="M176.7,40 V240"/>
<text class="s m" x="180.667" y="34">true mean 0.5</text>
<polyline class="lw" fill="none" points="51.3,193.4 52.5,193.9 53.8,194.3 55.1,194.8 56.3,195.2 57.6,195.7 58.9,196.1 60.1,196.6 61.4,197.0 62.7,197.4 63.9,197.8 65.2,198.3 66.5,198.7 67.7,199.1 69.0,199.5 70.3,199.9 71.5,200.3 72.8,200.7 74.1,201.1 75.3,201.5 76.6,201.9 77.9,202.2 79.1,202.6 80.4,203.0 81.7,203.4 82.9,203.7 84.2,204.1 85.5,204.4 86.7,204.8 88.0,205.1 89.3,205.5 90.5,205.8 91.8,206.2 93.1,206.5 94.3,206.8 95.6,207.2 96.9,207.5 98.1,207.8 99.4,208.1 100.7,208.5 101.9,208.8 103.2,209.1 104.5,209.4 105.7,209.7 107.0,210.0 108.3,210.3 109.5,210.6 110.8,210.9 112.1,211.2 113.3,211.5 114.6,211.7 115.9,212.0 117.1,212.3 118.4,212.6 119.7,212.8 120.9,213.1 122.2,213.4 123.5,213.7 124.7,213.9 126.0,214.2 127.3,214.4 128.5,214.7 129.8,214.9 131.1,215.2 132.3,215.4 133.6,215.7 134.9,215.9 136.1,216.2 137.4,216.4 138.7,216.6 139.9,216.9 141.2,217.1 142.5,217.3 143.7,217.5 145.0,217.8 146.3,218.0 147.5,218.2 148.8,218.4 150.1,218.6 151.3,218.9 152.6,219.1 153.9,219.3 155.1,219.5 156.4,219.7 157.7,219.9 158.9,220.1 160.2,220.3 161.5,220.5 162.7,220.7 164.0,220.9 165.3,221.1 166.5,221.2 167.8,221.4 169.1,221.6 170.3,221.8 171.6,222.0 172.9,222.2 174.1,222.3 175.4,222.5 176.7,222.7 177.9,222.9 179.2,223.0 180.5,223.2 181.7,223.4 183.0,223.5 184.3,223.7 185.5,223.9 186.8,224.0 188.1,224.2 189.3,224.3 190.6,224.5 191.9,224.6 193.1,224.8 194.4,224.9 195.7,225.1 196.9,225.2 198.2,225.4 199.5,225.5 200.7,225.7 202.0,225.8 203.3,226.0 204.5,226.1 205.8,226.2 207.1,226.4 208.3,226.5 209.6,226.7 210.9,226.8 212.1,226.9 213.4,227.0 214.7,227.2 215.9,227.3 217.2,227.4 218.5,227.6 219.7,227.7 221.0,227.8 222.3,227.9 223.5,228.0 224.8,228.2 226.1,228.3 227.3,228.4 228.6,228.5 229.9,228.6 231.1,228.7 232.4,228.9 233.7,229.0 234.9,229.1 236.2,229.2 237.5,229.3 238.7,229.4 240.0,229.5 241.3,229.6 242.5,229.7 243.8,229.8 245.1,229.9 246.3,230.0 247.6,230.1 248.9,230.2 250.1,230.3 251.4,230.4 252.7,230.5 253.9,230.6 255.2,230.7 256.5,230.8 257.7,230.9 259.0,231.0 260.3,231.1 261.5,231.1 262.8,231.2 264.1,231.3 265.3,231.4 266.6,231.5 267.9,231.6 269.1,231.7 270.4,231.7 271.7,231.8 272.9,231.9 274.2,232.0 275.5,232.1 276.7,232.1 278.0,232.2 279.3,232.3 280.5,232.4 281.8,232.5 283.1,232.5 284.3,232.6 285.6,232.7 286.9,232.7 288.1,232.8 289.4,232.9 290.7,233.0 291.9,233.0 293.2,233.1 294.5,233.2 295.7,233.2 297.0,233.3 298.3,233.4 299.5,233.4 300.8,233.5 302.1,233.6 303.3,233.6 304.6,233.7 305.9,233.8 307.1,233.8 308.4,233.9 309.7,233.9 310.9,234.0 312.2,234.1 313.5,234.1 314.7,234.2 316.0,234.2 317.3,234.3 318.5,234.4 319.8,234.4 321.1,234.5 322.3,234.5 323.6,234.6 324.9,234.6 326.1,234.7 327.4,234.7 328.7,234.8 329.9,234.8 331.2,234.9 332.5,234.9 333.7,235.0 335.0,235.0 336.3,235.1 337.5,235.1 338.8,235.2 340.1,235.2 341.3,235.3 342.6,235.3 343.9,235.4 345.1,235.4 346.4,235.5 347.7,235.5 348.9,235.6 350.2,235.6 351.5,235.6 352.7,235.7 354.0,235.7 355.3,235.8 356.5,235.8 357.8,235.9 359.1,235.9 360.3,235.9 361.6,236.0 362.9,236.0 364.1,236.1 365.4,236.1 366.7,236.1 367.9,236.2 369.2,236.2 370.5,236.3 371.7,236.3 373.0,236.3 374.3,236.4 375.5,236.4 376.8,236.4 378.1,236.5 379.3,236.5 380.6,236.5 381.9,236.6 383.1,236.6 384.4,236.6 385.7,236.7 386.9,236.7 388.2,236.7 389.5,236.8 390.7,236.8 392.0,236.8 393.3,236.9 394.5,236.9 395.8,236.9 397.1,237.0 398.3,237.0 399.6,237.0 400.9,237.1 402.1,237.1 403.4,237.1 404.7,237.1 405.9,237.2 407.2,237.2 408.5,237.2 409.7,237.3 411.0,237.3 412.3,237.3 413.5,237.3 414.8,237.4 416.1,237.4 417.3,237.4 418.6,237.4 419.9,237.5 421.1,237.5 422.4,237.5 423.7,237.5 424.9,237.6 426.2,237.6 427.5,237.6 428.7,237.6 430.0,237.7"/>
<polyline class="ln" fill="none" points="51.3,240.0 52.5,240.0 53.8,240.0 55.1,240.0 56.3,240.0 57.6,239.9 58.9,239.9 60.1,239.8 61.4,239.7 62.7,239.6 63.9,239.5 65.2,239.3 66.5,239.1 67.7,238.8 69.0,238.5 70.3,238.2 71.5,237.8 72.8,237.4 74.1,236.9 75.3,236.4 76.6,235.8 77.9,235.2 79.1,234.6 80.4,233.9 81.7,233.1 82.9,232.4 84.2,231.6 85.5,230.7 86.7,229.8 88.0,228.9 89.3,228.0 90.5,227.0 91.8,226.0 93.1,225.0 94.3,224.0 95.6,223.0 96.9,221.9 98.1,220.9 99.4,219.8 100.7,218.8 101.9,217.7 103.2,216.7 104.5,215.6 105.7,214.6 107.0,213.5 108.3,212.5 109.5,211.5 110.8,210.5 112.1,209.5 113.3,208.6 114.6,207.6 115.9,206.7 117.1,205.8 118.4,205.0 119.7,204.2 120.9,203.4 122.2,202.6 123.5,201.8 124.7,201.1 126.0,200.5 127.3,199.8 128.5,199.2 129.8,198.6 131.1,198.1 132.3,197.6 133.6,197.1 134.9,196.7 136.1,196.3 137.4,195.9 138.7,195.6 139.9,195.3 141.2,195.0 142.5,194.8 143.7,194.6 145.0,194.4 146.3,194.3 147.5,194.2 148.8,194.1 150.1,194.0 151.3,194.0 152.6,194.0 153.9,194.1 155.1,194.2 156.4,194.3 157.7,194.4 158.9,194.5 160.2,194.7 161.5,194.9 162.7,195.1 164.0,195.3 165.3,195.6 166.5,195.9 167.8,196.2 169.1,196.5 170.3,196.8 171.6,197.2 172.9,197.5 174.1,197.9 175.4,198.3 176.7,198.7 177.9,199.1 179.2,199.6 180.5,200.0 181.7,200.5 183.0,200.9 184.3,201.4 185.5,201.9 186.8,202.3 188.1,202.8 189.3,203.3 190.6,203.8 191.9,204.3 193.1,204.9 194.4,205.4 195.7,205.9 196.9,206.4 198.2,206.9 199.5,207.5 200.7,208.0 202.0,208.5 203.3,209.0 204.5,209.6 205.8,210.1 207.1,210.6 208.3,211.1 209.6,211.6 210.9,212.2 212.1,212.7 213.4,213.2 214.7,213.7 215.9,214.2 217.2,214.7 218.5,215.2 219.7,215.7 221.0,216.2 222.3,216.7 223.5,217.1 224.8,217.6 226.1,218.1 227.3,218.5 228.6,219.0 229.9,219.4 231.1,219.9 232.4,220.3 233.7,220.8 234.9,221.2 236.2,221.6 237.5,222.0 238.7,222.4 240.0,222.8 241.3,223.2 242.5,223.6 243.8,224.0 245.1,224.4 246.3,224.8 247.6,225.1 248.9,225.5 250.1,225.8 251.4,226.2 252.7,226.5 253.9,226.9 255.2,227.2 256.5,227.5 257.7,227.8 259.0,228.1 260.3,228.4 261.5,228.7 262.8,229.0 264.1,229.3 265.3,229.6 266.6,229.9 267.9,230.1 269.1,230.4 270.4,230.6 271.7,230.9 272.9,231.1 274.2,231.4 275.5,231.6 276.7,231.8 278.0,232.1 279.3,232.3 280.5,232.5 281.8,232.7 283.1,232.9 284.3,233.1 285.6,233.3 286.9,233.5 288.1,233.7 289.4,233.8 290.7,234.0 291.9,234.2 293.2,234.4 294.5,234.5 295.7,234.7 297.0,234.8 298.3,235.0 299.5,235.1 300.8,235.3 302.1,235.4 303.3,235.5 304.6,235.7 305.9,235.8 307.1,235.9 308.4,236.1 309.7,236.2 310.9,236.3 312.2,236.4 313.5,236.5 314.7,236.6 316.0,236.7 317.3,236.8 318.5,236.9 319.8,237.0 321.1,237.1 322.3,237.2 323.6,237.3 324.9,237.4 326.1,237.4 327.4,237.5 328.7,237.6 329.9,237.7 331.2,237.8 332.5,237.8 333.7,237.9 335.0,238.0 336.3,238.0 337.5,238.1 338.8,238.1 340.1,238.2 341.3,238.3 342.6,238.3 343.9,238.4 345.1,238.4 346.4,238.5 347.7,238.5 348.9,238.6 350.2,238.6 351.5,238.7 352.7,238.7 354.0,238.8 355.3,238.8 356.5,238.8 357.8,238.9 359.1,238.9 360.3,238.9 361.6,239.0 362.9,239.0 364.1,239.0 365.4,239.1 366.7,239.1 367.9,239.1 369.2,239.2 370.5,239.2 371.7,239.2 373.0,239.2 374.3,239.3 375.5,239.3 376.8,239.3 378.1,239.3 379.3,239.4 380.6,239.4 381.9,239.4 383.1,239.4 384.4,239.4 385.7,239.5 386.9,239.5 388.2,239.5 389.5,239.5 390.7,239.5 392.0,239.6 393.3,239.6 394.5,239.6 395.8,239.6 397.1,239.6 398.3,239.6 399.6,239.6 400.9,239.7 402.1,239.7 403.4,239.7 404.7,239.7 405.9,239.7 407.2,239.7 408.5,239.7 409.7,239.7 411.0,239.7 412.3,239.7 413.5,239.8 414.8,239.8 416.1,239.8 417.3,239.8 418.6,239.8 419.9,239.8 421.1,239.8 422.4,239.8 423.7,239.8 424.9,239.8 426.2,239.8 427.5,239.8 428.7,239.8 430.0,239.8"/>
<polyline class="la" fill="none" points="51.3,240.0 52.5,240.0 53.8,240.0 55.1,240.0 56.3,240.0 57.6,240.0 58.9,240.0 60.1,240.0 61.4,240.0 62.7,240.0 63.9,240.0 65.2,240.0 66.5,240.0 67.7,240.0 69.0,240.0 70.3,240.0 71.5,240.0 72.8,240.0 74.1,240.0 75.3,240.0 76.6,240.0 77.9,240.0 79.1,240.0 80.4,240.0 81.7,240.0 82.9,240.0 84.2,240.0 85.5,240.0 86.7,240.0 88.0,240.0 89.3,240.0 90.5,240.0 91.8,240.0 93.1,240.0 94.3,240.0 95.6,240.0 96.9,240.0 98.1,240.0 99.4,240.0 100.7,240.0 101.9,240.0 103.2,240.0 104.5,239.9 105.7,239.9 107.0,239.9 108.3,239.8 109.5,239.7 110.8,239.7 112.1,239.5 113.3,239.4 114.6,239.2 115.9,238.9 117.1,238.6 118.4,238.2 119.7,237.8 120.9,237.2 122.2,236.6 123.5,235.8 124.7,234.9 126.0,233.9 127.3,232.6 128.5,231.3 129.8,229.7 131.1,228.0 132.3,226.0 133.6,223.9 134.9,221.5 136.1,219.0 137.4,216.2 138.7,213.2 139.9,210.1 141.2,206.8 142.5,203.3 143.7,199.6 145.0,195.9 146.3,192.0 147.5,188.0 148.8,184.0 150.1,180.0 151.3,176.0 152.6,172.0 153.9,168.1 155.1,164.3 156.4,160.6 157.7,157.1 158.9,153.8 160.2,150.7 161.5,147.9 162.7,145.3 164.0,143.0 165.3,141.0 166.5,139.3 167.8,137.9 169.1,136.9 170.3,136.2 171.6,135.8 172.9,135.7 174.1,136.0 175.4,136.6 176.7,137.5 177.9,138.6 179.2,140.1 180.5,141.8 181.7,143.7 183.0,145.8 184.3,148.2 185.5,150.7 186.8,153.3 188.1,156.1 189.3,159.0 190.6,162.0 191.9,165.1 193.1,168.1 194.4,171.3 195.7,174.4 196.9,177.5 198.2,180.7 199.5,183.7 200.7,186.8 202.0,189.7 203.3,192.6 204.5,195.4 205.8,198.2 207.1,200.8 208.3,203.3 209.6,205.8 210.9,208.1 212.1,210.4 213.4,212.5 214.7,214.5 215.9,216.4 217.2,218.2 218.5,219.9 219.7,221.5 221.0,223.0 222.3,224.4 223.5,225.7 224.8,226.9 226.1,228.1 227.3,229.1 228.6,230.1 229.9,231.0 231.1,231.8 232.4,232.6 233.7,233.3 234.9,233.9 236.2,234.5 237.5,235.0 238.7,235.5 240.0,236.0 241.3,236.4 242.5,236.8 243.8,237.1 245.1,237.4 246.3,237.7 247.6,237.9 248.9,238.2 250.1,238.4 251.4,238.5 252.7,238.7 253.9,238.8 255.2,239.0 256.5,239.1 257.7,239.2 259.0,239.3 260.3,239.4 261.5,239.4 262.8,239.5 264.1,239.6 265.3,239.6 266.6,239.7 267.9,239.7 269.1,239.7 270.4,239.8 271.7,239.8 272.9,239.8 274.2,239.9 275.5,239.9 276.7,239.9 278.0,239.9 279.3,239.9 280.5,239.9 281.8,239.9 283.1,239.9 284.3,240.0 285.6,240.0 286.9,240.0 288.1,240.0 289.4,240.0 290.7,240.0 291.9,240.0 293.2,240.0 294.5,240.0 295.7,240.0 297.0,240.0 298.3,240.0 299.5,240.0 300.8,240.0 302.1,240.0 303.3,240.0 304.6,240.0 305.9,240.0 307.1,240.0 308.4,240.0 309.7,240.0 310.9,240.0 312.2,240.0 313.5,240.0 314.7,240.0 316.0,240.0 317.3,240.0 318.5,240.0 319.8,240.0 321.1,240.0 322.3,240.0 323.6,240.0 324.9,240.0 326.1,240.0 327.4,240.0 328.7,240.0 329.9,240.0 331.2,240.0 332.5,240.0 333.7,240.0 335.0,240.0 336.3,240.0 337.5,240.0 338.8,240.0 340.1,240.0 341.3,240.0 342.6,240.0 343.9,240.0 345.1,240.0 346.4,240.0 347.7,240.0 348.9,240.0 350.2,240.0 351.5,240.0 352.7,240.0 354.0,240.0 355.3,240.0 356.5,240.0 357.8,240.0 359.1,240.0 360.3,240.0 361.6,240.0 362.9,240.0 364.1,240.0 365.4,240.0 366.7,240.0 367.9,240.0 369.2,240.0 370.5,240.0 371.7,240.0 373.0,240.0 374.3,240.0 375.5,240.0 376.8,240.0 378.1,240.0 379.3,240.0 380.6,240.0 381.9,240.0 383.1,240.0 384.4,240.0 385.7,240.0 386.9,240.0 388.2,240.0 389.5,240.0 390.7,240.0 392.0,240.0 393.3,240.0 394.5,240.0 395.8,240.0 397.1,240.0 398.3,240.0 399.6,240.0 400.9,240.0 402.1,240.0 403.4,240.0 404.7,240.0 405.9,240.0 407.2,240.0 408.5,240.0 409.7,240.0 411.0,240.0 412.3,240.0 413.5,240.0 414.8,240.0 416.1,240.0 417.3,240.0 418.6,240.0 419.9,240.0 421.1,240.0 422.4,240.0 423.7,240.0 424.9,240.0 426.2,240.0 427.5,240.0 428.7,240.0 430.0,240.0"/>
<polyline class="lo" fill="none" points="51.3,240.0 52.5,240.0 53.8,240.0 55.1,240.0 56.3,240.0 57.6,240.0 58.9,240.0 60.1,240.0 61.4,240.0 62.7,240.0 63.9,240.0 65.2,240.0 66.5,240.0 67.7,240.0 69.0,240.0 70.3,240.0 71.5,240.0 72.8,240.0 74.1,240.0 75.3,240.0 76.6,240.0 77.9,240.0 79.1,240.0 80.4,240.0 81.7,240.0 82.9,240.0 84.2,240.0 85.5,240.0 86.7,240.0 88.0,240.0 89.3,240.0 90.5,240.0 91.8,240.0 93.1,240.0 94.3,240.0 95.6,240.0 96.9,240.0 98.1,240.0 99.4,240.0 100.7,240.0 101.9,240.0 103.2,240.0 104.5,240.0 105.7,240.0 107.0,240.0 108.3,240.0 109.5,240.0 110.8,240.0 112.1,240.0 113.3,240.0 114.6,240.0 115.9,240.0 117.1,240.0 118.4,240.0 119.7,240.0 120.9,240.0 122.2,240.0 123.5,240.0 124.7,240.0 126.0,240.0 127.3,240.0 128.5,240.0 129.8,240.0 131.1,239.9 132.3,239.9 133.6,239.9 134.9,239.8 136.1,239.6 137.4,239.4 138.7,239.1 139.9,238.6 141.2,238.0 142.5,237.1 143.7,235.8 145.0,234.2 146.3,232.1 147.5,229.4 148.8,226.0 150.1,221.9 151.3,216.8 152.6,210.8 153.9,203.9 155.1,195.9 156.4,186.8 157.7,176.9 158.9,166.1 160.2,154.6 161.5,142.6 162.7,130.3 164.0,118.1 165.3,106.1 166.5,94.6 167.8,84.0 169.1,74.6 170.3,66.5 171.6,60.0 172.9,55.3 174.1,52.4 175.4,51.5 176.7,52.4 177.9,55.2 179.2,59.7 180.5,65.7 181.7,73.2 183.0,81.7 184.3,91.2 185.5,101.3 186.8,111.8 188.1,122.6 189.3,133.3 190.6,143.9 191.9,154.1 193.1,163.8 194.4,172.9 195.7,181.4 196.9,189.2 198.2,196.3 199.5,202.7 200.7,208.3 202.0,213.3 203.3,217.7 204.5,221.5 205.8,224.7 207.1,227.4 208.3,229.8 209.6,231.7 210.9,233.3 212.1,234.7 213.4,235.8 214.7,236.7 215.9,237.4 217.2,237.9 218.5,238.4 219.7,238.8 221.0,239.1 222.3,239.3 223.5,239.5 224.8,239.6 226.1,239.7 227.3,239.8 228.6,239.8 229.9,239.9 231.1,239.9 232.4,239.9 233.7,239.9 234.9,240.0 236.2,240.0 237.5,240.0 238.7,240.0 240.0,240.0 241.3,240.0 242.5,240.0 243.8,240.0 245.1,240.0 246.3,240.0 247.6,240.0 248.9,240.0 250.1,240.0 251.4,240.0 252.7,240.0 253.9,240.0 255.2,240.0 256.5,240.0 257.7,240.0 259.0,240.0 260.3,240.0 261.5,240.0 262.8,240.0 264.1,240.0 265.3,240.0 266.6,240.0 267.9,240.0 269.1,240.0 270.4,240.0 271.7,240.0 272.9,240.0 274.2,240.0 275.5,240.0 276.7,240.0 278.0,240.0 279.3,240.0 280.5,240.0 281.8,240.0 283.1,240.0 284.3,240.0 285.6,240.0 286.9,240.0 288.1,240.0 289.4,240.0 290.7,240.0 291.9,240.0 293.2,240.0 294.5,240.0 295.7,240.0 297.0,240.0 298.3,240.0 299.5,240.0 300.8,240.0 302.1,240.0 303.3,240.0 304.6,240.0 305.9,240.0 307.1,240.0 308.4,240.0 309.7,240.0 310.9,240.0 312.2,240.0 313.5,240.0 314.7,240.0 316.0,240.0 317.3,240.0 318.5,240.0 319.8,240.0 321.1,240.0 322.3,240.0 323.6,240.0 324.9,240.0 326.1,240.0 327.4,240.0 328.7,240.0 329.9,240.0 331.2,240.0 332.5,240.0 333.7,240.0 335.0,240.0 336.3,240.0 337.5,240.0 338.8,240.0 340.1,240.0 341.3,240.0 342.6,240.0 343.9,240.0 345.1,240.0 346.4,240.0 347.7,240.0 348.9,240.0 350.2,240.0 351.5,240.0 352.7,240.0 354.0,240.0 355.3,240.0 356.5,240.0 357.8,240.0 359.1,240.0 360.3,240.0 361.6,240.0 362.9,240.0 364.1,240.0 365.4,240.0 366.7,240.0 367.9,240.0 369.2,240.0 370.5,240.0 371.7,240.0 373.0,240.0 374.3,240.0 375.5,240.0 376.8,240.0 378.1,240.0 379.3,240.0 380.6,240.0 381.9,240.0 383.1,240.0 384.4,240.0 385.7,240.0 386.9,240.0 388.2,240.0 389.5,240.0 390.7,240.0 392.0,240.0 393.3,240.0 394.5,240.0 395.8,240.0 397.1,240.0 398.3,240.0 399.6,240.0 400.9,240.0 402.1,240.0 403.4,240.0 404.7,240.0 405.9,240.0 407.2,240.0 408.5,240.0 409.7,240.0 411.0,240.0 412.3,240.0 413.5,240.0 414.8,240.0 416.1,240.0 417.3,240.0 418.6,240.0 419.9,240.0 421.1,240.0 422.4,240.0 423.7,240.0 424.9,240.0 426.2,240.0 427.5,240.0 428.7,240.0 430.0,240.0"/>
<text class="s wa" x="63.6" y="186.941">batch 1</text>
<text class="s m" x="240" y="204.706">batch 5</text>
<text class="s ac" x="207.067" y="136.471">batch 30</text>
<text class="s ok" x="196.933" y="51.7647">batch 100</text>
<text class="s m" x="300" y="120">std (CLT):</text>
<text class="s mono wa" x="300" y="140">n=1</text>
<text class="s mono wa" x="360" y="140">0.5</text>
<text class="s mono m" x="300" y="158">n=5</text>
<text class="s mono m" x="360" y="158">0.224</text>
<text class="s mono ac" x="300" y="176">n=30</text>
<text class="s mono ac" x="360" y="176">0.091</text>
<text class="s mono ok" x="300" y="194">n=100</text>
<text class="s mono ok" x="360" y="194">0.05</text>
</svg>
<figcaption>Averages of skewed data turn into a bell centred on the true mean, and the bell narrows as std = 0.5 / √batch_size.</figcaption>
</figure>

## MLE and MAP — Where Loss Functions Come From

Section where everything connects. Every loss function you use has probabilistic derivation. Understand that derivation, and you can design right loss for new problem instead of guessing.

### Maximum Likelihood Estimation (MLE)

**MLE** asks: what parameter values make observed data most probable? Given data D = {x₁,...,xₙ} assumed i.i.d. from distribution with parameter θ, **likelihood** is L(θ) = P(D|θ) = Π P(xᵢ|θ). MLE finds θ\* = argmax L(θ).

Products of small numbers underflow, so we use **log-likelihood**: log L(θ) = Σ log P(xᵢ|θ). Products become sums. Maximizing log-likelihood is equivalent — log is monotonic — and numerically stable.

Now punchline. What happens when you write negative log-likelihood for specific distributional assumptions?

| **Assumption** | **Negative Log-Likelihood** | **You Get** |
|---|---|---|
| Gaussian noise on targets | Σ (yᵢ - ŷᵢ)² / (2σ²) + const | **Mean Squared Error** |
| Bernoulli output | -Σ [y·log(p) + (1-y)·log(1-p)] | **Binary Cross-Entropy** |
| Categorical output | -Σ log(p\_yᵢ) | **Categorical Cross-Entropy** |

MSE is not design taste — it appears when regression targets have Gaussian noise. Cross-entropy is not design taste — it appears when outputs are Bernoulli or Categorical. Every time you call `loss = nn.CrossEntropyLoss()`, you are doing MLE under Categorical assumption. Worth burning into memory.

See it concretely with spam filter. Each email has true label y ∈ {0,1}; model outputs spam probability p. Bernoulli log-likelihood for one email is y·log(p) + (1-y)·log(1-p). Sum over emails, negate, get binary cross-entropy. Minimizing it equals maximizing likelihood that model generated observed spam labels. That's where loss comes from.

### Code: MLE Estimation

```python
import numpy as np
np.random.seed(42)

# MLE for Gaussian: estimates converge as sample size grows
true_mu, true_sigma = 5.0, 2.0

for n in [10, 50, 200, 1000, 10000]:
    data = np.random.normal(true_mu, true_sigma, n)
    mu_mle = np.mean(data)                        # MLE for μ = sample mean
    sigma2_mle = np.mean((data - mu_mle)**2)      # MLE for σ² uses 1/n (biased)
    print(f"n={n:5d}  μ̂={mu_mle:.4f} (true={true_mu})  "
          f"σ̂²={sigma2_mle:.4f} (true={true_sigma**2:.1f})")

# Visualize: log-likelihood peaks at the sample mean
data = np.random.normal(true_mu, true_sigma, 100)

def gaussian_log_lik(mu, data, sigma=true_sigma):
    n = len(data)
    return -n/2 * np.log(2*np.pi*sigma**2) - np.sum((data-mu)**2)/(2*sigma**2)

mu_grid = np.linspace(2, 8, 200)
ll_values = [gaussian_log_lik(mu, data) for mu in mu_grid]
best_mu = mu_grid[np.argmax(ll_values)]
print(f"\nGrid search peak: μ={best_mu:.3f}, sample mean: {np.mean(data):.3f}")
# They match — the MLE for the Gaussian mean IS the sample mean
```

### MAP: Add a Prior, Get Regularization

**MAP** maximizes posterior instead of likelihood: θ\_MAP = argmax P(θ|D) = argmax [P(D|θ)·P(θ)]. Take log: argmax [log P(D|θ) + log P(θ)]. First term = log-likelihood — data fit. Second = log-prior — regularization.

Famous connections come from here:

| **Prior on Weights** | **Log-Prior Penalty** | **Regularization** |
|---|---|---|
| Gaussian: P(w) ∝ exp(-w²/(2σ²)) | -Σ wᵢ² / (2σ²) | **L2 (weight decay)** |
| Laplace: P(w) ∝ exp(-\|w\|/b) | -Σ \|wᵢ\| / b | **L1 (sparsity)** |

Gaussian prior says "weights are probably small" and penalizes large values quadratically — that is L2 regularization. Laplace prior penalizes linearly, pushing many weights to exactly zero — that is L1 regularization and why LASSO gives sparse solutions. Every time you add `weight_decay=0.01` to optimizer, you make Bayesian statement: "weights have Gaussian prior with this variance." Regularization strength λ is inversely proportional to prior variance σ².

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: Gaussian prior is a smooth bell; Laplace prior has a sharp peak at zero. Bottom: their negative logs are the penalties, w squared (L2) and absolute w (L1)."><title>Top: Gaussian prior is a smooth bell; Laplace prior has a sharp peak at zero. Bottom: their negative logs are the penalties, w squared (L2) and absolute w (L1).</title><desc>Take −log of the prior and you get the penalty: a smooth bell gives w² (L2), a sharp peak gives |w| (L1).</desc>
<defs><marker id="b0204f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">log posterior = log-likelihood + log-prior</text>
<text class="s m" x="135" y="40">data fit (loss)</text>
<text class="s m" x="258" y="40">regularizer</text>
<text class="h" x="125" y="68" text-anchor="middle">Gaussian prior</text>
<path class="ln" d="M30,160 H220"/>
<path class="bxa" d="M35.0,160 L35.0,159.2 L37.0,159.1 L39.0,158.9 L41.0,158.6 L43.0,158.3 L45.0,158.0 L47.0,157.6 L49.0,157.2 L51.0,156.7 L53.0,156.1 L55.0,155.4 L57.0,154.6 L59.0,153.8 L61.0,152.8 L63.0,151.7 L65.0,150.5 L67.0,149.2 L69.0,147.7 L71.0,146.1 L73.0,144.4 L75.0,142.5 L77.0,140.5 L79.0,138.4 L81.0,136.1 L83.0,133.7 L85.0,131.2 L87.0,128.6 L89.0,125.9 L91.0,123.2 L93.0,120.4 L95.0,117.5 L97.0,114.7 L99.0,111.9 L101.0,109.2 L103.0,106.5 L105.0,103.9 L107.0,101.5 L109.0,99.3 L111.0,97.2 L113.0,95.4 L115.0,93.8 L117.0,92.4 L119.0,91.4 L121.0,90.6 L123.0,90.2 L125.0,90.0 L127.0,90.2 L129.0,90.6 L131.0,91.4 L133.0,92.4 L135.0,93.8 L137.0,95.4 L139.0,97.2 L141.0,99.3 L143.0,101.5 L145.0,103.9 L147.0,106.5 L149.0,109.2 L151.0,111.9 L153.0,114.7 L155.0,117.5 L157.0,120.4 L159.0,123.2 L161.0,125.9 L163.0,128.6 L165.0,131.2 L167.0,133.7 L169.0,136.1 L171.0,138.4 L173.0,140.5 L175.0,142.5 L177.0,144.4 L179.0,146.1 L181.0,147.7 L183.0,149.2 L185.0,150.5 L187.0,151.7 L189.0,152.8 L191.0,153.8 L193.0,154.6 L195.0,155.4 L197.0,156.1 L199.0,156.7 L201.0,157.2 L203.0,157.6 L205.0,158.0 L207.0,158.3 L209.0,158.6 L211.0,158.9 L213.0,159.1 L215.0,159.2 L215.0,160 Z"/>
<polyline class="la" fill="none" points="35.0,159.2 37.0,159.1 39.0,158.9 41.0,158.6 43.0,158.3 45.0,158.0 47.0,157.6 49.0,157.2 51.0,156.7 53.0,156.1 55.0,155.4 57.0,154.6 59.0,153.8 61.0,152.8 63.0,151.7 65.0,150.5 67.0,149.2 69.0,147.7 71.0,146.1 73.0,144.4 75.0,142.5 77.0,140.5 79.0,138.4 81.0,136.1 83.0,133.7 85.0,131.2 87.0,128.6 89.0,125.9 91.0,123.2 93.0,120.4 95.0,117.5 97.0,114.7 99.0,111.9 101.0,109.2 103.0,106.5 105.0,103.9 107.0,101.5 109.0,99.3 111.0,97.2 113.0,95.4 115.0,93.8 117.0,92.4 119.0,91.4 121.0,90.6 123.0,90.2 125.0,90.0 127.0,90.2 129.0,90.6 131.0,91.4 133.0,92.4 135.0,93.8 137.0,95.4 139.0,97.2 141.0,99.3 143.0,101.5 145.0,103.9 147.0,106.5 149.0,109.2 151.0,111.9 153.0,114.7 155.0,117.5 157.0,120.4 159.0,123.2 161.0,125.9 163.0,128.6 165.0,131.2 167.0,133.7 169.0,136.1 171.0,138.4 173.0,140.5 175.0,142.5 177.0,144.4 179.0,146.1 181.0,147.7 183.0,149.2 185.0,150.5 187.0,151.7 189.0,152.8 191.0,153.8 193.0,154.6 195.0,155.4 197.0,156.1 199.0,156.7 201.0,157.2 203.0,157.6 205.0,158.0 207.0,158.3 209.0,158.6 211.0,158.9 213.0,159.1 215.0,159.2"/>
<text class="s m" x="223" y="176" text-anchor="end">w</text>
<path class="ln" d="M125,170 V196" marker-end="url(#b0204f)"/>
<text class="s m" x="133" y="188">−log</text>
<path class="ln" d="M30,270 H220"/>
<path class="gr" d="M125,274 V194"/>
<polyline class="lw" fill="none" points="35.0,198.0 37.0,201.2 39.0,204.3 41.0,207.3 43.0,210.2 45.0,213.1 47.0,215.9 49.0,218.7 51.0,221.3 53.0,223.9 55.0,226.4 57.0,228.9 59.0,231.3 61.0,233.6 63.0,235.8 65.0,238.0 67.0,240.1 69.0,242.1 71.0,244.1 73.0,246.0 75.0,247.8 77.0,249.5 79.0,251.2 81.0,252.8 83.0,254.3 85.0,255.8 87.0,257.2 89.0,258.5 91.0,259.7 93.0,260.9 95.0,262.0 97.0,263.0 99.0,264.0 101.0,264.9 103.0,265.7 105.0,266.4 107.0,267.1 109.0,267.7 111.0,268.3 113.0,268.7 115.0,269.1 117.0,269.4 119.0,269.7 121.0,269.9 123.0,270.0 125.0,270.0 127.0,270.0 129.0,269.9 131.0,269.7 133.0,269.4 135.0,269.1 137.0,268.7 139.0,268.3 141.0,267.7 143.0,267.1 145.0,266.4 147.0,265.7 149.0,264.9 151.0,264.0 153.0,263.0 155.0,262.0 157.0,260.9 159.0,259.7 161.0,258.5 163.0,257.2 165.0,255.8 167.0,254.3 169.0,252.8 171.0,251.2 173.0,249.5 175.0,247.8 177.0,246.0 179.0,244.1 181.0,242.1 183.0,240.1 185.0,238.0 187.0,235.8 189.0,233.6 191.0,231.3 193.0,228.9 195.0,226.4 197.0,223.9 199.0,221.3 201.0,218.7 203.0,215.9 205.0,213.1 207.0,210.2 209.0,207.3 211.0,204.3 213.0,201.2 215.0,198.0"/>
<text class="s wa" x="125" y="292" text-anchor="middle">penalty w² → L2</text>
<text class="h" x="355" y="68" text-anchor="middle">Laplace prior</text>
<path class="ln" d="M260,160 H450"/>
<path class="bxa" d="M265.0,160 L265.0,158.1 L267.0,157.9 L269.0,157.8 L271.0,157.6 L273.0,157.4 L275.0,157.1 L277.0,156.9 L279.0,156.7 L281.0,156.4 L283.0,156.1 L285.0,155.7 L287.0,155.4 L289.0,155.0 L291.0,154.6 L293.0,154.1 L295.0,153.6 L297.0,153.1 L299.0,152.5 L301.0,151.9 L303.0,151.3 L305.0,150.5 L307.0,149.7 L309.0,148.9 L311.0,148.0 L313.0,147.0 L315.0,145.9 L317.0,144.7 L319.0,143.4 L321.0,142.0 L323.0,140.5 L325.0,138.9 L327.0,137.2 L329.0,135.3 L331.0,133.2 L333.0,131.0 L335.0,128.5 L337.0,125.9 L339.0,123.1 L341.0,120.0 L343.0,116.7 L345.0,113.1 L347.0,109.2 L349.0,104.9 L351.0,100.3 L353.0,95.4 L355.0,90.0 L357.0,95.4 L359.0,100.3 L361.0,104.9 L363.0,109.2 L365.0,113.1 L367.0,116.7 L369.0,120.0 L371.0,123.1 L373.0,125.9 L375.0,128.5 L377.0,131.0 L379.0,133.2 L381.0,135.3 L383.0,137.2 L385.0,138.9 L387.0,140.5 L389.0,142.0 L391.0,143.4 L393.0,144.7 L395.0,145.9 L397.0,147.0 L399.0,148.0 L401.0,148.9 L403.0,149.7 L405.0,150.5 L407.0,151.3 L409.0,151.9 L411.0,152.5 L413.0,153.1 L415.0,153.6 L417.0,154.1 L419.0,154.6 L421.0,155.0 L423.0,155.4 L425.0,155.7 L427.0,156.1 L429.0,156.4 L431.0,156.7 L433.0,156.9 L435.0,157.1 L437.0,157.4 L439.0,157.6 L441.0,157.8 L443.0,157.9 L445.0,158.1 L445.0,160 Z"/>
<polyline class="la" fill="none" points="265.0,158.1 267.0,157.9 269.0,157.8 271.0,157.6 273.0,157.4 275.0,157.1 277.0,156.9 279.0,156.7 281.0,156.4 283.0,156.1 285.0,155.7 287.0,155.4 289.0,155.0 291.0,154.6 293.0,154.1 295.0,153.6 297.0,153.1 299.0,152.5 301.0,151.9 303.0,151.3 305.0,150.5 307.0,149.7 309.0,148.9 311.0,148.0 313.0,147.0 315.0,145.9 317.0,144.7 319.0,143.4 321.0,142.0 323.0,140.5 325.0,138.9 327.0,137.2 329.0,135.3 331.0,133.2 333.0,131.0 335.0,128.5 337.0,125.9 339.0,123.1 341.0,120.0 343.0,116.7 345.0,113.1 347.0,109.2 349.0,104.9 351.0,100.3 353.0,95.4 355.0,90.0 357.0,95.4 359.0,100.3 361.0,104.9 363.0,109.2 365.0,113.1 367.0,116.7 369.0,120.0 371.0,123.1 373.0,125.9 375.0,128.5 377.0,131.0 379.0,133.2 381.0,135.3 383.0,137.2 385.0,138.9 387.0,140.5 389.0,142.0 391.0,143.4 393.0,144.7 395.0,145.9 397.0,147.0 399.0,148.0 401.0,148.9 403.0,149.7 405.0,150.5 407.0,151.3 409.0,151.9 411.0,152.5 413.0,153.1 415.0,153.6 417.0,154.1 419.0,154.6 421.0,155.0 423.0,155.4 425.0,155.7 427.0,156.1 429.0,156.4 431.0,156.7 433.0,156.9 435.0,157.1 437.0,157.4 439.0,157.6 441.0,157.8 443.0,157.9 445.0,158.1"/>
<text class="s m" x="453" y="176" text-anchor="end">w</text>
<path class="ln" d="M355,170 V196" marker-end="url(#b0204f)"/>
<text class="s m" x="363" y="188">−log</text>
<path class="ln" d="M260,270 H450"/>
<path class="gr" d="M355,274 V194"/>
<polyline class="lw" fill="none" points="265.0,212.4 267.0,213.7 269.0,215.0 271.0,216.2 273.0,217.5 275.0,218.8 277.0,220.1 279.0,221.4 281.0,222.6 283.0,223.9 285.0,225.2 287.0,226.5 289.0,227.8 291.0,229.0 293.0,230.3 295.0,231.6 297.0,232.9 299.0,234.2 301.0,235.4 303.0,236.7 305.0,238.0 307.0,239.3 309.0,240.6 311.0,241.8 313.0,243.1 315.0,244.4 317.0,245.7 319.0,247.0 321.0,248.2 323.0,249.5 325.0,250.8 327.0,252.1 329.0,253.4 331.0,254.6 333.0,255.9 335.0,257.2 337.0,258.5 339.0,259.8 341.0,261.0 343.0,262.3 345.0,263.6 347.0,264.9 349.0,266.2 351.0,267.4 353.0,268.7 355.0,270.0 357.0,268.7 359.0,267.4 361.0,266.2 363.0,264.9 365.0,263.6 367.0,262.3 369.0,261.0 371.0,259.8 373.0,258.5 375.0,257.2 377.0,255.9 379.0,254.6 381.0,253.4 383.0,252.1 385.0,250.8 387.0,249.5 389.0,248.2 391.0,247.0 393.0,245.7 395.0,244.4 397.0,243.1 399.0,241.8 401.0,240.6 403.0,239.3 405.0,238.0 407.0,236.7 409.0,235.4 411.0,234.2 413.0,232.9 415.0,231.6 417.0,230.3 419.0,229.0 421.0,227.8 423.0,226.5 425.0,225.2 427.0,223.9 429.0,222.6 431.0,221.4 433.0,220.1 435.0,218.8 437.0,217.5 439.0,216.2 441.0,215.0 443.0,213.7 445.0,212.4"/>
<text class="s wa" x="355" y="292" text-anchor="middle">penalty |w| → L1</text>
<text class="s ok" x="20" y="318">weight_decay = L2 = Gaussian prior</text>
</svg>
<figcaption>Take −log of the prior and you get the penalty: a smooth bell gives w² (L2), a sharp peak gives |w| (L1).</figcaption>
</figure>

### MLE vs. MAP vs. Full Bayesian

**Three levels of inference:** MLE gives one point estimate — most likely parameters. MAP gives one point estimate with regularization — most likely parameters under prior. Full Bayesian inference gives whole posterior distribution over parameters — not one answer, weighted distribution of answers. Most deep learning uses MLE or MAP. Full Bayesian methods (Gaussian processes, Bayesian neural networks) shine in small-data settings where uncertainty matters.

### Fisher Information and Cramér-Rao (Brief)

**Fisher information** I(θ) = E[(∂/∂θ log P(X|θ))²] measures how much information data carries about θ. High Fisher information means log-likelihood has sharp curvature — data is informative. **Cramér-Rao bound** says no unbiased estimator can have variance below 1/I(θ). MLE is asymptotically efficient — it hits this bound for large n. One reason MLE dominates: provably optimal in large-sample limit.

## Bayesian Inference — The Full Picture

### The Workflow: Prior → Likelihood → Posterior

Bayesian workflow always has three steps. (1) Choose prior P(θ): beliefs before data. (2) Choose likelihood P(D|θ): how data is generated. (3) Apply Bayes' theorem to get posterior P(θ|D). If new data arrives, current posterior becomes next prior. Sequential updating is one of Bayesian framework's big strengths.

For spam filter: believe spam rate is around 50% but uncertain. Use Beta(2, 2) prior. Observe 100 emails, 45 spam. Posterior becomes Beta(2+45, 2+55) = Beta(47, 57). New posterior mean: 47/104 ≈ 0.452. As more data arrives, uncertainty shrinks and estimate moves toward true rate. Bayesian learning.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Beta(2,2) prior is a low wide hump centred at 0.5. After 45 spam out of 100 emails the posterior Beta(47,57) is a tall narrow peak near 0.45."><title>Beta(2,2) prior is a low wide hump centred at 0.5. After 45 spam out of 100 emails the posterior Beta(47,57) is a tall narrow peak near 0.45.</title><desc>Adding counts turns a wide, unsure prior into a narrow posterior near 0.45: more data, less doubt.</desc>
<path class="ln" d="M50,50 V236 H460"/>
<text class="s m" x="50" y="254" text-anchor="middle">0</text>
<text class="s m" x="150" y="254" text-anchor="middle">0.25</text>
<text class="s m" x="250" y="254" text-anchor="middle">0.5</text>
<text class="s m" x="350" y="254" text-anchor="middle">0.75</text>
<text class="s m" x="450" y="254" text-anchor="middle">1</text>
<text class="s m" x="250" y="274" text-anchor="middle">spam rate θ</text>
<text class="s m" x="56" y="56">density</text>
<path class="bx" d="M52.0,236 L52.0,235.4 L54.0,234.8 L56.0,234.3 L58.0,233.7 L60.0,233.1 L62.0,232.6 L64.0,232.0 L66.0,231.5 L68.0,231.0 L70.0,230.4 L72.0,229.9 L74.0,229.4 L76.0,228.9 L78.0,228.4 L80.0,227.9 L82.0,227.4 L84.0,226.9 L86.0,226.4 L88.0,225.9 L90.0,225.4 L92.0,225.0 L94.0,224.5 L96.0,224.1 L98.0,223.6 L100.0,223.2 L102.0,222.7 L104.0,222.3 L106.0,221.9 L108.0,221.5 L110.0,221.0 L112.0,220.6 L114.0,220.2 L116.0,219.8 L118.0,219.4 L120.0,219.1 L122.0,218.7 L124.0,218.3 L126.0,217.9 L128.0,217.6 L130.0,217.2 L132.0,216.9 L134.0,216.5 L136.0,216.2 L138.0,215.9 L140.0,215.5 L142.0,215.2 L144.0,214.9 L146.0,214.6 L148.0,214.3 L150.0,214.0 L152.0,213.7 L154.0,213.4 L156.0,213.1 L158.0,212.9 L160.0,212.6 L162.0,212.3 L164.0,212.1 L166.0,211.8 L168.0,211.6 L170.0,211.4 L172.0,211.1 L174.0,210.9 L176.0,210.7 L178.0,210.5 L180.0,210.3 L182.0,210.1 L184.0,209.9 L186.0,209.7 L188.0,209.5 L190.0,209.3 L192.0,209.1 L194.0,209.0 L196.0,208.8 L198.0,208.6 L200.0,208.5 L202.0,208.4 L204.0,208.2 L206.0,208.1 L208.0,208.0 L210.0,207.8 L212.0,207.7 L214.0,207.6 L216.0,207.5 L218.0,207.4 L220.0,207.3 L222.0,207.2 L224.0,207.2 L226.0,207.1 L228.0,207.0 L230.0,207.0 L232.0,206.9 L234.0,206.9 L236.0,206.8 L238.0,206.8 L240.0,206.7 L242.0,206.7 L244.0,206.7 L246.0,206.7 L248.0,206.7 L250.0,206.7 L252.0,206.7 L254.0,206.7 L256.0,206.7 L258.0,206.7 L260.0,206.7 L262.0,206.8 L264.0,206.8 L266.0,206.9 L268.0,206.9 L270.0,207.0 L272.0,207.0 L274.0,207.1 L276.0,207.2 L278.0,207.2 L280.0,207.3 L282.0,207.4 L284.0,207.5 L286.0,207.6 L288.0,207.7 L290.0,207.8 L292.0,208.0 L294.0,208.1 L296.0,208.2 L298.0,208.4 L300.0,208.5 L302.0,208.6 L304.0,208.8 L306.0,209.0 L308.0,209.1 L310.0,209.3 L312.0,209.5 L314.0,209.7 L316.0,209.9 L318.0,210.1 L320.0,210.3 L322.0,210.5 L324.0,210.7 L326.0,210.9 L328.0,211.1 L330.0,211.4 L332.0,211.6 L334.0,211.8 L336.0,212.1 L338.0,212.3 L340.0,212.6 L342.0,212.9 L344.0,213.1 L346.0,213.4 L348.0,213.7 L350.0,214.0 L352.0,214.3 L354.0,214.6 L356.0,214.9 L358.0,215.2 L360.0,215.5 L362.0,215.9 L364.0,216.2 L366.0,216.5 L368.0,216.9 L370.0,217.2 L372.0,217.6 L374.0,217.9 L376.0,218.3 L378.0,218.7 L380.0,219.1 L382.0,219.4 L384.0,219.8 L386.0,220.2 L388.0,220.6 L390.0,221.0 L392.0,221.5 L394.0,221.9 L396.0,222.3 L398.0,222.7 L400.0,223.2 L402.0,223.6 L404.0,224.1 L406.0,224.5 L408.0,225.0 L410.0,225.4 L412.0,225.9 L414.0,226.4 L416.0,226.9 L418.0,227.4 L420.0,227.9 L422.0,228.4 L424.0,228.9 L426.0,229.4 L428.0,229.9 L430.0,230.4 L432.0,231.0 L434.0,231.5 L436.0,232.0 L438.0,232.6 L440.0,233.1 L442.0,233.7 L444.0,234.3 L446.0,234.8 L448.0,235.4 L448.0,236 Z"/>
<polyline class="ln" fill="none" points="52.0,235.4 54.0,234.8 56.0,234.3 58.0,233.7 60.0,233.1 62.0,232.6 64.0,232.0 66.0,231.5 68.0,231.0 70.0,230.4 72.0,229.9 74.0,229.4 76.0,228.9 78.0,228.4 80.0,227.9 82.0,227.4 84.0,226.9 86.0,226.4 88.0,225.9 90.0,225.4 92.0,225.0 94.0,224.5 96.0,224.1 98.0,223.6 100.0,223.2 102.0,222.7 104.0,222.3 106.0,221.9 108.0,221.5 110.0,221.0 112.0,220.6 114.0,220.2 116.0,219.8 118.0,219.4 120.0,219.1 122.0,218.7 124.0,218.3 126.0,217.9 128.0,217.6 130.0,217.2 132.0,216.9 134.0,216.5 136.0,216.2 138.0,215.9 140.0,215.5 142.0,215.2 144.0,214.9 146.0,214.6 148.0,214.3 150.0,214.0 152.0,213.7 154.0,213.4 156.0,213.1 158.0,212.9 160.0,212.6 162.0,212.3 164.0,212.1 166.0,211.8 168.0,211.6 170.0,211.4 172.0,211.1 174.0,210.9 176.0,210.7 178.0,210.5 180.0,210.3 182.0,210.1 184.0,209.9 186.0,209.7 188.0,209.5 190.0,209.3 192.0,209.1 194.0,209.0 196.0,208.8 198.0,208.6 200.0,208.5 202.0,208.4 204.0,208.2 206.0,208.1 208.0,208.0 210.0,207.8 212.0,207.7 214.0,207.6 216.0,207.5 218.0,207.4 220.0,207.3 222.0,207.2 224.0,207.2 226.0,207.1 228.0,207.0 230.0,207.0 232.0,206.9 234.0,206.9 236.0,206.8 238.0,206.8 240.0,206.7 242.0,206.7 244.0,206.7 246.0,206.7 248.0,206.7 250.0,206.7 252.0,206.7 254.0,206.7 256.0,206.7 258.0,206.7 260.0,206.7 262.0,206.8 264.0,206.8 266.0,206.9 268.0,206.9 270.0,207.0 272.0,207.0 274.0,207.1 276.0,207.2 278.0,207.2 280.0,207.3 282.0,207.4 284.0,207.5 286.0,207.6 288.0,207.7 290.0,207.8 292.0,208.0 294.0,208.1 296.0,208.2 298.0,208.4 300.0,208.5 302.0,208.6 304.0,208.8 306.0,209.0 308.0,209.1 310.0,209.3 312.0,209.5 314.0,209.7 316.0,209.9 318.0,210.1 320.0,210.3 322.0,210.5 324.0,210.7 326.0,210.9 328.0,211.1 330.0,211.4 332.0,211.6 334.0,211.8 336.0,212.1 338.0,212.3 340.0,212.6 342.0,212.9 344.0,213.1 346.0,213.4 348.0,213.7 350.0,214.0 352.0,214.3 354.0,214.6 356.0,214.9 358.0,215.2 360.0,215.5 362.0,215.9 364.0,216.2 366.0,216.5 368.0,216.9 370.0,217.2 372.0,217.6 374.0,217.9 376.0,218.3 378.0,218.7 380.0,219.1 382.0,219.4 384.0,219.8 386.0,220.2 388.0,220.6 390.0,221.0 392.0,221.5 394.0,221.9 396.0,222.3 398.0,222.7 400.0,223.2 402.0,223.6 404.0,224.1 406.0,224.5 408.0,225.0 410.0,225.4 412.0,225.9 414.0,226.4 416.0,226.9 418.0,227.4 420.0,227.9 422.0,228.4 424.0,228.9 426.0,229.4 428.0,229.9 430.0,230.4 432.0,231.0 434.0,231.5 436.0,232.0 438.0,232.6 440.0,233.1 442.0,233.7 444.0,234.3 446.0,234.8 448.0,235.4"/>
<path class="bxa" d="M150.0,236 L150.0,236.0 L151.0,236.0 L152.0,236.0 L153.0,236.0 L154.0,236.0 L155.0,236.0 L156.0,236.0 L157.0,235.9 L158.0,235.9 L159.0,235.9 L160.0,235.9 L161.0,235.8 L162.0,235.8 L163.0,235.8 L164.0,235.7 L165.0,235.6 L166.0,235.6 L167.0,235.5 L168.0,235.4 L169.0,235.2 L170.0,235.1 L171.0,234.9 L172.0,234.7 L173.0,234.4 L174.0,234.1 L175.0,233.8 L176.0,233.4 L177.0,232.9 L178.0,232.4 L179.0,231.9 L180.0,231.2 L181.0,230.4 L182.0,229.6 L183.0,228.7 L184.0,227.6 L185.0,226.4 L186.0,225.1 L187.0,223.7 L188.0,222.1 L189.0,220.3 L190.0,218.4 L191.0,216.4 L192.0,214.1 L193.0,211.7 L194.0,209.0 L195.0,206.2 L196.0,203.2 L197.0,200.0 L198.0,196.7 L199.0,193.1 L200.0,189.3 L201.0,185.4 L202.0,181.2 L203.0,176.9 L204.0,172.5 L205.0,167.9 L206.0,163.2 L207.0,158.4 L208.0,153.5 L209.0,148.6 L210.0,143.6 L211.0,138.6 L212.0,133.6 L213.0,128.6 L214.0,123.7 L215.0,118.9 L216.0,114.2 L217.0,109.7 L218.0,105.4 L219.0,101.2 L220.0,97.4 L221.0,93.7 L222.0,90.4 L223.0,87.4 L224.0,84.7 L225.0,82.4 L226.0,80.4 L227.0,78.8 L228.0,77.7 L229.0,76.9 L230.0,76.5 L231.0,76.6 L232.0,77.0 L233.0,77.9 L234.0,79.1 L235.0,80.8 L236.0,82.8 L237.0,85.2 L238.0,87.9 L239.0,90.9 L240.0,94.3 L241.0,97.9 L242.0,101.8 L243.0,105.8 L244.0,110.1 L245.0,114.6 L246.0,119.2 L247.0,123.9 L248.0,128.7 L249.0,133.5 L250.0,138.4 L251.0,143.3 L252.0,148.1 L253.0,152.9 L254.0,157.7 L255.0,162.4 L256.0,166.9 L257.0,171.4 L258.0,175.7 L259.0,179.9 L260.0,183.9 L261.0,187.8 L262.0,191.5 L263.0,195.0 L264.0,198.3 L265.0,201.5 L266.0,204.4 L267.0,207.2 L268.0,209.9 L269.0,212.3 L270.0,214.6 L271.0,216.7 L272.0,218.6 L273.0,220.4 L274.0,222.0 L275.0,223.6 L276.0,224.9 L277.0,226.2 L278.0,227.3 L279.0,228.3 L280.0,229.3 L281.0,230.1 L282.0,230.8 L283.0,231.5 L284.0,232.1 L285.0,232.6 L286.0,233.1 L287.0,233.5 L288.0,233.8 L289.0,234.1 L290.0,234.4 L291.0,234.6 L292.0,234.8 L293.0,235.0 L294.0,235.2 L295.0,235.3 L296.0,235.4 L297.0,235.5 L298.0,235.6 L299.0,235.7 L300.0,235.7 L301.0,235.8 L302.0,235.8 L303.0,235.8 L304.0,235.9 L305.0,235.9 L306.0,235.9 L307.0,235.9 L308.0,235.9 L309.0,236.0 L310.0,236.0 L311.0,236.0 L312.0,236.0 L313.0,236.0 L314.0,236.0 L315.0,236.0 L316.0,236.0 L317.0,236.0 L318.0,236.0 L319.0,236.0 L320.0,236.0 L321.0,236.0 L322.0,236.0 L323.0,236.0 L324.0,236.0 L325.0,236.0 L326.0,236.0 L327.0,236.0 L328.0,236.0 L329.0,236.0 L330.0,236.0 L331.0,236.0 L332.0,236.0 L333.0,236.0 L334.0,236.0 L335.0,236.0 L336.0,236.0 L337.0,236.0 L338.0,236.0 L339.0,236.0 L340.0,236.0 L341.0,236.0 L342.0,236.0 L343.0,236.0 L344.0,236.0 L345.0,236.0 L346.0,236.0 L347.0,236.0 L348.0,236.0 L349.0,236.0 L349.0,236 Z"/>
<polyline class="la" fill="none" points="150.0,236.0 151.0,236.0 152.0,236.0 153.0,236.0 154.0,236.0 155.0,236.0 156.0,236.0 157.0,235.9 158.0,235.9 159.0,235.9 160.0,235.9 161.0,235.8 162.0,235.8 163.0,235.8 164.0,235.7 165.0,235.6 166.0,235.6 167.0,235.5 168.0,235.4 169.0,235.2 170.0,235.1 171.0,234.9 172.0,234.7 173.0,234.4 174.0,234.1 175.0,233.8 176.0,233.4 177.0,232.9 178.0,232.4 179.0,231.9 180.0,231.2 181.0,230.4 182.0,229.6 183.0,228.7 184.0,227.6 185.0,226.4 186.0,225.1 187.0,223.7 188.0,222.1 189.0,220.3 190.0,218.4 191.0,216.4 192.0,214.1 193.0,211.7 194.0,209.0 195.0,206.2 196.0,203.2 197.0,200.0 198.0,196.7 199.0,193.1 200.0,189.3 201.0,185.4 202.0,181.2 203.0,176.9 204.0,172.5 205.0,167.9 206.0,163.2 207.0,158.4 208.0,153.5 209.0,148.6 210.0,143.6 211.0,138.6 212.0,133.6 213.0,128.6 214.0,123.7 215.0,118.9 216.0,114.2 217.0,109.7 218.0,105.4 219.0,101.2 220.0,97.4 221.0,93.7 222.0,90.4 223.0,87.4 224.0,84.7 225.0,82.4 226.0,80.4 227.0,78.8 228.0,77.7 229.0,76.9 230.0,76.5 231.0,76.6 232.0,77.0 233.0,77.9 234.0,79.1 235.0,80.8 236.0,82.8 237.0,85.2 238.0,87.9 239.0,90.9 240.0,94.3 241.0,97.9 242.0,101.8 243.0,105.8 244.0,110.1 245.0,114.6 246.0,119.2 247.0,123.9 248.0,128.7 249.0,133.5 250.0,138.4 251.0,143.3 252.0,148.1 253.0,152.9 254.0,157.7 255.0,162.4 256.0,166.9 257.0,171.4 258.0,175.7 259.0,179.9 260.0,183.9 261.0,187.8 262.0,191.5 263.0,195.0 264.0,198.3 265.0,201.5 266.0,204.4 267.0,207.2 268.0,209.9 269.0,212.3 270.0,214.6 271.0,216.7 272.0,218.6 273.0,220.4 274.0,222.0 275.0,223.6 276.0,224.9 277.0,226.2 278.0,227.3 279.0,228.3 280.0,229.3 281.0,230.1 282.0,230.8 283.0,231.5 284.0,232.1 285.0,232.6 286.0,233.1 287.0,233.5 288.0,233.8 289.0,234.1 290.0,234.4 291.0,234.6 292.0,234.8 293.0,235.0 294.0,235.2 295.0,235.3 296.0,235.4 297.0,235.5 298.0,235.6 299.0,235.7 300.0,235.7 301.0,235.8 302.0,235.8 303.0,235.8 304.0,235.9 305.0,235.9 306.0,235.9 307.0,235.9 308.0,235.9 309.0,236.0 310.0,236.0 311.0,236.0 312.0,236.0 313.0,236.0 314.0,236.0 315.0,236.0 316.0,236.0 317.0,236.0 318.0,236.0 319.0,236.0 320.0,236.0 321.0,236.0 322.0,236.0 323.0,236.0 324.0,236.0 325.0,236.0 326.0,236.0 327.0,236.0 328.0,236.0 329.0,236.0 330.0,236.0 331.0,236.0 332.0,236.0 333.0,236.0 334.0,236.0 335.0,236.0 336.0,236.0 337.0,236.0 338.0,236.0 339.0,236.0 340.0,236.0 341.0,236.0 342.0,236.0 343.0,236.0 344.0,236.0 345.0,236.0 346.0,236.0 347.0,236.0 348.0,236.0 349.0,236.0"/>
<text class="s m" x="350" y="200.622">prior Beta(2, 2)</text>
<text class="s ac" x="252.392" y="79.5556">posterior</text>
<text class="s ac" x="252.392" y="95.5556">Beta(47, 57)</text>
<text class="s ac" x="252.392" y="111.556">mean ≈ 0.452</text>
<text class="s mono" x="20" y="22">+45 spam to α, +55 not spam to β</text>
</svg>
<figcaption>Adding counts turns a wide, unsure prior into a narrow posterior near 0.45: more data, less doubt.</figcaption>
</figure>

### Conjugate Priors

Prior is **conjugate** to likelihood if posterior has same form as prior. These cases are analytically tractable — no approximation needed.

| **Likelihood** | **Conjugate Prior** | **Posterior** | **Update Rule** |
|---|---|---|---|
| Bernoulli / Binomial | Beta(α, β) | Beta(α+k, β+n-k) | Add successes to α, failures to β |
| Gaussian (known σ²) | Gaussian(μ₀, σ₀²) | Gaussian(μₙ, σₙ²) | Precision-weighted average of prior and data |
| Poisson | Gamma(α, β) | Gamma(α+Σxᵢ, β+n) | Add total count to α, sample size to β |
| Categorical / Multinomial | Dirichlet(α₁,...,αK) | Dirichlet(α₁+c₁,...,αK+cK) | Add observed counts per category |

### Posterior Predictive Distribution

After P(θ|D), predict new data by integrating out parameter: P(x\_new|D) = ∫ P(x\_new|θ)·P(θ|D) dθ. That is **posterior predictive**. Unlike plug-in predictions using one θ, it accounts for parameter uncertainty — if θ is uncertain, predictions widen. Bayesian models give calibrated uncertainty because they know what they don't know.

### Code: Beta-Binomial Bayesian Updating

```python
import numpy as np
from scipy.stats import beta as beta_dist

# Bayesian spam filter: estimating the true spam rate
# True rate (unknown to us): 0.45
true_spam_rate = 0.45

# Prior: Beta(2, 2) — we mildly believe spam rate is ~50%
alpha, beta_param = 2.0, 2.0
print(f"Prior: Beta({alpha:.0f}, {beta_param:.0f}), mean = {alpha/(alpha+beta_param):.3f}\n")

np.random.seed(42)
batch_sizes = [5, 10, 20, 50, 100, 500]
total_seen = 0

for batch in batch_sizes:
    emails = np.random.binomial(1, true_spam_rate, batch)
    spam_count = emails.sum()
    not_spam = batch - spam_count
    total_seen += batch
    alpha += spam_count
    beta_param += not_spam

    mean = alpha / (alpha + beta_param)
    ci_low, ci_high = beta_dist.ppf([0.025, 0.975], alpha, beta_param)

    print(f"After {total_seen:4d} emails ({spam_count:2d} spam in batch): "
          f"Beta({alpha:.0f}, {beta_param:.0f})  "
          f"mean={mean:.3f}  95% CI=[{ci_low:.3f}, {ci_high:.3f}]")

print(f"\nTrue rate: {true_spam_rate}  |  Final estimate: {alpha/(alpha+beta_param):.3f}")
print("The credible interval tightens as evidence accumulates.")
```

### MCMC: When Conjugacy Isn't Available

Most real models lack conjugate priors. Posterior becomes complicated unnormalized density you cannot integrate analytically. **Markov Chain Monte Carlo (MCMC)** handles this: build Markov chain whose stationary distribution is posterior, run long enough, collected samples approximate posterior.

**Metropolis-Hastings** is simplest MCMC. Each step: propose new parameter value, compute acceptance ratio (ratio of posterior densities), accept or reject probabilistically. Higher posterior probability? Always accept. Lower? Accept sometimes — keeps chain from getting stuck. Accepted samples form approximate posterior.

**Hamiltonian Monte Carlo (HMC)** uses gradients to make smarter proposals — it travels along posterior surface instead of stumbling randomly. HMC explores high-dimensional posteriors much more efficiently. PyMC and Stan use HMC variants (NUTS — No-U-Turn Sampler) underneath.

### Variational Inference → ELBO → VAEs

Variational inference took me three tries to understand. Version that finally clicked:

**Variational Inference (VI)** takes different path from MCMC: instead of sampling from posterior, approximate it with simpler distribution q(θ; φ) and optimize φ so q is as close as possible to true posterior.

"Close" is measured by **KL divergence**: KL(q || p). Minimizing it directly needs true posterior — exact thing we want to find. Trick: maximize **Evidence Lower Bound (ELBO)** instead:

ELBO = E\_q[log P(D|θ)] - KL(q(θ) || P(θ))

First term: approximate posterior should explain data. Second term: approximate posterior should not drift too far from prior. Maximizing ELBO is equivalent to minimizing KL divergence to true posterior.

**VAE loss function** is exactly this. Encoder outputs q(z|x) — approximate posterior over latent variables. Decoder outputs P(x|z) — likelihood. Loss = reconstruction loss (negative log-likelihood) + KL divergence between encoder output and standard Gaussian prior. That is negative ELBO. VAE loss is not ad hoc — it is variational inference with specific approximate-posterior family.

## Hypothesis Testing and A/B Testing

### Null and Alternative Hypotheses

You trained two spam filters. Model B looks 2% better on test set. Real improvement, or luck from test split? **Hypothesis testing** formalizes that question.

**Null hypothesis** H₀ is boring story: no real difference, 2% is noise. **Alternative hypothesis** H₁: real difference exists. You never prove H₁. You either reject H₀ — strong evidence against no-difference — or fail to reject it — not enough evidence.

### p-values — What They Are and What They Are NOT

**p-value** is probability of seeing data at least as extreme as observed, assuming H₀ is true. Small p-value means "this result would be very unlikely if no real effect existed" — evidence against H₀.

**What p-values are NOT:**

- NOT probability that H₀ is true. p-value 0.03 does not mean "3% chance models are same."
- NOT probability result happened by chance.
- NOT measure of effect size. Tiny meaningless difference can give tiny p-value with enough data.

p-value is P(data | H₀), not P(H₀ | data). Mixing these repeats conditional-probability swap from earlier. Getting P(H₀ | data) needs Bayes' theorem and prior on H₀.

### Type I/II Errors and Power

| | **H₀ True (no real difference)** | **H₀ False (real difference)** |
|---|---|---|
| **Reject H₀** | Type I Error (false positive, rate = α) | Correct! (Power = 1 - β) |
| **Fail to reject H₀** | Correct! | Type II Error (false negative, rate = β) |

**Statistical power** (1 - β) is probability of detecting real effect when it exists. It depends on effect size, sample size, significance level, and variance. Run power analysis before experiments — underpowered studies waste resources and give unreliable conclusions.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two bell curves: H0 (no difference) centred at 0 and H1 (real difference) centred to the right. A threshold cuts both. H0 area right of it is alpha, type I error. H1 area left of it is beta, type II error. H1 area right of it is power."><title>Two bell curves: H0 (no difference) centred at 0 and H1 (real difference) centred to the right. A threshold cuts both. H0 area right of it is alpha, type I error. H1 area left of it is beta, type II error. H1 area right of it is power.</title><desc>Move the threshold right and α (false alarms) shrinks but β (missed effects) grows; more data pulls the curves apart and raises power.</desc>
<path class="ln" d="M30,220 H450"/>
<path class="bx" d="M128.8,220 L128.8,219.8 L131.3,219.7 L133.8,219.6 L136.2,219.6 L138.7,219.5 L141.2,219.4 L143.6,219.3 L146.1,219.2 L148.6,219.0 L151.1,218.9 L153.5,218.7 L156.0,218.5 L158.5,218.2 L160.9,217.9 L163.4,217.6 L165.9,217.2 L168.4,216.8 L170.8,216.3 L173.3,215.8 L175.8,215.2 L178.2,214.5 L180.7,213.7 L183.2,212.9 L185.6,212.0 L188.1,210.9 L190.6,209.8 L193.1,208.5 L195.5,207.2 L198.0,205.6 L200.5,204.0 L202.9,202.2 L205.4,200.3 L207.9,198.1 L210.4,195.9 L212.8,193.4 L215.3,190.8 L217.8,188.0 L220.2,185.1 L222.7,181.9 L225.2,178.6 L227.6,175.1 L230.1,171.4 L232.6,167.6 L235.1,163.6 L237.5,159.4 L240.0,155.1 L242.5,150.6 L244.9,146.1 L247.4,141.4 L249.9,136.6 L252.4,131.8 L254.8,127.0 L257.3,122.1 L259.5,117.7 L259.5,220 Z"/>
<path class="bxo" d="M259.5,220 L259.5,117.7 L259.8,117.2 L262.2,112.3 L264.7,107.5 L267.2,102.7 L269.6,98.1 L272.1,93.6 L274.6,89.3 L277.1,85.1 L279.5,81.2 L282.0,77.5 L284.5,74.1 L286.9,70.9 L289.4,68.1 L291.9,65.6 L294.4,63.5 L296.8,61.7 L299.3,60.3 L301.8,59.3 L304.2,58.7 L306.7,58.5 L309.2,58.7 L311.6,59.3 L314.1,60.3 L316.6,61.7 L319.1,63.5 L321.5,65.6 L324.0,68.1 L326.5,70.9 L328.9,74.1 L331.4,77.5 L333.9,81.2 L336.4,85.1 L338.8,89.3 L341.3,93.6 L343.8,98.1 L346.2,102.7 L348.7,107.5 L351.2,112.3 L353.6,117.2 L356.1,122.1 L358.6,127.0 L361.1,131.8 L363.5,136.6 L366.0,141.4 L368.5,146.1 L370.9,150.6 L373.4,155.1 L375.9,159.4 L378.4,163.6 L380.8,167.6 L383.3,171.4 L385.8,175.1 L388.2,178.6 L390.7,181.9 L393.2,185.1 L395.6,188.0 L398.1,190.8 L400.6,193.4 L403.1,195.9 L405.5,198.1 L408.0,200.3 L410.5,202.2 L412.9,204.0 L415.4,205.6 L417.9,207.2 L420.4,208.5 L422.8,209.8 L425.3,210.9 L427.8,212.0 L430.2,212.9 L432.7,213.7 L435.2,214.5 L437.6,215.2 L440.1,215.8 L442.6,216.3 L445.1,216.8 L447.5,217.2 L450.0,217.6 L450.0,220 Z"/>
<path class="bxw" d="M259.5,220 L259.5,178.3 L259.8,178.6 L262.2,181.9 L264.7,185.1 L267.2,188.0 L269.6,190.8 L272.1,193.4 L274.6,195.9 L277.1,198.1 L279.5,200.3 L282.0,202.2 L284.5,204.0 L286.9,205.6 L289.4,207.2 L291.9,208.5 L294.4,209.8 L296.8,210.9 L299.3,212.0 L301.8,212.9 L304.2,213.7 L306.7,214.5 L309.2,215.2 L311.6,215.8 L314.1,216.3 L316.6,216.8 L319.1,217.2 L321.5,217.6 L324.0,217.9 L326.5,218.2 L328.9,218.5 L331.4,218.7 L333.9,218.9 L336.4,219.0 L338.8,219.2 L341.3,219.3 L343.8,219.4 L346.2,219.5 L348.7,219.6 L351.2,219.6 L353.6,219.7 L356.1,219.8 L358.6,219.8 L361.1,219.8 L363.5,219.9 L366.0,219.9 L368.5,219.9 L370.9,219.9 L373.4,219.9 L375.9,219.9 L378.4,220.0 L380.8,220.0 L383.3,220.0 L385.8,220.0 L388.2,220.0 L390.7,220.0 L393.2,220.0 L395.6,220.0 L398.1,220.0 L400.6,220.0 L400.6,220 Z"/>
<polyline class="ln" fill="none" points="30.0,218.2 32.5,217.9 34.9,217.6 37.4,217.2 39.9,216.8 42.4,216.3 44.8,215.8 47.3,215.2 49.8,214.5 52.2,213.7 54.7,212.9 57.2,212.0 59.6,210.9 62.1,209.8 64.6,208.5 67.1,207.2 69.5,205.6 72.0,204.0 74.5,202.2 76.9,200.3 79.4,198.1 81.9,195.9 84.4,193.4 86.8,190.8 89.3,188.0 91.8,185.1 94.2,181.9 96.7,178.6 99.2,175.1 101.6,171.4 104.1,167.6 106.6,163.6 109.1,159.4 111.5,155.1 114.0,150.6 116.5,146.1 118.9,141.4 121.4,136.6 123.9,131.8 126.4,127.0 128.8,122.1 131.3,117.2 133.8,112.3 136.2,107.5 138.7,102.7 141.2,98.1 143.6,93.6 146.1,89.3 148.6,85.1 151.1,81.2 153.5,77.5 156.0,74.1 158.5,70.9 160.9,68.1 163.4,65.6 165.9,63.5 168.4,61.7 170.8,60.3 173.3,59.3 175.8,58.7 178.2,58.5 180.7,58.7 183.2,59.3 185.6,60.3 188.1,61.7 190.6,63.5 193.1,65.6 195.5,68.1 198.0,70.9 200.5,74.1 202.9,77.5 205.4,81.2 207.9,85.1 210.4,89.3 212.8,93.6 215.3,98.1 217.8,102.7 220.2,107.5 222.7,112.3 225.2,117.2 227.6,122.1 230.1,127.0 232.6,131.8 235.1,136.6 237.5,141.4 240.0,146.1 242.5,150.6 244.9,155.1 247.4,159.4 249.9,163.6 252.4,167.6 254.8,171.4 257.3,175.1 259.8,178.6 262.2,181.9 264.7,185.1 267.2,188.0 269.6,190.8 272.1,193.4 274.6,195.9 277.1,198.1 279.5,200.3 282.0,202.2 284.5,204.0 286.9,205.6 289.4,207.2 291.9,208.5 294.4,209.8 296.8,210.9 299.3,212.0 301.8,212.9 304.2,213.7 306.7,214.5 309.2,215.2 311.6,215.8 314.1,216.3 316.6,216.8 319.1,217.2 321.5,217.6 324.0,217.9 326.5,218.2 328.9,218.5 331.4,218.7 333.9,218.9 336.4,219.0 338.8,219.2 341.3,219.3 343.8,219.4 346.2,219.5 348.7,219.6 351.2,219.6 353.6,219.7 356.1,219.8 358.6,219.8 361.1,219.8 363.5,219.9 366.0,219.9 368.5,219.9 370.9,219.9 373.4,219.9 375.9,219.9 378.4,220.0 380.8,220.0 383.3,220.0 385.8,220.0 388.2,220.0 390.7,220.0 393.2,220.0 395.6,220.0 398.1,220.0 400.6,220.0"/>
<polyline class="la" fill="none" points="128.8,219.8 131.3,219.7 133.8,219.6 136.2,219.6 138.7,219.5 141.2,219.4 143.6,219.3 146.1,219.2 148.6,219.0 151.1,218.9 153.5,218.7 156.0,218.5 158.5,218.2 160.9,217.9 163.4,217.6 165.9,217.2 168.4,216.8 170.8,216.3 173.3,215.8 175.8,215.2 178.2,214.5 180.7,213.7 183.2,212.9 185.6,212.0 188.1,210.9 190.6,209.8 193.1,208.5 195.5,207.2 198.0,205.6 200.5,204.0 202.9,202.2 205.4,200.3 207.9,198.1 210.4,195.9 212.8,193.4 215.3,190.8 217.8,188.0 220.2,185.1 222.7,181.9 225.2,178.6 227.6,175.1 230.1,171.4 232.6,167.6 235.1,163.6 237.5,159.4 240.0,155.1 242.5,150.6 244.9,146.1 247.4,141.4 249.9,136.6 252.4,131.8 254.8,127.0 257.3,122.1 259.8,117.2 262.2,112.3 264.7,107.5 267.2,102.7 269.6,98.1 272.1,93.6 274.6,89.3 277.1,85.1 279.5,81.2 282.0,77.5 284.5,74.1 286.9,70.9 289.4,68.1 291.9,65.6 294.4,63.5 296.8,61.7 299.3,60.3 301.8,59.3 304.2,58.7 306.7,58.5 309.2,58.7 311.6,59.3 314.1,60.3 316.6,61.7 319.1,63.5 321.5,65.6 324.0,68.1 326.5,70.9 328.9,74.1 331.4,77.5 333.9,81.2 336.4,85.1 338.8,89.3 341.3,93.6 343.8,98.1 346.2,102.7 348.7,107.5 351.2,112.3 353.6,117.2 356.1,122.1 358.6,127.0 361.1,131.8 363.5,136.6 366.0,141.4 368.5,146.1 370.9,150.6 373.4,155.1 375.9,159.4 378.4,163.6 380.8,167.6 383.3,171.4 385.8,175.1 388.2,178.6 390.7,181.9 393.2,185.1 395.6,188.0 398.1,190.8 400.6,193.4 403.1,195.9 405.5,198.1 408.0,200.3 410.5,202.2 412.9,204.0 415.4,205.6 417.9,207.2 420.4,208.5 422.8,209.8 425.3,210.9 427.8,212.0 430.2,212.9 432.7,213.7 435.2,214.5 437.6,215.2 440.1,215.8 442.6,216.3 445.1,216.8 447.5,217.2 450.0,217.6"/>
<path class="ln dash" d="M259.5,36 V226"/>
<text class="s m" x="259.518" y="30" text-anchor="middle">threshold</text>
<text class="h" x="118.941" y="74.2857" text-anchor="end">H₀</text>
<text class="s m" x="118.941" y="90.2857" text-anchor="end">no effect</text>
<text class="h ac" x="370.941" y="74.2857">H₁</text>
<text class="s ac" x="370.941" y="90.2857">real effect</text>
<text class="s wa" x="282" y="242">α: type I</text>
<text class="s wa" x="282" y="258">false positive</text>
<text class="s m" x="252.353" y="242" text-anchor="end">β: type II</text>
<text class="s m" x="252.353" y="258" text-anchor="end">missed effect</text>
<text class="s ok" x="321.529" y="147.143" text-anchor="middle">power</text>
<text class="s ok" x="321.529" y="163.143" text-anchor="middle">1 − β</text>
<text class="s m" x="20" y="290">x: test statistic</text>
</svg>
<figcaption>Move the threshold right and α (false alarms) shrinks but β (missed effects) grows; more data pulls the curves apart and raises power.</figcaption>
</figure>

### Paired t-Tests for Model Comparison

When comparing two models on same test set, use **paired t-test**. For each sample, compute performance difference. Paired test accounts for sample difficulty — some examples are hard for both models. It tests whether *differences* are systematically non-zero.

### Multiple Testing Correction

Run 20 tests at α = 0.05 and expect one false positive even with no real effects. **Bonferroni correction**: divide α by number of tests. Simple. Conservative. **Benjamini-Hochberg**: controls false discovery rate (FDR) instead — less conservative, standard when you expect some true positives among many tests.

### A/B Testing: Frequentist vs. Bayesian

Frequentist A/B testing: fix sample size, run experiment, compute p-value. Binary outcome: significant or not. You cannot peek early without inflating error rates. Bayesian A/B testing: compute posterior probability that variant B is better. Check anytime, because you are updating belief, not running fixed-sample procedure. Bayesian approach gives P(B is better | data) directly — much more useful than p-value.

### Code: Paired t-Test for Model Comparison

```python
import numpy as np
from scipy import stats

np.random.seed(42)
n_test = 200

# Two spam filters on the same test set
difficulty = np.random.uniform(0, 1, n_test)
model_a_correct = (difficulty + np.random.normal(0, 0.15, n_test) < 0.82).astype(int)
model_b_correct = (difficulty + np.random.normal(0, 0.15, n_test) < 0.78).astype(int)

print(f"Model A accuracy: {model_a_correct.mean():.3f}")
print(f"Model B accuracy: {model_b_correct.mean():.3f}")
print(f"Raw difference:   {model_a_correct.mean() - model_b_correct.mean():.3f}\n")

# Paired t-test on per-sample differences
differences = model_a_correct - model_b_correct
t_stat, p_value = stats.ttest_rel(model_a_correct, model_b_correct)

print(f"Paired t-test:")
print(f"  Mean difference: {differences.mean():.4f}")
print(f"  t-statistic:     {t_stat:.3f}")
print(f"  p-value:         {p_value:.4f}")

if p_value < 0.05:
    print("  → Reject H₀: difference is statistically significant at α=0.05")
else:
    print("  → Fail to reject H₀: no significant difference detected")

# Effect size
cohens_d = differences.mean() / differences.std()
label = 'small' if abs(cohens_d) < 0.5 else 'medium' if abs(cohens_d) < 0.8 else 'large'
print(f"  Cohen's d:       {cohens_d:.3f} ({label})")
```

## Descriptive Statistics and Resampling

### Summary Statistics

You know these: **mean** (average), **median** (middle value, robust to outliers), **mode** (most frequent). **Variance** and **standard deviation** measure spread. **Skewness** measures asymmetry — income distributions are right-skewed, so mean exceeds median. **Kurtosis** measures tail heaviness — high kurtosis means more outliers than Gaussian. In practice, always check median with mean. Big gap means skewed distribution and misleading mean.

### Bootstrap Confidence Intervals

**Bootstrap** is one of statistics' most direct tools. Want uncertainty for any statistic — any statistic — without distributional assumptions? Resample data with replacement many times. Compute statistic on each resample. Look at resulting distribution. 2.5th and 97.5th percentiles give 95% confidence interval. Works for means, medians, AUC, F1, any strange metric you can compute.

```python
import numpy as np

np.random.seed(42)

# Bootstrap CI for our spam filter's accuracy
n_test = 500
correct = np.random.binomial(1, 0.85, n_test)  # ~85% accuracy
observed_acc = correct.mean()

n_bootstrap = 10_000
boot_accs = np.array([
    np.random.choice(correct, size=n_test, replace=True).mean()
    for _ in range(n_bootstrap)
])

ci_low, ci_high = np.percentile(boot_accs, [2.5, 97.5])

print(f"Observed accuracy:  {observed_acc:.4f}")
print(f"Bootstrap mean:     {boot_accs.mean():.4f}")
print(f"Bootstrap std:      {boot_accs.std():.4f}")
print(f"95% Bootstrap CI:   [{ci_low:.4f}, {ci_high:.4f}]")
print(f"\nWe're 95% confident the true accuracy is between {ci_low:.1%} and {ci_high:.1%}.")
```

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Bootstrap: the 500 test results are resampled with replacement 10,000 times; each resample gives one accuracy; the 2.5th and 97.5th percentiles of those 10,000 accuracies give the 95 percent interval."><title>Bootstrap: the 500 test results are resampled with replacement 10,000 times; each resample gives one accuracy; the 2.5th and 97.5th percentiles of those 10,000 accuracies give the 95 percent interval.</title><desc>Resample the same 500 results many times; the spread of the 10,000 accuracies is the uncertainty, and its middle 95% is the interval.</desc>
<defs><marker id="b0204j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="22">test set: 500 right (1) / wrong (0)</text>
<rect class="bxo" x="20" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="38" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="56" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="74" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="92" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="110" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="128" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="146" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="164" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="182" y="32" width="16" height="16" rx="2"/>
<rect class="bxw" x="200" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="218" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="236" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="254" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="272" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="290" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="308" y="32" width="16" height="16" rx="2"/>
<rect class="bxw" x="326" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="344" y="32" width="16" height="16" rx="2"/>
<rect class="bxo" x="362" y="32" width="16" height="16" rx="2"/>
<text class="m" x="386" y="45">…</text>
<path class="ln" d="M200,52 V70" marker-end="url(#b0204j)"/>
<text class="s m" x="208" y="66">draw 500 with replacement</text>
<rect class="bxo" x="20" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="38" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="56" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="74" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="92" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="110" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="128" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="146" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="164" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="182" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="200" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="218" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="236" y="76" width="16" height="16" rx="2"/>
<rect class="bxo" x="254" y="76" width="16" height="16" rx="2"/>
<path class="ln" d="M276,84 H300" marker-end="url(#b0204j)"/>
<text class="s mono" x="306" y="89">accuracy₁</text>
<rect class="bxo" x="20" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="38" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="56" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="74" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="92" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="110" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="128" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="146" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="164" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="182" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="200" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="218" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="236" y="100" width="16" height="16" rx="2"/>
<rect class="bxo" x="254" y="100" width="16" height="16" rx="2"/>
<path class="ln" d="M276,108 H300" marker-end="url(#b0204j)"/>
<text class="s mono" x="306" y="113">accuracy₂</text>
<rect class="bxo" x="20" y="124" width="16" height="16" rx="2"/>
<rect class="bxw" x="38" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="56" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="74" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="92" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="110" y="124" width="16" height="16" rx="2"/>
<rect class="bxw" x="128" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="146" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="164" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="182" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="200" y="124" width="16" height="16" rx="2"/>
<rect class="bxw" x="218" y="124" width="16" height="16" rx="2"/>
<rect class="bxw" x="236" y="124" width="16" height="16" rx="2"/>
<rect class="bxo" x="254" y="124" width="16" height="16" rx="2"/>
<path class="ln" d="M276,132 H300" marker-end="url(#b0204j)"/>
<text class="s mono" x="306" y="137">accuracy₃</text>
<text class="s m" x="20" y="160">… 10,000 resamples</text>
<text class="s mono" x="306" y="160">10,000 accs</text>
<path class="ln" d="M330,166 L252,192" marker-end="url(#b0204j)"/>
<rect class="bx" x="40.0" y="289.9" width="14.7" height="0.1"/>
<rect class="bx" x="56.7" y="289.8" width="14.7" height="0.2"/>
<rect class="bx" x="73.3" y="289.4" width="14.7" height="0.6"/>
<rect class="bx" x="90.0" y="288.4" width="14.7" height="1.6"/>
<rect class="bx" x="106.7" y="286.0" width="14.7" height="4.0"/>
<rect class="bx" x="123.3" y="281.4" width="14.7" height="8.6"/>
<rect class="bxa" x="140.0" y="273.2" width="14.7" height="16.8"/>
<rect class="bxa" x="156.7" y="260.8" width="14.7" height="29.2"/>
<rect class="bxa" x="173.3" y="244.4" width="14.7" height="45.6"/>
<rect class="bxa" x="190.0" y="226.4" width="14.7" height="63.6"/>
<rect class="bxa" x="206.7" y="210.6" width="14.7" height="79.4"/>
<rect class="bxa" x="223.3" y="201.2" width="14.7" height="88.8"/>
<rect class="bxa" x="240.0" y="201.2" width="14.7" height="88.8"/>
<rect class="bxa" x="256.7" y="210.6" width="14.7" height="79.4"/>
<rect class="bxa" x="273.3" y="226.4" width="14.7" height="63.6"/>
<rect class="bxa" x="290.0" y="244.4" width="14.7" height="45.6"/>
<rect class="bxa" x="306.7" y="260.8" width="14.7" height="29.2"/>
<rect class="bxa" x="323.3" y="273.2" width="14.7" height="16.8"/>
<rect class="bx" x="340.0" y="281.4" width="14.7" height="8.6"/>
<rect class="bx" x="356.7" y="286.0" width="14.7" height="4.0"/>
<rect class="bx" x="373.3" y="288.4" width="14.7" height="1.6"/>
<rect class="bx" x="390.0" y="289.4" width="14.7" height="0.6"/>
<rect class="bx" x="406.7" y="289.8" width="14.7" height="0.2"/>
<rect class="bx" x="423.3" y="289.9" width="14.7" height="0.1"/>
<path class="ln" d="M40,290 H440"/>
<path class="lo dash" d="M142.0,194 V294"/>
<text class="s ok" x="142" y="310" text-anchor="middle">2.5%</text>
<path class="lo dash" d="M338.0,194 V294"/>
<text class="s ok" x="338" y="310" text-anchor="middle">97.5%</text>
<text class="s ok" x="240" y="328" text-anchor="middle">95% interval</text>
</svg>
<figcaption>Resample the same 500 results many times; the spread of the 10,000 accuracies is the uncertainty, and its middle 95% is the interval.</figcaption>
</figure>

### Permutation Tests

**Permutation tests** assess significance by randomly shuffling labels. Want to know whether two models differ? Randomly swap which predictions belong to Model A vs. B many times. If observed difference lands in top 5% of shuffled distribution, reject null at α = 0.05. Like bootstrap, permutation tests are nonparametric — no distributional assumptions.

## Concentration Inequalities

These bounds tell how far random variable can stray from expected value. They are theoretical backbone of generalization in learning theory — and they show up in ML interviews when talk turns to "why does model generalize?"

**Markov's inequality:** For non-negative X, P(X ≥ a) ≤ E[X]/a. Very loose. Needs almost nothing. **Chebyshev's inequality:** P(|X - μ| ≥ kσ) ≤ 1/k². Uses variance for tighter bound. Still distribution-free.

**Hoeffding's inequality** is workhorse. For n independent bounded random variables in [a, b]: P(|X̄ - μ| ≥ t) ≤ 2·exp(-2nt²/(b-a)²). Probability that sample mean deviates from true mean drops *exponentially* with n.

This gives **PAC (Probably Approximately Correct)** learning bounds directly: with high probability — "probably" — empirical risk stays close to true risk — "approximately correct." Hoeffding tells exactly how many samples you need for chosen confidence. Sub-Gaussian random variables extend exponential tail bounds to unbounded distributions — and many ML quantities (bounded losses, Gaussian noise) are sub-Gaussian.

## Gaussian Mixture Models

**Gaussian Mixture Model** assumes data comes from K Gaussian components. Generative story: pick component k with probability πk (mixing weight), then sample x from N(μk, Σk). Density is P(x) = Σk πk · N(x|μk, Σk). You do not know which component generated each point — that hidden choice is latent variable.

GMMs are fit with **Expectation-Maximization (EM)**. Two alternating steps:

**E-step:** For each data point, compute posterior probability — responsibility — that it belongs to each component: rᵢk = πk·N(xᵢ|μk, Σk) / Σⱼ πⱼ·N(xᵢ|μⱼ, Σⱼ). Bayes' theorem here: prior is mixing weight, likelihood is Gaussian density, posterior is responsibility.

**M-step:** Update each component's parameters using responsibilities as soft weights: μk = (Σᵢ rᵢk·xᵢ) / (Σᵢ rᵢk), and similarly for Σk and πk.

EM is guaranteed to increase or preserve log-likelihood each iteration — it never gets worse. But it can land in local optima, so run it multiple times with different initializations.

GMMs give **soft clustering**: each point gets membership probability for each cluster. K-means is special case of GMM where all covariances are equal and isotropic, then you take hard assignments — argmax instead of soft responsibilities. If you need non-spherical clusters or assignment uncertainty, use GMMs.

## Causal Inference

**Correlation does not imply causation.** Heard it thousand times. Still traps people. Ice cream sales correlate with drowning deaths — hot weather is **confounder** causing both. Spam filter might learn emails from certain domain correlate with spam, but blocking that domain may kill legitimate emails because some third factor drives correlation.

**Simpson's paradox** is sharp example: trend inside subgroups reverses when you combine them. Treatment can look better overall but worse in every subgroup because group sizes and baselines differ. Confounding in action. Fix: condition on confounder, not blindly aggregate.

**Directed Acyclic Graphs (DAGs)** formalize causal relationships. Judea Pearl's **do-calculus** separates observing from intervening: P(Y | do(X=x)) ≠ P(Y | X=x) because "doing" cuts confounder's influence on X. Models trained on observational data learn correlations, not causal effects. Model that learns "lighter → lung cancer" will make terrible interventions. As ML moves into healthcare, policy, and other high-stakes domains, causal reasoning becomes essential.

## Wrap-Up

We started with three emails and confession about dodging probability. We end with toolkit touching almost everything in modern ML.

What we built: Probability gives language of uncertainty. Conditional probability and Bayes' theorem update beliefs — and mixing up P(A|B) with P(B|A) can send innocent people to prison or ruin spam filter. Distributions are assumptions models make whether you notice or not — Bernoulli gives cross-entropy, Gaussian gives MSE, Beta gives conjugate prior. MLE derives loss functions. MAP derives regularization. CLT explains why SGD noise is Gaussian and how batch size changes it. Bayesian inference gives uncertainty quantification. Variational inference powers VAEs. Hypothesis testing keeps you honest about whether improvements are real.

Probability was math I resisted longest. It turned out to be math I use most. If some section felt dense, return after you meet concept again in later chapter — concrete use case makes it click differently.

Spam filter in this section was toy. Principles underneath — updating beliefs with evidence, choosing right distributional assumption, testing whether differences are real — are same ones used in production systems at scale. Math does not change. Parameter count does.

Next: Optimization — machinery that actually finds parameters after you define probabilistic meaning of "good." Everything derived here — loss functions, regularization, ELBO — becomes objective that optimization minimizes. Two sections are meant to be read together.

## Recall

1. In the medical test example (1 in 1,000 prevalence, 99% sensitivity, 95% specificity), what is P(disease | positive), and why so low?
2. Which distribution assumption gives MSE, and which gives binary cross-entropy?
3. How does MAP connect to L2 and L1 regularization?
4. What does the CLT say about mini-batch gradients?
5. What is a p-value, and what is it NOT?

<details><summary>Answers</summary>

1. About 2%. The disease is rare, so the 5% false-positive rate on the huge healthy group gives far more positive tests than the 99% true-positive rate on the tiny sick group. This is the base rate fallacy.
2. Gaussian noise on targets gives MSE. Bernoulli outputs give binary cross-entropy. Both are negative log-likelihoods.
3. MAP adds a log-prior to the log-likelihood. A Gaussian prior on weights gives the L2 penalty (weight decay). A Laplace prior gives the L1 penalty (sparsity).
4. The stochastic gradient is an average over batch_size samples, so it is approximately Gaussian around the true gradient. Its noise variance drops as 1/batch_size.
5. It is the probability of data at least as extreme as observed, assuming H₀ is true: P(data | H₀). It is NOT the probability that H₀ is true, NOT the probability the result happened by chance, and NOT a measure of effect size.

</details>

## Related on BackpropBytes

- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*](../topics/143-prereq-optimization-probability-statistics.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
