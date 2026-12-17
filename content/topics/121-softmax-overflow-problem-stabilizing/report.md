# 121 — Softmax overflow problem, stabilizing softmax and log-space probabilities

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The naive softmax pi_i = exp(x_i) / sum_j exp(x_j) collapses when logits are large: exp overflows to inf and the ratio becomes nan. The fix is the exp-normalize shift identity pi_i = exp(x_i - b) / sum_j exp(x_j - b) for any b, and choosing b = max_i x_i so the largest exponentiated value is exp(0) = 1 and overflow is impossible. Underflow is equally fatal — exp(-1000) = 0 in double, and the division by zero gives nan. The shifted sum is bounded between 1 and n, so it overflows and underflows simultaneously. In log-space, log p_i = x_i - logsumexp(x), where logsumexp(x) = b + log sum_j exp(x_j - b) with the same b = max choice. LSE is not only a stability trick; it is a smooth surrogate for max with m <= LSE(x) <= m + log n. The torch implementation: avoid inf/nan by normalizing first. exp-normalize computes probabilities; logsumexp computes log probabilities — each is the gradient of the other. The stable sigmoid is a two-term LSE, so sigmoid(x) = 1/(1+exp(-x)) or exp(x)/(exp(x)+1), choosing the form where the exponent is negative.

## Deep reads

### Source 1: raw.org — Introduction to the Log-Sum-Exp Trick (Robert Eisele)
**URL:** https://raw.org/book/machine-learning/log-sum-exp-trick
**Author:** Robert Eisele
- "Many models in machine learning and statistics multiply positive quantities like likelihood terms... In finite-precision arithmetic, these products can quickly overflow or underflow. The standard remedy is to work in log-space."
- "LSE(x) := log(sum_i e^{x_i}). For any finite shift a, e^{x_i} = e^a e^{x_i - a}. Hence LSE(x) = a + log(sum_i e^{x_i - a}). This identity is exact."
- "Choose m = max_i x_i. Then each shifted exponent satisfies x_i - m <= 0, so 0 < e^{x_i - m} <= 1, and at least one term is e^0 = 1."
- "The shifted sum is bounded: 1 <= sum_i e^{x_i - m} <= n. So it cannot overflow, and it cannot underflow to zero because one term is exactly 1."
- "With x = <1000, 999, 998>, e^{1000} overflows in double precision. With x = <-1000, -1001>, both exponentials underflow to zero: log(0+0) = -inf."
- "Softmax and Log-Softmax: p_i = e^{x_i}/sum_j e^{x_j}, log p_i = x_i - LSE(x). With m = max_j x_j, p_i = e^{x_i-m}/sum_j e^{x_j-m}."
- "Attention Normalization: In scaled dot-product attention, one query produces a score vector s over T keys. Directly computing e^{s_j} can overflow when logits are large, so we use the max-shift form."

### Source 2: gregorygundersen.com — The Log-Sum-Exp Trick (Gregory Gunderson)
**URL:** https://gregorygundersen.com/blog/2020/02/09/log-sum-exp
**Author:** Gregory Gunderson
- "Since each x_n is a log probability which may be very large, and either negative or positive, then exponentiating might result in under- or overflow respectively."
- "y = log(sum_n exp(x_n)) ... e^y = e^c sum_n exp(x_n - c) ... y = c + log sum_n exp(x_n - c)."
- "If we set c = max{x_1, ..., x_N}, we ensure that the largest positive exponentiated term is exp(0) = 1."
- ">>> x = np.array([1000, 1000, 1000]); np.exp(x) = array([inf, inf, inf]). Clearly, normalizing x as in (3) is impossible with its current values."
- ">>> x = np.array([-1000, -1000, -1000]); np.exp(x) = array([0., 0., 0.]). This trick still works: np.exp(x - logsumexp(x)) = array([0.33333333, 0.33333333, 0.33333333])."

### Source 3: timvieira.github.io — Exp-Normalize Trick (Tim Vieira)
**URL:** https://timvieira.github.io/blog/exp-normalize-trick
**Author:** Tim Vieira
- "The exp-normalize trick leverages the following identity to avoid numerical overflow. For any b in R: pi_i = exp(x_i - b) / sum_j exp(x_j - b)."
- "A reasonable choice is b = max_{i=1..n} x_i. With this choice, overflow due to exp is impossible — the largest number exponentiated after shifting is 0."
- "The naive implementation is terrible when there are large numbers! >>> x = np.array([1, -10, 1000]); np.exp(x)/np.exp(x).sum() → RuntimeWarning: overflow encountered in exp; RuntimeWarning: invalid value encountered in true_divide; Out: array([0., 0., nan])."
- "log pi_i = x_i - logsumexp(x), where logsumexp(x) = b + log sum_j exp(x_j - b)."
- "Exp-normalize is the gradient of log-sum-exp. So you probably need to know both tricks! If what you want to remain in log-space, that is, compute log(pi), you should use logsumexp."
- "Numerically stable sigmoid function: sigmoid(x) = 1/(1+exp(-x)) = exp(x)/(exp(x)+1) — each version covers an extreme case: x=infty and x=-infty, respectively."

## The single fact

**The max-shift identity**: b = max_i x_i bounds all exponentiated terms to (0, 1], so softmax/log-softmax never overflows to inf or underflows to zero, and gives a stable LSE at no extra cost.

## Source list

1. `raw-lse.md` — LSE definition and shifted form, softmax/log-softmax, LSE as max-plus-correction, attention normalization
2. `gunderson-lse.md` — LSE shift identity, max trick, logsumexp code, overflow/underflow examples
3. `vieira-expnorm.md` — shift-invariant exp-normalize, stable sigmoid, log vs probability space
