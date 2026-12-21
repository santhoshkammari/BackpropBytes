# 104 — Uncertainty & frontier topics

**Part:** Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The last stop of the probabilistic section. Everything before this gave us a posterior in principle: graphical models, MCMC, variational inference, latent-variable and sequential models, probabilistic programming, Gaussian processes. Here we ask what that posterior is *for* in a deep network, how we can get honest uncertainty even when we have no posterior at all, what a model with infinitely many parameters looks like, and what a generalization certificate actually certifies.

Five pieces, plus the wrap-up:

- **Bayesian deep learning / Bayesian neural networks** - a distribution over weights, and the four approximations people actually use.
- **Uncertainty quantification** - aleatoric vs epistemic, calibration, what breaks under distribution shift.
- **Conformal prediction** - finite-sample coverage with no model and no distribution assumptions.
- **Bayesian nonparametrics** (L2) - Dirichlet process, Chinese restaurant process, Indian buffet process, hierarchical DP.
- **PAC-Bayes bounds** (L2) - generalization from KL(Q‖P), not from parameter count.
- **Wrap-up** - these are not four competitors; they answer four different questions.

The L2 items are the advanced/optional tier of the syllabus: you can use this section without them, but they are what makes the rest cohere.

## Deep reads

### Bayesian deep learning & BNNs

**Source 1: Blundell et al. (2015), Weight Uncertainty in Neural Networks**
**URL:** https://arxiv.org/abs/1505.05424
- Bayes by Backprop: Gaussian q per weight, reparameterized samples, ELBO objective.
- Compression-cost reading of the regularizer. [checked]

**Source 2: Gal & Ghahramani (2016), Dropout as a Bayesian Approximation**
**URL:** https://arxiv.org/abs/1506.02142
- Dropout at test time = approximate inference in a deep GP.
- Predictive mean and variance from T stochastic passes. [checked]

**Source 3: Daxberger et al. (2021), Laplace Redux**
**URL:** https://arxiv.org/abs/2106.14806
- Post-hoc Gaussian at the MAP; GGN/Hessian variants; last-layer is cheap.
- `laplace` library for PyTorch. [checked]

**Source 4: Izmailov et al. (2021), What Are Bayesian Neural Network Posteriors Really Like?**
**URL:** https://arxiv.org/abs/2104.14421
- Full-batch HMC as the reference; deep ensembles surprisingly close.
- Cold-posterior effect largely an artifact of data augmentation. [checked]

**Source 5: Wilson & Izmailov (2020), Bayesian Deep Learning and a Probabilistic Perspective of Generalization**
**URL:** https://arxiv.org/abs/2002.08791
- The point of Bayes is marginalization, not a single weight setting.
- Deep ensembles as approximate Bayesian marginalization. [checked]

**Source 6: Wenzel et al. (2020), How Good is the Bayes Posterior in Deep Neural Networks Really?**
**URL:** https://arxiv.org/abs/2002.02405
- Tempered ("cold") posteriors can beat the exact Bayes posterior on prediction.
- Raises the question of what accurate posterior inference is even for. [checked]

**Source 7: Lakshminarayanan et al. (2017), Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles**
**URL:** https://arxiv.org/abs/1612.01474
- Proper scoring rule + adversarial training + M independently trained nets.
- Strong calibration without any Bayesian machinery. [checked]

**Source 8: Maddox et al. (2019), SWAG**
**URL:** https://arxiv.org/abs/1902.02476
- Gaussian fitted to SGD iterates: SWA mean plus low-rank and diagonal covariance.
- Cheap alternative to VI/Laplace. [checked]

### Uncertainty quantification

**Source 9: Kendall & Gal (2017), What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?**
**URL:** https://arxiv.org/abs/1703.04977
- Aleatoric = observation noise; epistemic = model uncertainty.
- Heteroscedastic aleatoric variance learned per input; epistemic from Bayesian weights. [checked]

**Source 10: Guo et al. (2017), On Calibration of Modern Neural Networks**
**URL:** https://arxiv.org/abs/1706.04599
- Modern nets are miscalibrated (usually overconfident); ECE; temperature scaling often best. [checked]

**Source 11: Ovadia et al. (2019), Can You Trust Your Model's Uncertainty?**
**URL:** https://arxiv.org/abs/1906.02530
- Large benchmark under dataset shift: accuracy and calibration both degrade.
- Ensembles that marginalize over models come out strongest. [checked]

**Source 12: Abdar et al. (2021), A Review of Uncertainty Quantification in Deep Learning**
**URL:** https://arxiv.org/abs/2011.06225
- Taxonomy of UQ methods, applications, open challenges. [checked]

### Conformal prediction

**Source 13: Angelopoulos & Bates (2021), A Gentle Introduction to Conformal Prediction**
**URL:** https://arxiv.org/abs/2107.07511
- Split conformal algorithm, coverage theorem, score design, CQR code.
- Extensions: shift, time series, outliers, abstention. [checked]

**Source 14: Fontana, Zeni & Vantini (2023), Conformal Prediction: a Unified Review**
**URL:** https://arxiv.org/abs/2005.07972
- Theory plus the newer developments; published in Bernoulli. [checked]

**Source 15: Romano, Patterson & Candès (2019), Conformalized Quantile Regression**
**URL:** https://arxiv.org/abs/1905.03222
- Quantile regression gives adaptive width; conformal fixes its finite-sample coverage. [checked]

**Source 16: Barber, Candès, Ramdas & Tibshirani (2020), The limits of distribution-free conditional predictive inference**
**URL:** https://arxiv.org/abs/1903.04684
- Marginal coverage is not conditional coverage; exact conditional coverage is impossible distribution-free.
- Approximate conditional coverage is essentially no better than marginal with αδ. [checked]

**Source 17: Gibbs & Candès (2021), Adaptive Conformal Inference Under Distribution Shift**
**URL:** https://arxiv.org/abs/2106.00170
- Online α update: α_{t+1} = α_t + γ(α − err_t).
- Long-run coverage without exchangeability. [checked]

**Source 18: Angelopoulos, Bates, Fisch, Lei & Schuster (2022), Conformal Risk Control**
**URL:** https://arxiv.org/abs/2208.02814
- Coverage generalizes to any monotone loss: FNR, graph distance, token F1. [checked]

**Source 19: Barber, Candès, Ramdas & Tibshirani (2022), Conformal Prediction Beyond Exchangeability**
**URL:** https://arxiv.org/abs/2202.13415
- Weighted quantiles for drift; coverage loss bounded by a data-dependence term. [checked]

**Source 20: Vovk, Gammerman & Shafer (2005), Algorithmic Learning in a Random World**
**URL:** https://link.springer.com/book/10.1007/b106715
- The origin book; exchangeability as the only assumption. [checked]

### Bayesian nonparametrics

**Source 21: Ferguson (1973), A Bayesian Analysis of Some Nonparametric Problems**
**URL:** https://projecteuclid.org/journals/annals-of-statistics/volume-1/issue-2/A-Bayesian-Analysis-of-Some-Nonparametric-Problems/10.1214/aos/1176342360.full
- Dirichlet process introduced; finite-dimensional distributions are Dirichlet. [checked]

**Source 22: Sethuraman (1994), A Constructive Definition of Dirichlet Priors**
**URL:** https://projecteuclid.org/journals/statistica-sinica/volume-4/issue-2/A-constructive-definition-of-Dirichlet-priors/10.1214/ss/1177010110.full
- Stick-breaking construction: β_k ~ Beta(1, α), π_k = β_k Π(1 − β_j). [checked]

**Source 23: Gershman & Blei (2012), A Tutorial on Bayesian Nonparametric Models**
**URL:** https://arxiv.org/abs/1106.2697
- CRP, DP mixtures, IBP, hierarchical models; why "nonparametric" means growing representation. [checked]

**Source 24: Griffiths & Ghahramani (2011), The Indian Buffet Process: An Introduction and Review**
**URL:** https://www.jmlr.org/papers/volume12/griffiths11a/griffiths11a.pdf
- Binary latent feature matrices with unbounded columns; Poisson(α) and α/i new dishes. [checked]

**Source 25: Teh, Jordan, Beal & Blei (2006), Hierarchical Dirichlet Processes**
**URL:** https://doi.org/10.1198/016214506000000302
- Groups of grouped data: child DPs share the atoms of a parent DP. [checked]

### PAC-Bayes

**Source 26: McAllester (1999), PAC-Bayesian Model Averaging**
**URL:** https://doi.org/10.1145/307400.307435
- The original bound for a posterior Q over hypotheses, relative to a prior P. [checked]

**Source 27: McAllester (2013), A PAC-Bayesian Tutorial with a Dropout Bound**
**URL:** https://arxiv.org/abs/1307.2118
- Clean derivation of the bound and a worked dropout example. [checked]

**Source 28: Dziugaite & Roy (2017), Computing Nonvacuous Generalization Bounds for Deep Networks**
**URL:** https://arxiv.org/abs/1703.11008
- First nonvacuous numerical PAC-Bayes bounds for deep nets with millions of parameters.
- Optimizing the bound is part of training. [checked]

**Source 29: Pérez-Ortiz, Rivasplata, Shawe-Taylor & Szepesvári (2021), Tighter Risk Certificates for Neural Networks**
**URL:** https://arxiv.org/abs/2007.12911
- kl-form bounds, data-dependent priors, much tighter certificates; model selection. [checked]

**Source 30: Alquier (2024), User-friendly introduction to PAC-Bayes bounds**
**URL:** https://arxiv.org/abs/2110.11216
- The best entry point: change of measure, Catoni's localization, why KL appears. [checked]

**Source 31: Hellström, Durisi, Guedj & Raginsky (2023), Generalization Bounds: Perspectives from Information Theory and PAC-Bayes**
**URL:** https://arxiv.org/abs/2309.04381
- Unified treatment of PAC-Bayes and information-theoretic (CMI) bounds. [checked]

### Frontier / LLM uncertainty

**Source 32: Kuhn, Gal & Farquhar (2023), Semantic Uncertainty**
**URL:** https://arxiv.org/abs/2302.09664
- Semantic entropy: cluster generated sentences by meaning before taking entropy. [checked]

**Source 33: Kadavath et al. (2022), Language Models (Mostly) Know What They Know**
**URL:** https://arxiv.org/abs/2207.05221
- P(True) and P(IK) self-evaluation; calibration of LLM confidence. [checked]

**Source 34: Quach et al. (2024), Conformal Language Modeling**
**URL:** https://arxiv.org/abs/2306.10193
- Conformal prediction for free-form generation, with a stopping rule. [checked]

---

## 1. Bayesian deep learning

A network is a function f_W. Standard training returns one W. Bayesian training returns a distribution:

p(W | D) = p(D | W) p(W) / p(D),   p(y* | x*, D) = ∫ p(y* | x*, W) p(W | D) dW.

The integral is the whole point: it averages every plausible network, so disagreement between them shows up as predictive spread. Wilson and Izmailov put it well - the distinguishing property of Bayes is marginalization, not a single distinguished weight setting. A point estimate can be accurate and still have no way to say "I have never seen this".

Why it is hard: a ResNet has tens of millions of weights, the normalizer p(D) is an integral over all of them, and the posterior is multimodal and has symmetry (permuting neurons gives the same function). Nobody does the full thing in production.

The four approximations that matter, in increasing cost:

1. **Variational inference (Bayes by Backprop).** Choose a family q_φ(W), maximize the ELBO

   E_{W~q}[log p(D | W)] − KL(q(W) ‖ p(W)).

   With a mean-field Gaussian q and the reparameterization W = μ + σ ⊙ ε, ε ~ N(0, I), gradients flow through the sampling. You store two numbers per weight and the loss has an extra KL term. Training is roughly twice as expensive as a point estimate, and the mean-field family is unimodal, so you get a local picture only.

2. **Monte Carlo dropout.** Keep dropout on at test time and run the same input T times. Mean = prediction, std = uncertainty. Gal and Ghahramani showed this is approximate variational inference in a deep Gaussian process. Nearly free if the network already uses dropout; the quality depends on dropout rate and placement, and it can still be overconfident out of distribution.

3. **Laplace approximation.** Train normally, then fit a Gaussian at the MAP:

   p(W | D) ≈ N(W_MAP, H⁻¹),   H = −∇² log p(D | W)|_{W_MAP}.

   The inverse Hessian is the covariance. Full Hessians are impossible, so in practice: the generalized Gauss-Newton approximation H ≈ Jᵀ H_lik J, and then diagonal, Kronecker-factored (KFAC), low-rank, or last-layer-only versions. The last-layer version is the cheapest useful one and often enough for calibration. It fails when the posterior is genuinely multimodal - one Gaussian around one summit misses the other valleys.

4. **Deep ensembles / SWAG / HMC.** Deep ensembles train M (often 5) independent networks from different initializations and average their predictive distributions. They have no Bayesian justification on paper but are hard to beat in practice, and Wilson and Izmailov argue they approximate Bayesian marginalization over modes. SWAG fits a Gaussian to the SGD trajectory (SWA mean plus low-rank and diagonal covariance). HMC is the reference, at thousands of times the cost.

What the HMC reference actually showed (Izmailov et al. 2021): BNNs can give significant gains over standard training and deep ensembles; one long chain is comparable to many short ones; tempering is not needed for near-optimal performance, and the cold-posterior effect is largely an artifact of data augmentation; the BMA is robust to prior scale; BNNs generalize surprisingly poorly under domain shift; and deep ensembles' predictive distributions are closer to HMC than standard VI, about as close as SGLD.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: a point estimate is one number for a weight, w = 0.8, giving one tight cluster of predictions. Right: a Bayesian weight is a bell curve q(w) with mean mu and spread sigma; sampling many weights spreads the predictions.">
<defs><marker id="t104d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t104d1o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one weight: a number or a distribution</text>
<path class="ln" d="M30,110 L200,110"/>
<circle class="fa" cx="115" cy="110" r="5"/>
<text class="s m" x="115" y="90" text-anchor="middle">point estimate</text>
<text class="mono ac" x="115" y="132" text-anchor="middle">w = 0.8</text>
<path class="la" d="M205,105 L250,105" marker-end="url(#t104d1a)"/>
<path class="ln" d="M260,110 L450,110"/>
<path class="la" d="M265.0,109.8 L268.0,109.7 L271.0,109.6 L274.0,109.5 L277.0,109.2 L280.0,108.9 L283.0,108.5 L286.0,108.0 L289.0,107.3 L292.0,106.4 L295.0,105.3 L298.0,103.9 L301.0,102.1 L304.0,100.1 L307.0,97.6 L310.0,94.8 L313.0,91.6 L316.0,87.9 L319.0,83.9 L322.0,79.6 L325.0,75.1 L328.0,70.3 L331.0,65.6 L334.0,60.9 L337.0,56.5 L340.0,52.4 L343.0,48.9 L346.0,46.0 L349.0,43.8 L352.0,42.5 L355.0,42.0 L358.0,42.5 L361.0,43.8 L364.0,46.0 L367.0,48.9 L370.0,52.4 L373.0,56.5 L376.0,60.9 L379.0,65.6 L382.0,70.3 L385.0,75.1 L388.0,79.6 L391.0,83.9 L394.0,87.9 L397.0,91.6 L400.0,94.8 L403.0,97.6 L406.0,100.1 L409.0,102.1 L412.0,103.9 L415.0,105.3 L418.0,106.4 L421.0,107.3 L424.0,108.0 L427.0,108.5 L430.0,108.9 L433.0,109.2 L436.0,109.5 L439.0,109.6 L442.0,109.7 L445.0,109.8"/>
<path class="ln dash" d="M355,110 V46"/>
<text class="mono ac" x="355" y="132" text-anchor="middle">mu</text>
<path class="lo" d="M355,146 L381,146" marker-end="url(#t104d1o)"/>
<text class="s ok" x="368" y="164" text-anchor="middle">sigma</text>
<text class="s m" x="425" y="80">q(w)</text>
<path class="gr" d="M20,205 L220,205"/>
<text class="s m" x="20" y="175">prediction: one answer</text>
<circle class="fa" cx="112" cy="205" r="3"/>
<circle class="fa" cx="118" cy="205" r="3"/>
<circle class="fa" cx="121" cy="205" r="3"/>
<circle class="fa" cx="115" cy="205" r="3"/>
<circle class="fa" cx="119" cy="205" r="3"/>
<circle class="fa" cx="114" cy="205" r="3"/>
<path class="gr" d="M260,205 L460,205"/>
<text class="s m" x="260" y="175">prediction: a distribution</text>
<circle class="fa" cx="290" cy="205" r="3"/>
<circle class="fa" cx="310" cy="205" r="3"/>
<circle class="fa" cx="330" cy="205" r="3"/>
<circle class="fa" cx="350" cy="205" r="3"/>
<circle class="fa" cx="375" cy="205" r="3"/>
<circle class="fa" cx="400" cy="205" r="3"/>
<circle class="fa" cx="430" cy="205" r="3"/>
<text class="s m" x="240" y="240" text-anchor="middle">sampling many w turns one answer into a spread</text>
</svg>
<figcaption>A point weight gives one answer; a posterior over weights gives a spread of answers.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Different posterior approximations along one axis from cheap to faithful: MC dropout and mean-field VI at the cheap end, Laplace and SWAG in the middle, deep ensembles and HMC at the faithful end.">
<text class="h" x="20" y="22">approximating the weight posterior</text>
<text class="s m" x="20" y="50">HMC = gold standard</text>
<path class="ln" d="M50,190 L450,190"/>
<text class="s m" x="50" y="212">cheap</text>
<text class="s m" x="450" y="212" text-anchor="end">faithful</text>
<circle class="fa" cx="85" cy="190" r="4"/>
<path class="gr" d="M85,186 L85,142"/>
<text class="s" x="85" y="130" text-anchor="middle">MC dropout</text>
<circle class="fa" cx="145" cy="190" r="4"/>
<path class="gr" d="M145,186 L145,97"/>
<text class="s" x="145" y="85" text-anchor="middle">mean-field VI</text>
<circle class="fa" cx="230" cy="190" r="4"/>
<path class="gr" d="M230,186 L230,142"/>
<text class="s" x="230" y="130" text-anchor="middle">Laplace</text>
<circle class="fa" cx="288" cy="190" r="4"/>
<path class="gr" d="M288,186 L288,97"/>
<text class="s" x="288" y="85" text-anchor="middle">SWAG</text>
<circle class="fa" cx="360" cy="190" r="4"/>
<path class="gr" d="M360,186 L360,142"/>
<text class="s" x="360" y="130" text-anchor="middle">deep ensembles</text>
<circle class="fa" cx="428" cy="190" r="4"/>
<path class="gr" d="M428,186 L428,97"/>
<text class="s" x="428" y="85" text-anchor="middle">HMC</text>
<text class="s m" x="20" y="244">Bayes by Backprop is mean-field VI on the weights</text>
</svg>
<figcaption>Every method buys posterior fidelity with compute; the cheap end is often enough for calibration.</figcaption>
</figure>

The honest summary for practice: if you need uncertainty tomorrow, use an ensemble; if you need it cheap, use MC dropout or a last-layer Laplace; if you need to understand what the posterior is, use HMC on a small problem.

## 2. Uncertainty quantification

Two kinds of uncertainty, and they behave differently:

- **Aleatoric** (data uncertainty): noise in the measurement or the label. A blurry X-ray is blurry no matter how many doctors look at it. It is learned as an input-dependent variance (heteroscedastic regression) and it does not shrink with more data.
- **Epistemic** (model uncertainty): ignorance about the weights or the model class. It shrinks as data arrives, and it is what a posterior, ensemble or Bayesian layer is supposed to capture.

The decomposition is just the law of total variance:

Var(y | x) = E_W[Var(y | W, x)] + Var_W[E(y | W, x)].
             \_______aleatoric_____/   \____epistemic____/

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Left: aleatoric uncertainty is noise around the true curve; the band keeps the same width however much data you add. Right: epistemic uncertainty is ignorance about the curve; the band is narrow where data cluster and wide away from them, and shrinks with more data.">
<text class="h" x="20" y="22">two kinds of uncertainty</text>
<text class="h" x="120" y="48" text-anchor="middle">aleatoric</text>
<text class="s m" x="120" y="66" text-anchor="middle">noise in y: stays</text>
<path class="ln" d="M30,230 L220,230"/>
<path class="ln" d="M30,60 L30,230"/>
<path class="fa" d="M30.0,174.0 L34.0,172.2 L38.0,170.4 L42.0,168.6 L46.0,166.8 L50.0,165.0 L54.0,163.2 L58.0,161.4 L62.0,159.6 L66.0,157.8 L70.0,156.0 L74.0,154.2 L78.0,152.4 L82.0,150.6 L86.0,148.8 L90.0,147.0 L94.0,145.2 L98.0,143.4 L102.0,141.6 L106.0,139.8 L110.0,138.0 L114.0,136.2 L118.0,134.4 L122.0,132.6 L126.0,130.8 L130.0,129.0 L134.0,127.2 L138.0,125.4 L142.0,123.6 L146.0,121.8 L150.0,120.0 L154.0,118.2 L158.0,116.4 L162.0,114.6 L166.0,112.8 L170.0,111.0 L174.0,109.2 L178.0,107.4 L182.0,105.6 L186.0,103.8 L190.0,102.0 L194.0,100.2 L198.0,98.4 L202.0,96.6 L206.0,94.8 L210.0,93.0 L214.0,91.2 L218.0,89.4 L218.0,121.4 L214.0,123.2 L210.0,125.0 L206.0,126.8 L202.0,128.6 L198.0,130.4 L194.0,132.2 L190.0,134.0 L186.0,135.8 L182.0,137.6 L178.0,139.4 L174.0,141.2 L170.0,143.0 L166.0,144.8 L162.0,146.6 L158.0,148.4 L154.0,150.2 L150.0,152.0 L146.0,153.8 L142.0,155.6 L138.0,157.4 L134.0,159.2 L130.0,161.0 L126.0,162.8 L122.0,164.6 L118.0,166.4 L114.0,168.2 L110.0,170.0 L106.0,171.8 L102.0,173.6 L98.0,175.4 L94.0,177.2 L90.0,179.0 L86.0,180.8 L82.0,182.6 L78.0,184.4 L74.0,186.2 L70.0,188.0 L66.0,189.8 L62.0,191.6 L58.0,193.4 L54.0,195.2 L50.0,197.0 L46.0,198.8 L42.0,200.6 L38.0,202.4 L34.0,204.2 L30.0,206.0 Z" opacity="0.14"/>
<path class="la" d="M30.0,190.0 L34.0,188.2 L38.0,186.4 L42.0,184.6 L46.0,182.8 L50.0,181.0 L54.0,179.2 L58.0,177.4 L62.0,175.6 L66.0,173.8 L70.0,172.0 L74.0,170.2 L78.0,168.4 L82.0,166.6 L86.0,164.8 L90.0,163.0 L94.0,161.2 L98.0,159.4 L102.0,157.6 L106.0,155.8 L110.0,154.0 L114.0,152.2 L118.0,150.4 L122.0,148.6 L126.0,146.8 L130.0,145.0 L134.0,143.2 L138.0,141.4 L142.0,139.6 L146.0,137.8 L150.0,136.0 L154.0,134.2 L158.0,132.4 L162.0,130.6 L166.0,128.8 L170.0,127.0 L174.0,125.2 L178.0,123.4 L182.0,121.6 L186.0,119.8 L190.0,118.0 L194.0,116.2 L198.0,114.4 L202.0,112.6 L206.0,110.8 L210.0,109.0 L214.0,107.2 L218.0,105.4"/>
<circle class="fw" cx="46" cy="188.8" r="3"/>
<circle class="fw" cx="52" cy="168.1" r="3"/>
<circle class="fw" cx="57" cy="187.85" r="3"/>
<circle class="fw" cx="62" cy="168.6" r="3"/>
<circle class="fw" cx="67" cy="185.35" r="3"/>
<circle class="fw" cx="72" cy="161.1" r="3"/>
<circle class="fw" cx="77" cy="173.85" r="3"/>
<circle class="fw" cx="82" cy="153.6" r="3"/>
<circle class="fw" cx="87" cy="173.35" r="3"/>
<circle class="fw" cx="92" cy="157.1" r="3"/>
<circle class="fw" cx="97" cy="171.85" r="3"/>
<circle class="fw" cx="102" cy="148.6" r="3"/>
<circle class="fw" cx="107" cy="161.35" r="3"/>
<text class="h" x="360" y="48" text-anchor="middle">epistemic</text>
<text class="s m" x="360" y="66" text-anchor="middle">ignorance about w: shrinks</text>
<path class="ln" d="M260,230 L450,230"/>
<path class="ln" d="M260,60 L260,230"/>
<path class="fa" d="M260.0,153.1 L264.0,153.0 L268.0,152.9 L272.0,152.7 L276.0,152.6 L280.0,152.5 L284.0,152.4 L288.0,152.3 L292.0,152.1 L296.0,152.0 L300.0,151.9 L304.0,151.8 L308.0,151.7 L312.0,151.5 L316.0,151.4 L320.0,151.3 L324.0,151.2 L328.0,151.1 L332.0,150.9 L336.0,150.8 L340.0,150.7 L344.0,150.6 L348.0,150.5 L352.0,150.3 L356.0,149.8 L360.0,147.9 L364.0,146.0 L368.0,144.1 L372.0,142.3 L376.0,140.4 L380.0,138.5 L384.0,136.6 L388.0,134.7 L392.0,132.9 L396.0,131.0 L400.0,129.1 L404.0,127.2 L408.0,125.3 L412.0,123.5 L416.0,121.6 L420.0,119.7 L424.0,117.8 L428.0,115.9 L432.0,114.1 L436.0,112.2 L440.0,110.3 L444.0,108.4 L448.0,106.5 L448.0,159.5 L444.0,159.6 L440.0,159.7 L436.0,159.8 L432.0,159.9 L428.0,160.1 L424.0,160.2 L420.0,160.3 L416.0,160.4 L412.0,160.5 L408.0,160.7 L404.0,160.8 L400.0,160.9 L396.0,161.0 L392.0,161.1 L388.0,161.3 L384.0,161.4 L380.0,161.5 L376.0,161.6 L372.0,161.7 L368.0,161.9 L364.0,162.0 L360.0,162.1 L356.0,162.2 L352.0,163.7 L348.0,165.5 L344.0,167.4 L340.0,169.3 L336.0,171.2 L332.0,173.1 L328.0,174.9 L324.0,176.8 L320.0,178.7 L316.0,180.6 L312.0,182.5 L308.0,184.3 L304.0,186.2 L300.0,188.1 L296.0,190.0 L292.0,191.9 L288.0,193.7 L284.0,195.6 L280.0,197.5 L276.0,199.4 L272.0,201.3 L268.0,203.1 L264.0,205.0 L260.0,206.9 Z" opacity="0.14"/>
<path class="la" d="M260.0,180.0 L264.0,179.0 L268.0,178.0 L272.0,177.0 L276.0,176.0 L280.0,175.0 L284.0,174.0 L288.0,173.0 L292.0,172.0 L296.0,171.0 L300.0,170.0 L304.0,169.0 L308.0,168.0 L312.0,167.0 L316.0,166.0 L320.0,165.0 L324.0,164.0 L328.0,163.0 L332.0,162.0 L336.0,161.0 L340.0,160.0 L344.0,159.0 L348.0,158.0 L352.0,157.0 L356.0,156.0 L360.0,155.0 L364.0,154.0 L368.0,153.0 L372.0,152.0 L376.0,151.0 L380.0,150.0 L384.0,149.0 L388.0,148.0 L392.0,147.0 L396.0,146.0 L400.0,145.0 L404.0,144.0 L408.0,143.0 L412.0,142.0 L416.0,141.0 L420.0,140.0 L424.0,139.0 L428.0,138.0 L432.0,137.0 L436.0,136.0 L440.0,135.0 L444.0,134.0 L448.0,133.0"/>
<circle class="fa" cx="327" cy="160.25" r="3"/>
<circle class="fa" cx="337" cy="161.75" r="3"/>
<circle class="fa" cx="347" cy="163.25" r="3"/>
<circle class="fa" cx="357" cy="153.75" r="3"/>
<circle class="fa" cx="367" cy="155.25" r="3"/>
<circle class="fa" cx="377" cy="145.75" r="3"/>
<circle class="fa" cx="385" cy="144.75" r="3"/>
<text class="mono s" x="240" y="268" text-anchor="middle">Var(y | x) = E_w[Var(y | w, x)] + Var_w[E(y | w, x)]</text>
<text class="s wa" x="178" y="290" text-anchor="middle">aleatoric</text>
<text class="s ac" x="390" y="290" text-anchor="middle">epistemic</text>
</svg>
<figcaption>Data noise keeps its width; ignorance about the model is widest where there is no data.</figcaption>
</figure>

A probability is **calibrated** if, among all predictions made with confidence p, a fraction p is correct: P(correct | confidence = p) = p. Modern deep nets are usually overconfident (Guo et al. 2017). The scalar summary is expected calibration error:

ECE = Σ_m (|B_m| / n) · |acc(B_m) − conf(B_m)|,

over M confidence bins B_m. Temperature scaling divides the logits by a single T learned on validation data: p = softmax(z / T). One parameter, often the best of the post-hoc fixes. But calibration is not enough: a calibrated model can still be uselessly vague, and a sharp model can be confidently wrong.

Use proper scoring rules (negative log-likelihood, Brier score) to compare predictive distributions - they reward calibration and sharpness together. Accuracy alone says nothing about the quality of the probabilities.

Under dataset shift everything degrades: Ovadia et al. found accuracy and calibration both fall as shift grows, post-hoc calibration does not save you, and methods that marginalize over models (ensembles) are the most robust. For a deployed system, report calibration curves and NLL at several shift levels, not one clean-test number.

## 3. Conformal prediction

The setting: n calibration points (X_i, Y_i) and a new point (X_{n+1}, Y_{n+1}), all exchangeable - a weaker assumption than i.i.d. Pick any nonconformity score s(x, y), larger when the prediction is worse. Compute the calibration scores s_i = s(X_i, Y_i), sort them, and take

q̂ = the ⌈(n+1)(1−α)⌉-th smallest score (equivalently the ⌈(n+1)(1−α)⌉/n empirical quantile),

then predict C(x) = {y : s(x, y) ≤ q̂}.

**Theorem (Vovk, Gammerman & Saunders).** If the n+1 points are exchangeable, then

P(Y_{n+1} ∈ C(X_{n+1})) ≥ 1 − α.

With continuous scores you also get the upper bound P ≤ 1 − α + 1/(n+1). This is finite-sample, distribution-free and model-agnostic: the model may be a neural net, a linear regression, or a random guess, and the data may be anything, as long as exchangeability holds.

Why it works: among the n+1 exchangeable scores, the rank of the test score is uniform on {1, …, n+1}. The threshold is chosen so that the test score is below it with probability at least 1−α. Exchangeability, not independence, is what makes the ranks uniform.

The guarantee is cheap; the *usefulness* is all in the score. Classification: s = 1 − softmax(true class), giving sets {y : softmax(y) ≥ 1 − q̂}. Regression: s = |y − ŷ|, giving a fixed-width interval. Conformalized quantile regression: fit lower/upper quantile models, use s = max(q̂_lo(x) − y, y − q̂_hi(x)), and conformalize - the interval then adapts its width to x while keeping coverage.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Twenty calibration scores sorted from small to large. With alpha = 0.1 the threshold is the 19th smallest, about 12. For a new point predicted at 130 the interval is 130 plus or minus 12, from 118 to 142.">
<text class="h" x="20" y="22">split conformal: sort the scores, read the quantile</text>
<rect class="bx" x="30" y="192" width="14" height="8" rx="2"/>
<rect class="bx" x="51" y="190" width="14" height="10" rx="2"/>
<rect class="bx" x="72" y="189" width="14" height="11" rx="2"/>
<rect class="bx" x="93" y="187" width="14" height="13" rx="2"/>
<rect class="bx" x="114" y="185" width="14" height="15" rx="2"/>
<rect class="bx" x="135" y="182" width="14" height="18" rx="2"/>
<rect class="bx" x="156" y="178" width="14" height="22" rx="2"/>
<rect class="bx" x="177" y="175" width="14" height="25" rx="2"/>
<rect class="bx" x="198" y="172" width="14" height="28" rx="2"/>
<rect class="bx" x="219" y="167" width="14" height="33" rx="2"/>
<rect class="bx" x="240" y="164" width="14" height="36" rx="2"/>
<rect class="bx" x="261" y="158" width="14" height="42" rx="2"/>
<rect class="bx" x="282" y="154" width="14" height="46" rx="2"/>
<rect class="bx" x="303" y="148" width="14" height="52" rx="2"/>
<rect class="bx" x="324" y="143" width="14" height="57" rx="2"/>
<rect class="bx" x="345" y="136" width="14" height="64" rx="2"/>
<rect class="bx" x="366" y="130" width="14" height="70" rx="2"/>
<rect class="bx" x="387" y="122" width="14" height="78" rx="2"/>
<rect class="bxw" x="408" y="105" width="14" height="95" rx="2"/>
<rect class="bx" x="429" y="80" width="14" height="120" rx="2"/>
<path class="ln" d="M24,200 L460,200"/>
<text class="s m" x="30" y="222">s(1) smallest</text>
<text class="s m" x="455" y="222" text-anchor="end">largest</text>
<text class="s wa" x="415" y="72" text-anchor="middle">q-hat</text>
<path class="lw" d="M415,76 L415,62"/>
<text class="s wa" x="415" y="55" text-anchor="middle">19th of 20</text>
<text class="s" x="20" y="262">new patient, y-hat = 130:</text>
<path class="ln" d="M60,300 L460,300"/>
<path class="ln" d="M60,300 L60,306"/>
<text class="s m" x="60" y="322" text-anchor="middle">110</text>
<path class="ln" d="M140,300 L140,306"/>
<text class="s m" x="140" y="322" text-anchor="middle">118</text>
<path class="ln" d="M260,300 L260,306"/>
<text class="s m" x="260" y="322" text-anchor="middle">130</text>
<path class="ln" d="M380,300 L380,306"/>
<text class="s m" x="380" y="322" text-anchor="middle">142</text>
<path class="ln" d="M460,300 L460,306"/>
<text class="s m" x="460" y="322" text-anchor="middle">150</text>
<path class="lo" d="M140,288 H380 M140,282 V294 M380,282 V294"/>
<circle class="fa" cx="260" cy="288" r="4"/>
<text class="s ac" x="260" y="276" text-anchor="middle">130 ± 12</text>
</svg>
<figcaption>Any model, any data: the sorted calibration scores set a threshold that covers the truth at least 1 - alpha of the time.</figcaption>
</figure>

Variants worth knowing:

- **Full (transductive) conformal** refits the model for every candidate label; exact but expensive. **Split conformal** fits once and holds out calibration data; the default.
- **Mondrian / group-conditional** conformal runs the procedure separately per group (class, demographic), giving coverage per group when the exchangeability holds within it.
- **CQR** for heteroscedastic regression, above.
- **Adaptive conformal inference** (Gibbs & Candès 2021) for distribution shift: keep the online update α_{t+1} = α_t + γ(α − err_t), where err_t = 1 if the truth missed the set. It provably gets long-run coverage frequency without exchangeability, at the price of no per-time guarantee.
- **Weighted conformal** for covariate shift (reweight calibration points by likelihood ratio).
- **Conformal risk control** (2022): pick the threshold to control E[loss] for any monotone loss (false-negative rate, graph distance, token F1), not just miscoverage.

What conformal does **not** give: conditional coverage. Marginal coverage averages over X, so a 90% interval can be 90% on average and 0% for a subgroup (the doctor example: right on average over patients, wrong for patients under 25). Exact distribution-free conditional coverage is impossible (Vovk 2012; Barber et al. 2020), and even approximate conditional coverage at tolerance δ is essentially no stronger than marginal at level αδ (Barber et al., Theorem 2). This is the honest limit of the method, not a bug.

Beyond exchangeability: with drift, coverage degrades; weighted quantiles and a data-dependence penalty give a bound (Barber et al. 2022), and ACI controls the long-run frequency. In practice: use conformal when the coverage promise is what you need (regulatory, safety-critical, clinical), and do not mistake it for a conditional guarantee.

## 4. Bayesian nonparametrics (L2)

"Nonparametric" does not mean no parameters. It means the representation grows with the data: a prior over an infinite-dimensional object (a distribution, a function, a partition) whose effective complexity is chosen by the data. Gaussian processes (topic 103) are the function-space example; this section is the distribution-space and feature-space family.

**Dirichlet process.** G ~ DP(α, H) is a distribution over distributions. Formally, for every finite measurable partition {B_1, …, B_k}:

(G(B_1), …, G(B_k)) ~ Dirichlet(α H(B_1), …, α H(B_k)).

H is the base distribution (the "center") and α the concentration. A draw G is discrete with probability one - even when H is continuous - so it can reuse atoms.

Three equivalent views:

- **Chinese restaurant process (CRP).** Customers arrive one at a time. The nth sits at an occupied table k with probability n_k/(n−1+α), or opens a new table with probability α/(n−1+α). Popular tables get more popular; α controls how often a new table opens. The partition is exchangeable, which is the point.
- **Stick-breaking (Sethuraman 1994).** β_k ~ Beta(1, α), π_k = β_k Π_{j<k}(1 − β_j), θ_k ~ H, G = Σ_k π_k δ_{θ_k}. The weights sum to one because the remaining stick shrinks to zero.
- **Pólya urn.** Draw a ball; if it is a new color, draw that color from H; otherwise repeat the color.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Chinese restaurant process with alpha = 1 after five customers: table 1 has three, table 2 has two. The next customer joins table 1 with probability 3/6, table 2 with 2/6, or opens a new table with 1/6.">
<text class="h" x="10" y="22">Chinese restaurant process: alpha = 1, n = 5</text>
<circle class="bxa" cx="95" cy="95" r="34"/>
<circle class="fa" cx="95.0" cy="75.0" r="5"/>
<circle class="fa" cx="112.32050807568878" cy="105.0" r="5"/>
<circle class="fa" cx="77.67949192431124" cy="105.0" r="5"/>
<text class="s" x="95" y="100" text-anchor="middle">1</text>
<circle class="bxa" cx="235" cy="95" r="34"/>
<circle class="fa" cx="235.0" cy="75.0" r="5"/>
<circle class="fa" cx="235.0" cy="115.0" r="5"/>
<text class="s" x="235" y="100" text-anchor="middle">2</text>
<circle class="bx dash" cx="375" cy="95" r="34"/>
<text class="s m" x="375" y="100" text-anchor="middle">new</text>
<text class="s" x="10" y="162">where does customer 6 sit?</text>
<rect class="bxa" x="150" y="172" width="140" height="20" rx="3"/>
<text class="s" x="144" y="186" text-anchor="end">join table 1</text>
<text class="s mono" x="298" y="186">3/6</text>
<rect class="bxa" x="150" y="199" width="80" height="20" rx="3"/>
<text class="s" x="144" y="213" text-anchor="end">join table 2</text>
<text class="s mono" x="238" y="213">2/6</text>
<rect class="bx" x="150" y="226" width="40" height="20" rx="3"/>
<text class="s" x="144" y="240" text-anchor="end">new table</text>
<text class="s mono" x="198" y="240">1/6</text>
<text class="mono s" x="10" y="268">P(k) = n_k/(n+α)   P(new) = α/(n+α)</text>
</svg>
<figcaption>Busy tables attract more customers, and alpha keeps a door open for a brand-new table.</figcaption>
</figure>


**DP mixture model.** x_i | θ_i ~ F(θ_i), θ_i | G ~ G, G ~ DP(α, H). The posterior is conjugate: G | X ~ DP(α + n, (αH + Σ δ_{x_i})/(α+n)). A Gibbs sampler alternates "assign points to clusters" and "redraw cluster parameters", and the number of clusters is whatever is occupied. That is the whole trick: the model has infinitely many clusters available, and the data decide how many are used.

**Indian buffet process.** The feature analogue: instead of a partition, each object can have any subset of an unbounded set of binary features. Customer 1 tries Poisson(α) dishes. Customer i tries Poisson(α/i) new dishes and takes existing dish k with probability m_k/i, where m_k is how many customers already took it. The result is a distribution over sparse binary matrices with unbounded columns, used as a prior in latent feature models.

**Hierarchical DP.** For grouped data (documents of topics, patients of hospitals): a parent DP draws atoms, and each child DP draws from the parent, so children share atoms but have their own weights. Teh et al. (2006) made this the standard topic-model prior.

In practice: DP mixtures are sensitive to α and H, inference is expensive, and for plain clustering K-means with an elbow or silhouette is faster and more stable. Use BNP when the number of components is scientifically meaningful (how many cell types, how many topics) rather than a nuisance hyperparameter.

## 5. PAC-Bayes bounds (L2)

Learning theory's question: why does a model with more parameters than data generalize? Classical uniform-convergence bounds depend on parameter count and are vacuous for deep nets - they can predict gaps above 100%.

PAC-Bayes changes what is counted. Fix a prior P over hypotheses *before* seeing data. After training you have a posterior Q (any distribution over hypotheses; for a Bayesian it is the posterior, for an ensemble it is the uniform mixture over members). Let R(Q) = E_{θ~Q}[R(θ)] be the true risk and r(Q) the empirical risk.

**McAllester/Seeger bound.** For any δ ∈ (0,1), with probability at least 1−δ over an i.i.d. sample of size n, simultaneously for all Q:

kl(r(Q) ‖ R(Q)) ≤ (KL(Q‖P) + log(2√n/δ)) / n,

where kl(p‖q) = p log(p/q) + (1−p) log((1−p)/(1−q)) is the binary KL divergence. Relaxing with Pinsker's inequality gives the familiar square-root form:

R(Q) ≤ r(Q) + sqrt((KL(Q‖P) + log(2√n/δ)) / (2n)).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The PAC-Bayes bound is training error plus a complexity penalty that grows with KL of the posterior from the prior. Training error falls as the posterior moves further from the prior, the penalty rises, and the total has a minimum. The number of parameters never enters.">
<text class="h" x="20" y="22">PAC-Bayes: fit plus distance from the prior</text>
<path class="ln" d="M55,250 L455,250"/>
<path class="ln" d="M55,250 L55,55"/>
<text class="s m" x="455" y="272" text-anchor="end">KL(Q || P)</text>
<text class="s m" x="47" y="59" text-anchor="end">risk</text>
<text class="s m" x="47" y="254" text-anchor="end">0</text>
<path class="ln dash" d="M55.0,191.5 L58.3,193.9 L61.7,196.3 L65.0,198.5 L68.3,200.6 L71.7,202.7 L75.0,204.6 L78.3,206.4 L81.7,208.2 L85.0,209.9 L88.3,211.4 L91.7,213.0 L95.0,214.4 L98.3,215.8 L101.7,217.1 L105.0,218.4 L108.3,219.6 L111.7,220.7 L115.0,221.8 L118.3,222.8 L121.7,223.8 L125.0,224.8 L128.3,225.7 L131.7,226.5 L135.0,227.4 L138.3,228.1 L141.7,228.9 L145.0,229.6 L148.3,230.3 L151.7,230.9 L155.0,231.5 L158.3,232.1 L161.7,232.7 L165.0,233.2 L168.3,233.7 L171.7,234.2 L175.0,234.7 L178.3,235.1 L181.7,235.5 L185.0,235.9 L188.3,236.3 L191.7,236.7 L195.0,237.0 L198.3,237.4 L201.7,237.7 L205.0,238.0 L208.3,238.3 L211.7,238.5 L215.0,238.8 L218.3,239.0 L221.7,239.3 L225.0,239.5 L228.3,239.7 L231.7,239.9 L235.0,240.1 L238.3,240.3 L241.7,240.5 L245.0,240.7 L248.3,240.8 L251.7,241.0 L255.0,241.1 L258.3,241.3 L261.7,241.4 L265.0,241.5 L268.3,241.7 L271.7,241.8 L275.0,241.9 L278.3,242.0 L281.7,242.1 L285.0,242.2 L288.3,242.3 L291.7,242.4 L295.0,242.4 L298.3,242.5 L301.7,242.6 L305.0,242.7 L308.3,242.7 L311.7,242.8 L315.0,242.9 L318.3,242.9 L321.7,243.0 L325.0,243.0 L328.3,243.1 L331.7,243.1 L335.0,243.2 L338.3,243.2 L341.7,243.3 L345.0,243.3 L348.3,243.4 L351.7,243.4 L355.0,243.4 L358.3,243.5 L361.7,243.5 L365.0,243.5 L368.3,243.6 L371.7,243.6 L375.0,243.6 L378.3,243.6 L381.7,243.7 L385.0,243.7 L388.3,243.7 L391.7,243.7 L395.0,243.7 L398.3,243.8 L401.7,243.8 L405.0,243.8 L408.3,243.8 L411.7,243.8 L415.0,243.8 L418.3,243.9 L421.7,243.9 L425.0,243.9 L428.3,243.9 L431.7,243.9 L435.0,243.9 L438.3,243.9 L441.7,243.9 L445.0,243.9 L448.3,244.0 L451.7,244.0 L455.0,244.0"/>
<path class="ln dash" d="M55.0,250.0 L58.3,248.1 L61.7,247.3 L65.0,246.7 L68.3,246.2 L71.7,245.7 L75.0,245.3 L78.3,244.9 L81.7,244.6 L85.0,244.3 L88.3,244.0 L91.7,243.7 L95.0,243.4 L98.3,243.1 L101.7,242.9 L105.0,242.6 L108.3,242.4 L111.7,242.1 L115.0,241.9 L118.3,241.7 L121.7,241.5 L125.0,241.2 L128.3,241.0 L131.7,240.8 L135.0,240.6 L138.3,240.4 L141.7,240.3 L145.0,240.1 L148.3,239.9 L151.7,239.7 L155.0,239.5 L158.3,239.4 L161.7,239.2 L165.0,239.0 L168.3,238.9 L171.7,238.7 L175.0,238.5 L178.3,238.4 L181.7,238.2 L185.0,238.1 L188.3,237.9 L191.7,237.8 L195.0,237.6 L198.3,237.5 L201.7,237.3 L205.0,237.2 L208.3,237.0 L211.7,236.9 L215.0,236.8 L218.3,236.6 L221.7,236.5 L225.0,236.4 L228.3,236.2 L231.7,236.1 L235.0,236.0 L238.3,235.8 L241.7,235.7 L245.0,235.6 L248.3,235.4 L251.7,235.3 L255.0,235.2 L258.3,235.1 L261.7,235.0 L265.0,234.8 L268.3,234.7 L271.7,234.6 L275.0,234.5 L278.3,234.4 L281.7,234.2 L285.0,234.1 L288.3,234.0 L291.7,233.9 L295.0,233.8 L298.3,233.7 L301.7,233.6 L305.0,233.5 L308.3,233.3 L311.7,233.2 L315.0,233.1 L318.3,233.0 L321.7,232.9 L325.0,232.8 L328.3,232.7 L331.7,232.6 L335.0,232.5 L338.3,232.4 L341.7,232.3 L345.0,232.2 L348.3,232.1 L351.7,232.0 L355.0,231.9 L358.3,231.8 L361.7,231.7 L365.0,231.6 L368.3,231.5 L371.7,231.4 L375.0,231.3 L378.3,231.2 L381.7,231.1 L385.0,231.0 L388.3,230.9 L391.7,230.8 L395.0,230.7 L398.3,230.6 L401.7,230.5 L405.0,230.4 L408.3,230.3 L411.7,230.2 L415.0,230.1 L418.3,230.1 L421.7,230.0 L425.0,229.9 L428.3,229.8 L431.7,229.7 L435.0,229.6 L438.3,229.5 L441.7,229.4 L445.0,229.3 L448.3,229.2 L451.7,229.2 L455.0,229.1"/>
<path class="la" d="M55.0,191.5 L58.3,192.0 L61.7,193.6 L65.0,195.2 L68.3,196.8 L71.7,198.4 L75.0,199.9 L78.3,201.4 L81.7,202.8 L85.0,204.1 L88.3,205.4 L91.7,206.6 L95.0,207.8 L98.3,208.9 L101.7,210.0 L105.0,211.0 L108.3,211.9 L111.7,212.8 L115.0,213.7 L118.3,214.5 L121.7,215.3 L125.0,216.0 L128.3,216.7 L131.7,217.4 L135.0,218.0 L138.3,218.6 L141.7,219.1 L145.0,219.7 L148.3,220.2 L151.7,220.6 L155.0,221.1 L158.3,221.5 L161.7,221.9 L165.0,222.2 L168.3,222.6 L171.7,222.9 L175.0,223.2 L178.3,223.5 L181.7,223.8 L185.0,224.0 L188.3,224.2 L191.7,224.4 L195.0,224.6 L198.3,224.8 L201.7,225.0 L205.0,225.2 L208.3,225.3 L211.7,225.4 L215.0,225.6 L218.3,225.7 L221.7,225.8 L225.0,225.9 L228.3,225.9 L231.7,226.0 L235.0,226.1 L238.3,226.1 L241.7,226.2 L245.0,226.2 L248.3,226.3 L251.7,226.3 L255.0,226.3 L258.3,226.3 L261.7,226.4 L265.0,226.4 L268.3,226.4 L271.7,226.4 L275.0,226.4 L278.3,226.3 L281.7,226.3 L285.0,226.3 L288.3,226.3 L291.7,226.3 L295.0,226.2 L298.3,226.2 L301.7,226.2 L305.0,226.1 L308.3,226.1 L311.7,226.0 L315.0,226.0 L318.3,225.9 L321.7,225.9 L325.0,225.8 L328.3,225.8 L331.7,225.7 L335.0,225.7 L338.3,225.6 L341.7,225.6 L345.0,225.5 L348.3,225.4 L351.7,225.4 L355.0,225.3 L358.3,225.2 L361.7,225.2 L365.0,225.1 L368.3,225.0 L371.7,225.0 L375.0,224.9 L378.3,224.8 L381.7,224.7 L385.0,224.7 L388.3,224.6 L391.7,224.5 L395.0,224.4 L398.3,224.4 L401.7,224.3 L405.0,224.2 L408.3,224.1 L411.7,224.1 L415.0,224.0 L418.3,223.9 L421.7,223.8 L425.0,223.8 L428.3,223.7 L431.7,223.6 L435.0,223.5 L438.3,223.4 L441.7,223.4 L445.0,223.3 L448.3,223.2 L451.7,223.1 L455.0,223.0"/>
<circle class="fa" cx="268.3333333333333" cy="226.3657927831818" r="4"/>
<text class="s ac" x="276.3333333333333" y="218.3657927831818">best Q</text>
<path class="la" d="M300,52 H324"/>
<text class="s" x="330" y="56">bound</text>
<path class="ln dash" d="M300,72 H324"/>
<text class="s" x="330" y="76">training error</text>
<path class="ln dash" d="M300,92 H324"/>
<text class="s" x="330" y="96">complexity</text>
<text class="mono s" x="20" y="270">L(Q) ≤ L̂(Q) + penalty</text>
<text class="mono s" x="20" y="288">penalty = sqrt((KL(Q‖P) + log(2√n/δ)) / n)</text>
</svg>
<figcaption>The bound trades fit against how far the posterior moved from the prior, not against parameter count.</figcaption>
</figure>

Read the KL term as a description length: it is the number of extra nats needed to encode Q when P is the code. If training barely moved you from the prior, the complexity is small and the bound is tight, no matter how many weights there are. That is the only bound I know that both explains why overparameterized nets generalize and gives a number you can compute.

The prior is the catch. The theorem requires P to be independent of the data used to evaluate the bound. A prior trained on the same data invalidates it. The standard fixes are (a) data-dependent priors built on a disjoint subset, with a union bound or a cover, and (b) optimizing the bound itself during training. Dziugaite and Roy did (b) and got the first nonvacuous numerical bounds for deep stochastic networks - millions of parameters, tens of thousands of examples. Pérez-Ortiz et al. tightened the kl-form with better priors and used the certificate for model selection. Alquier's tutorial is the readable derivation; Hellström et al. connect PAC-Bayes to conditional mutual information bounds.

Limits: the bound is on the randomized predictor Q, not on the single network you deploy; the KL depends on the prior you chose; and the numbers are still loose compared with a held-out test set. PAC-Bayes is a certificate and a way to think, not a replacement for a validation split.

## Wrap-up

Four questions, four tools:

| Question | Tool | Assumption | What it gives |
|---|---|---|---|
| What don't I know about the weights? | Bayesian deep learning / BNN | a prior, a likelihood | a posterior and a predictive spread |
| Is my confidence honest? | Uncertainty quantification | none for ECE, some for the decomposition | calibration and error bars, measured |
| Can I guarantee coverage without assumptions? | Conformal prediction | exchangeability (or a controlled relaxation) | finite-sample marginal coverage |
| How many clusters/features? | Bayesian nonparametrics | a prior over infinite objects | a posterior over complexity |
| Can I certify generalization? | PAC-Bayes | an i.i.d. sample and a data-independent prior | a high-probability risk bound |

They are not competitors. Conformal is frequentist and assumption-light; BDL is Bayesian and prior-heavy; PAC-Bayes is frequentist but its Q is often a Bayesian posterior - it is the bridge between the two. BNP is the prior side of Bayes taken seriously, and GPs (topic 103) are its most useful special case.

The frontier, as of now: uncertainty for LLMs (semantic entropy, P(True)/P(IK), conformal language modeling), conformal for structured and agentic outputs, scaling Bayesian inference to foundation models, and PAC-Bayes certificates for architectures nobody can bound yet. The questions are old; the objects they are being asked about are new.

## What to verify next

- Split conformal on a synthetic heteroscedastic dataset: does empirical coverage hit 1−α across 200 random splits?
- ECE before and after temperature scaling on a small ResNet.
- MC dropout vs deep ensemble vs last-layer Laplace on the same shifted test set.
- Fit a DP mixture to 2-D blobs with α = 0.1 and α = 5; count occupied clusters.
- Compute the kl-form PAC-Bayes bound for a small MNIST net and check it is non-vacuous.
