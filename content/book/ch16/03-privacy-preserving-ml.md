# Privacy-Preserving ML

## Idea
"Anonymized" data is not private: attackers can still find people in it or in the model. This section shows the attacks, the math of differential privacy, DP-SGD, federated learning, cryptographic tools, machine unlearning, and the privacy-utility tradeoff.

## Picture
```mermaid
flowchart LR
    accTitle: Privacy-Preserving ML
    accDescr: Flowchart: Anonymized data (Netflix re-identified); Attacks: membership inference, model inversion, data extraction; Differential privacy (epsilon, delta); Noise: Laplace, ...
  A["Anonymized data<br/>(Netflix re-identified)"] --> B["Attacks: membership<br/>inference, model inversion,<br/>data extraction"]
  B --> C["Differential privacy<br/>(epsilon, delta)"]
  C --> D["Noise: Laplace,<br/>Gaussian mechanism"]
  D --> E["Privacy budget<br/>and composition"]
  E --> F["DP-SGD: clip per<br/>example, add noise"]
  B --> G["Federated learning<br/>(FedAvg, FedProx)"]
  G --> H["Gradient inversion<br/>leak"]
  H --> I["Secure aggregation,<br/>SMPC, HE"]
  C --> J["GDPR erasure:<br/>SISA unlearning"]
  F & I & J --> K["Privacy vs<br/>utility tradeoff"]
```

Ignored privacy side of machine learning too long. Differential privacy looked like Greek soup, so I kept saying "later." Meanwhile, I shipped models on user data with vague "we anonymized it" docs. Then colleague showed paper where researchers reconstructed patients' faces from medical imaging gradients. Actual faces. From gradients. That broke me. This section is dive.

Privacy-preserving machine learning uses math and systems tricks to train and deploy models without exposing individual data points. Field starts with Cynthia Dwork's differential privacy work in 2006 and Google's federated learning in 2016, then speeds up after GDPR (2018) and CCPA (2020) add legal force. It sits between cryptography, statistics, and systems engineering.

## Why "Anonymized" Doesn't Mean Private

Start with story. Three hospitals — City General, Valley Medical, Riverside Clinic — each hold thousands of patient records. They want joint disease prediction model. Obvious plan: pool data, strip names and social security numbers, train on combined dataset.

Netflix did this in 2006. It released 100 million movie ratings for recommendation contest, stripped usernames, assumed enough. Narayanan and Shmatikov cross-referenced "anonymous" ratings with public IMDb reviews and re-identified users within weeks. Trick was low-tech: six or eight overlapping ratings on similar dates could fingerprint person. Suddenly user #482,931 had name and private viewing history.

Same problem for hospitals. Even without names, rare mix of diagnosis, age, and zip code can identify person. A 34-year-old in zip code 02139 with rare condition may be only match in whole dataset. "Anonymized" data is often polite fiction. Fix is not better anonymization. Fix is systems with mathematical protection for each record, no matter what attacker already knows.

That is path. First understand threat.

## Privacy Attacks: What an Adversary Actually Does

First time I heard "membership inference attack," I tagged it academic fluff. Then one worked on my model. That lands hard.

A **membership inference attack** asks direct question: "Was this specific data point in training set?" Attacker sends sample to model and watches response. More confidence — lower loss, sharper distribution — means sample was probably in training set. Models memorize some training data. Seen and unseen points get different behavior. Attack uses that gap.

Hospital example: disease prediction model ships as API. Attacker has Bob's medical record and wants to know if Bob was patient at one of three hospitals. Attacker sends Bob's record to model and measures confidence. If confidence is suspiciously high versus random inputs, Bob's data was probably in training set. Now attacker knows Bob got treatment at one of those hospitals. Sensitive fact leaks.

Original 2017 attack from Shokri et al. trained "shadow models" that mimic target model behavior. Build several models on controlled data, watch member vs non-member behavior, then train classifier to separate patterns. Recent work shows attacks still work with little information — sometimes only top-1 prediction, not full probability distribution.

**Model inversion attacks** go further. Question changes from "was this person in dataset?" to "what did this person's data look like?" Attacker uses model outputs to work backward toward inputs. Fredrikson et al. showed this in 2015 by reconstructing recognizable face images from facial recognition model given only model API and person's name. Faces were not perfect. Close enough to be creepy.

Then **training data extraction from large language models**. Carlini et al. showed in 2021 that GPT-2 could sometimes regurgitate memorized training data verbatim when prompted with right seed text — email addresses, phone numbers, snippets of copyrighted books. Model absorbed rare unique strings during training, then spit them back out when nudged right. Not theory. Demonstrated on production-scale models.

These three attacks — membership inference, model inversion, data extraction — define threat landscape. Stripping names stops none of them. Need stronger defense.

## What "Private" Means Mathematically

Core question: how to define privacy in measurable, enforceable way? "Anonymization" and "de-identification" are not enough.

Answer came from Cynthia Dwork in 2006: **differential privacy**. Idea is simple. Take two versions of same hospital dataset: one with Bob's record, one without. Mechanism — algorithm, query, model — is differentially private if output looks almost same either way. Adversary staring at output cannot tell, with meaningful confidence, whether Bob participated.

Tiny example. City General has three patients, and we publish average age. Ages are 30, 50, 70. True average is 50. Remove 70-year-old because they requested deletion. New average becomes 40. Adversary who knows other two ages sees change from 50 to 40 and immediately infers removed patient was 70. With three patients, each person has huge influence.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="With three patients aged 30, 50 and 70 the average is 50; removing the 70-year-old drops it to 40, so an attacker can solve for the removed age. With 10,000 patients one removal barely moves the average."><title>With three patients aged 30, 50 and 70 the average is 50; removing the 70-year-old drops it to 40, so an attacker can solve for the removed age. With 10,000 patients one removal barely moves the average.</title><desc>In a tiny dataset one person's removal is visible in the average; in a large one it hides in the rounding.</desc>
<defs><marker id="b1603a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">3 patients</text>
<circle class="fm" cx="40" cy="52" r="14"/><text class="s" x="40" y="57" text-anchor="middle">30</text>
<circle class="fm" cx="78" cy="52" r="14"/><text class="s" x="78" y="57" text-anchor="middle">50</text>
<circle class="fw" cx="116" cy="52" r="14"/><text class="s" x="116" y="57" text-anchor="middle">70</text>
<text class="mono s" x="140" y="57">avg = 50</text>
<path class="ln" d="M78,70 V96" marker-end="url(#b1603a)"/><text class="s m" x="86" y="88">70 asks to be deleted</text>
<circle class="fm" cx="40" cy="116" r="14"/><text class="s" x="40" y="121" text-anchor="middle">30</text>
<circle class="fm" cx="78" cy="116" r="14"/><text class="s" x="78" y="121" text-anchor="middle">50</text>
<text class="mono s" x="140" y="121">avg = 40</text>
<rect class="bxw" x="20" y="142" width="210" height="58" rx="5"/>
<text class="mono s" x="30" y="164">3×50 − 2×40 = 70</text>
<text class="s wa" x="30" y="186">attacker learns the age</text>
<line class="gr" x1="250" y1="10" x2="250" y2="206"/>
<text class="h" x="268" y="22">10,000 patients</text>
<rect class="bxa" x="268" y="38" width="196" height="28" rx="4"/><text class="s" x="366" y="57" text-anchor="middle">avg 47.3</text>
<path class="ln" d="M366,66 V96" marker-end="url(#b1603a)"/><text class="s m" x="374" y="88">remove 1</text>
<rect class="bxa" x="268" y="100" width="196" height="28" rx="4"/><text class="s" x="366" y="119" text-anchor="middle">avg ≈ 47.3</text>
<rect class="bxo" x="268" y="142" width="196" height="58" rx="5"/>
<text class="s" x="278" y="164">one person moves it</text>
<text class="s ok" x="278" y="186">at most 0.012 years</text>
<text class="s m" x="20" y="232">Big data dilutes each person;</text>
<text class="s m" x="20" y="250">noise only has to hide what is left.</text>
</svg>
<figcaption>In a tiny dataset one person's removal is visible in the average; in a large one it hides in the rounding.</figcaption>
</figure>

Differential privacy formalizes this leak. Math looks scary first. Meaning is intuitive.

`P[M(D) ∈ S] ≤ e^ε · P[M(D′) ∈ S] + δ`

D and D′ are datasets that differ by one person's record. M is mechanism — computation we run. S is any set of possible outputs. Whole definition. Now unpack two knobs.

**Epsilon (ε)** controls how much output can change when one person's data is added or removed. Use soundproof-wall picture. When ε = 0, wall is infinitely thick — output is pure random noise, useless but perfectly private. When ε = ∞, no wall exists — raw data leaks through. Real deployments sit between. Apple uses ε between 2 and 8 for emoji frequency stats. 2020 US Census used ε ≈ 19.6, which many statisticians called too thin.

**Delta (δ)** is probability that guarantee fails catastrophically. Safety valve for rare event where mechanism leaks everything. Want it negligible — usually much smaller than 1/n, where n is dataset size. Common choice is δ = 1/n². For 10,000 patients, that is δ = 10^-8.

Back to tiny example. With three patients and true average 50, any change in average says a lot. With 10,000 patients, adding or removing one person barely moves average. Differential privacy works better on large datasets because each person's influence is already diluted. Noise only has to cover leftover influence.

Keep soundproof-wall analogy. ε is wall thickness. Each query or training epoch drills another small hole. Question stays same: how many holes before wall stops helping?

## Adding Noise the Right Way

Definition alone is not enough. To make computation differentially private, add carefully calibrated noise. Too little noise leaks privacy. Too much noise kills utility. Calibration depends on **sensitivity** — how much one person's data can change output.

Back to hospital average age, now with 10,000 patients. If ages range from 0 to 120, average-query sensitivity is (120 - 0) / 10,000 = 0.012. That is biggest shift one record can cause. On dataset of 3 patients, sensitivity is (120 - 0) / 3 = 40. Smaller sensitivity means less noise needed.

**Laplace mechanism** is simplest. Take true answer and add Laplace noise with scale sensitivity/ε. It gives "pure" (ε, 0)-differential privacy — δ is exactly zero, so no catastrophic-failure probability. For 10,000 patients and ε = 1, noise scale is 0.012. Published average stays within fraction of year of truth. Small cost for mathematical guarantee.

**Gaussian mechanism** adds normal noise instead. It gives slightly weaker (ε, δ)-DP, so tiny δ failure probability exists. People still use it because composition is much tighter across many queries. If you run hundreds of computations on same data — exactly what model training does — Gaussian mechanism usually needs less total noise.

```python
import numpy as np

def laplace_mechanism(true_answer, sensitivity, epsilon):
    scale = sensitivity / epsilon
    return true_answer + np.random.laplace(0, scale)

def gaussian_mechanism(true_answer, sensitivity, epsilon, delta):
    sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
    return true_answer + np.random.normal(0, sigma)

# Our hospital example: average age of 10,000 patients
true_avg_age = 47.3
sensitivity = 120.0 / 10000  # max age range / number of patients

# With epsilon = 1.0, the noise is tiny relative to the answer
dp_avg_laplace = laplace_mechanism(true_avg_age, sensitivity, epsilon=1.0)
dp_avg_gaussian = gaussian_mechanism(true_avg_age, sensitivity, epsilon=1.0,
                                     delta=1e-8)

print(f"True average age:    {true_avg_age:.1f}")
print(f"Laplace DP average:  {dp_avg_laplace:.1f}")
print(f"Gaussian DP average: {dp_avg_gaussian:.1f}")
# Both will be very close to 47.3 — the large dataset makes this easy
```

Noise scale tells story. For 10,000-patient hospital at ε = 1, Laplace scale is 0.012 years — about 4 days. Published average age misses by only few days. Nobody notices. On 3-patient dataset, scale jumps to 40 years. Noise destroys answer. This is core tension of differential privacy: excellent at scale, brutal on small datasets.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Laplace noise on the average age, drawn on an axis from 0 to 120 years. For 10,000 patients the noise scale is 0.012 years, a thin spike. For 3 patients the scale is 40 years, a wide tent that covers almost every age."><title>Laplace noise on the average age, drawn on an axis from 0 to 120 years. For 10,000 patients the noise scale is 0.012 years, a thin spike. For 3 patients the scale is 40 years, a wide tent that covers almost every age.</title><desc>The same ε gives a few days of error for 10,000 patients and decades of error for 3.</desc>
<text class="h" x="20" y="22">Laplace noise, ε = 1, scale = sensitivity / ε</text>
<line class="ln" x1="40" y1="220" x2="440" y2="220"/>
<path class="lw" d="M40,203 L53,201 L67,199 L80,197 L93,194 L107,192 L120,189 L133,185 L147,182 L160,178 L173,173 L187,168 L200,163 L207,160 L213,163 L227,168 L240,173 L253,178 L267,182 L280,185 L293,189 L307,192 L320,194 L333,197 L347,199 L360,201 L373,203 L387,204 L400,206 L413,207 L427,208 L440,210"/>
<path class="la" d="M198,220 V44"/>
<text class="s ac" x="206" y="56">n = 10,000: scale 0.012 yr</text>
<text class="s ac" x="206" y="74">≈ 4 days, a thin spike</text>
<text class="s wa" x="300" y="150">n = 3: scale 40 yr</text>
<text class="s wa" x="300" y="168">answer destroyed</text>
<text class="s m" x="40" y="238">0</text><text class="s m" x="207" y="238" text-anchor="middle">~50</text><text class="s m" x="440" y="238" text-anchor="end">120</text>
<text class="s m" x="240" y="258" text-anchor="middle">published average age (years)</text>
</svg>
<figcaption>The same ε gives a few days of error for 10,000 patients and decades of error for 3.</figcaption>
</figure>

## Privacy Leaks with Every Question You Ask

Now uncomfortable part. Every query to differentially private dataset spends privacy budget. One question at ε = 1 spends 1 unit. Ask a hundred questions, guarantee weakens. Soundproof wall gets another hole each time.

Simplest accounting is **basic composition**: k queries at ε each cost kε total. Hundred queries at ε = 1 give ε = 100 total — terrible privacy. Wall mostly gone.

**Advanced composition** is tighter. It says k queries at ε each cost roughly ε√(2k · ln(1/δ)) total. For 100 queries, that is about ε√(200 · 18) ≈ 60ε instead of 100ε. Better, but still expensive.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Total privacy loss after k queries at epsilon 1. Basic composition grows as k and reaches 100 at k equals 100. Advanced composition grows as the square root of 2k times about 18 and reaches about 60."><title>Total privacy loss after k queries at epsilon 1. Basic composition grows as k and reaches 100 at k equals 100. Advanced composition grows as the square root of 2k times about 18 and reaches about 60.</title><desc>At 100 queries basic composition charges 100ε and advanced about 60ε; advanced only wins once k passes about 37.</desc>
<text class="h" x="20" y="22">Total ε after k queries (each ε = 1)</text>
<line class="ln" x1="60" y1="40" x2="60" y2="250"/>
<line class="ln" x1="60" y1="250" x2="450" y2="250"/>
<line class="gr" x1="60" y1="50" x2="440" y2="50"/><text class="s m" x="54" y="54" text-anchor="end">100</text>
<line class="gr" x1="60" y1="129" x2="440" y2="129"/><text class="s m" x="54" y="133" text-anchor="end">60</text>
<text class="s m" x="54" y="254" text-anchor="end">0</text>
<path class="lw" d="M60,250 L440,50"/>
<path class="la" d="M60,250 L64,238 L68,233 L75,226 L83,220 L98,212 L117,203 L136,196 L174,184 L212,173 L250,164 L288,156 L326,148 L364,141 L402,135 L440,129"/>
<circle class="fw" cx="440" cy="50" r="4"/><circle class="fa" cx="440" cy="129" r="4"/>
<text class="s wa" x="410" y="42" text-anchor="end">basic: k·ε</text>
<text class="s ac" x="270" y="186">advanced:</text>
<text class="mono s ac" x="270" y="204">ε·√(2k·ln(1/δ))</text>
<text class="s m" x="270" y="222">ln(1/δ) ≈ 18</text>
<text class="s m" x="60" y="268">0</text><text class="s m" x="440" y="268" text-anchor="middle">100</text>
<text class="s m" x="250" y="288" text-anchor="middle">number of queries k</text>
</svg>
<figcaption>At 100 queries basic composition charges 100ε and advanced about 60ε; advanced only wins once k passes about 37.</figcaption>
</figure>

Tightest practical tracking uses **Rényi Differential Privacy** and **moments accountant**, introduced by Abadi et al. in 2016. Instead of one privacy-loss number, moments accountant tracks full distribution of privacy loss across training steps. That makes DP training practical. Without it, even few dozen epochs would blow budget. Opacus uses this internally, which is why it can train for hundreds of epochs and still report meaningful (ε, δ) at end.

My intuition here is still rough. High-level idea: worst-case losses usually do not stack in same way at every step, and random noise partly cancels over time. I trust result more than I love proof.

## Training a Model Privately: DP-SGD

Now payoff. We can privatize one query. Neural network training uses thousands of gradient updates from training data. Need whole process private.

Answer is **DP-SGD** (Differentially Private Stochastic Gradient Descent), from Abadi et al. in same 2016 paper. It changes standard SGD in two essential ways.

First, **per-example gradient clipping**. Standard SGD computes gradient for each batch example, averages them, updates model. DP-SGD clips each individual gradient to maximum norm C before averaging. If one patient's record produces norm 50 and threshold is C = 1, scale that gradient down to norm 1. This bounds sensitivity — no single example can move update by more than C.

Second, **Gaussian noise addition**. After clipping and averaging gradients, add Gaussian noise calibrated to clipping threshold. Noise scale is σ = noise\_multiplier × C / batch\_size. That makes each gradient update differentially private.

Walk one step. Batch has 64 patient records. We compute 64 individual gradients. Patient #17 has rare condition and huge gradient (norm = 12.5). Clip it to C = 1.0, so divide by 12.5. Average all 64 clipped gradients, then add Gaussian noise with scale σ × 1.0 / 64. Model updates. No single record dominates, and noise makes step look statistically similar whether patient #17 was in batch or not.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="DP-SGD step: 64 per-example gradients, one of norm 12.5, are each clipped to norm C equals 1, then averaged, Gaussian noise with scale sigma times 1 over 64 is added, and the parameters update."><title>DP-SGD step: 64 per-example gradients, one of norm 12.5, are each clipped to norm C equals 1, then averaged, Gaussian noise with scale sigma times 1 over 64 is added, and the parameters update.</title><desc>Clipping caps how far any one record can pull the update; noise then hides whether that record was in the batch.</desc>
<defs><marker id="b1603b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1603c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1603d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b1603e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">64 per-example grads</text>
<text class="h" x="260" y="22">after clip to C</text>
<circle class="ln dash" cx="110" cy="120" r="40"/>
<path class="ln" d="M110,120 l30,-20" marker-end="url(#b1603b)"/>
<path class="ln" d="M110,120 l-35,10" marker-end="url(#b1603b)"/>
<path class="ln" d="M110,120 l-10,35" marker-end="url(#b1603b)"/>
<path class="ln" d="M110,120 l25,25" marker-end="url(#b1603b)"/>
<path class="ln" d="M110,120 l-20,-30" marker-end="url(#b1603b)"/>
<path class="lw" d="M110,120 l95,-70" marker-end="url(#b1603c)"/>
<text class="s wa" x="140" y="46" text-anchor="end">#17: norm 12.5</text>
<text class="s m" x="110" y="180" text-anchor="middle">circle: norm C = 1</text>
<circle class="ln dash" cx="360" cy="120" r="40"/>
<path class="ln" d="M360,120 l30,-20" marker-end="url(#b1603b)"/>
<path class="ln" d="M360,120 l-35,10" marker-end="url(#b1603b)"/>
<path class="ln" d="M360,120 l-10,35" marker-end="url(#b1603b)"/>
<path class="ln" d="M360,120 l25,25" marker-end="url(#b1603b)"/>
<path class="ln" d="M360,120 l-20,-30" marker-end="url(#b1603b)"/>
<path class="lo" d="M360,120 l32,-24" marker-end="url(#b1603d)"/>
<text class="s ok" x="360" y="180" text-anchor="middle">#17 ÷ 12.5 → norm 1</text>
<path class="la" d="M222,110 H290" marker-end="url(#b1603e)"/>
<rect class="bxa" x="20" y="208" width="120" height="50" rx="5"/><text class="s" x="80" y="229" text-anchor="middle">average</text><text class="s m" x="80" y="247" text-anchor="middle">of 64</text>
<rect class="bxw" x="170" y="208" width="140" height="50" rx="5"/><text class="s" x="240" y="229" text-anchor="middle">+ Gaussian noise</text><text class="mono s m" x="240" y="247" text-anchor="middle">std σ·1.0/64</text>
<rect class="bxo" x="340" y="208" width="120" height="50" rx="5"/><text class="s" x="400" y="229" text-anchor="middle">update θ</text><text class="mono s m" x="400" y="247" text-anchor="middle">θ −= lr·g</text>
<path class="la" d="M140,233 H168" marker-end="url(#b1603e)"/>
<path class="la" d="M310,233 H338" marker-end="url(#b1603e)"/>
<text class="s m" x="20" y="288">clip bounds each person's pull; noise hides who was there</text>
</svg>
<figcaption>Clipping caps how far any one record can pull the update; noise then hides whether that record was in the batch.</figcaption>
</figure>

```python
import torch
import torch.nn as nn

def dp_sgd_step(model, loss_fn, batch_x, batch_y,
                max_grad_norm=1.0, noise_multiplier=1.1, lr=0.01):
    per_example_grads = []

    for x_i, y_i in zip(batch_x, batch_y):
        model.zero_grad()
        loss = loss_fn(model(x_i.unsqueeze(0)), y_i.unsqueeze(0))
        loss.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        per_example_grads.append(grads)

    # Clip: bound each example's influence
    clipped_grads = []
    for grads in per_example_grads:
        total_norm = torch.sqrt(sum(g.norm()**2 for g in grads))
        clip_factor = min(1.0, max_grad_norm / (total_norm + 1e-8))
        clipped_grads.append([g * clip_factor for g in grads])

    # Noise: make the update indistinguishable
    batch_size = len(batch_x)
    noise_scale = noise_multiplier * max_grad_norm / batch_size

    with torch.no_grad():
        for i, param in enumerate(model.parameters()):
            avg_grad = torch.stack([g[i] for g in clipped_grads]).mean(dim=0)
            noise = torch.normal(0, noise_scale, size=avg_grad.shape)
            param -= lr * (avg_grad + noise)
```

Clipping does sensitivity bounding. Noise does indistinguishability. Together they make each update (ε, δ)-differentially private. Moments accountant tracks total cost across all steps.

Cost is real. DP-SGD usually drops accuracy by 2 to 10 percentage points versus standard training. On CIFAR-10, strong DP models at ε = 8 reach about 96% accuracy versus 99% without DP. On large datasets like ImageNet, gap shrinks because noise averages over more examples. On small medical datasets — like our three hospitals may have — gap can be devastating. I have seen DP-SGD turn model from clinically useful into guessing. Benchmark your own task before locking privacy budget.

For production, use **Opacus** (PyTorch) or **TF Privacy** (TensorFlow). They handle per-example gradients with hooks, apply clipping and noise automatically, and track privacy budget with moments accountant so you can report exact (ε, δ) after training.

## What if the Data Can't Leave?

Back to hospitals. City General has 5,000 cardiology records. Valley Medical has 3,000. Riverside Clinic has 2,000. Regulations say patient data cannot leave hospital network. Centralized DP-SGD is off table because no central dataset exists.

Key idea behind **federated learning**: send model to data, not data to model. Main algorithm is **FedAvg** (Federated Averaging).

Central server holds global model — maybe random neural network. Server sends copy to each hospital. Each hospital trains on local data for few epochs, producing slightly different model. Hospitals send updated models back, not raw data. Server averages updates, weighted by amount of data each hospital used. Averaged model becomes new global model. Cycle repeats.

One round looks like this. Server sends version v0 to all three hospitals. City General trains on 5,000 records for 5 epochs and returns v1\_city. Valley Medical returns v1\_valley. Riverside returns v1\_riverside. Server computes weighted average: (5000 × v1\_city + 3000 × v1\_valley + 2000 × v1\_riverside) / 10000. That becomes v1\_global. Send back out. Repeat 50 or 100 rounds.

<figure class="dg">
<svg viewBox="0 0 480 308" role="img" aria-label="One FedAvg round: the server sends v0 to City General, Valley Medical and Riverside Clinic, each trains locally and sends back new weights, and the server averages them with weights 0.5, 0.3 and 0.2 by record count."><title>One FedAvg round: the server sends v0 to City General, Valley Medical and Riverside Clinic, each trains locally and sends back new weights, and the server averages them with weights 0.5, 0.3 and 0.2 by record count.</title><desc>Weights travel, records do not; each hospital counts in proportion to its number of records.</desc>
<defs><marker id="b1603f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1603g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="40" y="14" width="400" height="64" rx="6"/>
<text x="240" y="38" text-anchor="middle">server: global model</text>
<text class="mono s" x="240" y="62" text-anchor="middle">v1 = .5·city + .3·valley + .2·river</text>
<path class="la" d="M73,78 V176" marker-end="url(#b1603f)"/><path class="lo" d="M97,180 V82" marker-end="url(#b1603g)"/>
<path class="la" d="M228,78 V176" marker-end="url(#b1603f)"/><path class="lo" d="M252,180 V82" marker-end="url(#b1603g)"/>
<path class="la" d="M383,78 V176" marker-end="url(#b1603f)"/><path class="lo" d="M407,180 V82" marker-end="url(#b1603g)"/>
<text class="mono s ac" x="68" y="134" text-anchor="end">v0</text><text class="mono s ok" x="102" y="134">v1_city</text>
<text class="mono s ac" x="223" y="134" text-anchor="end">v0</text><text class="mono s ok" x="257" y="134">v1_valley</text>
<text class="mono s ac" x="378" y="134" text-anchor="end">v0</text><text class="mono s ok" x="412" y="134">v1_river</text>
<rect class="bx" x="15" y="180" width="140" height="70" rx="5"/><text x="85" y="202" text-anchor="middle">City General</text><text class="s m" x="85" y="222" text-anchor="middle">5,000 records</text><text class="s ac" x="85" y="240" text-anchor="middle">weight 0.5</text>
<rect class="bx" x="170" y="180" width="140" height="70" rx="5"/><text x="240" y="202" text-anchor="middle">Valley Medical</text><text class="s m" x="240" y="222" text-anchor="middle">3,000 records</text><text class="s ac" x="240" y="240" text-anchor="middle">weight 0.3</text>
<rect class="bx" x="325" y="180" width="140" height="70" rx="5"/><text x="395" y="202" text-anchor="middle">Riverside</text><text class="s m" x="395" y="222" text-anchor="middle">2,000 records</text><text class="s ac" x="395" y="240" text-anchor="middle">weight 0.2</text>
<text class="s ok" x="240" y="278" text-anchor="middle">records stay inside each hospital; only weights move</text>
<text class="s m" x="240" y="296" text-anchor="middle">repeat 50 to 100 rounds</text>
</svg>
<figcaption>Weights travel, records do not; each hospital counts in proportion to its number of records.</figcaption>
</figure>

```python
import torch
import torch.nn as nn
from copy import deepcopy

class FederatedServer:
    def __init__(self, model):
        self.global_model = model

    def aggregate(self, client_states, client_sizes):
        total = sum(client_sizes)
        new_state = {}
        for key in self.global_model.state_dict():
            new_state[key] = sum(
                client_states[i][key] * (client_sizes[i] / total)
                for i in range(len(client_states))
            )
        self.global_model.load_state_dict(new_state)

def local_train(model_state, model_fn, data, labels, epochs=5, lr=0.01):
    model = model_fn()
    model.load_state_dict(model_state)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(data), labels)
        loss.backward()
        optimizer.step()
    return deepcopy(model.state_dict())

# One round: server distributes, hospitals train, server aggregates
# No patient record ever leaves its hospital
```

No patient record crosses hospital network boundary. City General's patients never learn Valley Medical exists, and vice versa. Only shared artifact is model parameters — weights, not raw records.

Now soundproof-wall problem returns. Hospitals have very different patient populations. City General is dense urban area — more hypertension, diabetes, gunshot wounds. Riverside Clinic is rural — more agricultural injuries, fewer specialists. Data across hospitals is **non-IID** (not independently and identically distributed), but FedAvg assumes data is roughly uniform across clients. When heterogeneity is high, FedAvg can diverge: local models pull in different directions, and average lands in bad middle ground.

**FedProx** is standard fix. It adds penalty term to local training: μ/2 · ||w - w_global||². Think elastic band from each hospital model to global model. Local model can drift to fit local data, but band pulls back before it wanders too far. Setting μ between 0.01 and 1.0 works in many cases.

Communication cost is fundamental too. Every round, each hospital uploads and downloads full model. For 100 million parameters at 32-bit precision, that is 400 MB per round per hospital. Over 100 rounds, that is 40 GB transferred per hospital.

**Gradient compression** (send top-k gradients), **quantization** (drop from 32-bit to 8-bit), and **fewer but longer local rounds** can help, but each choice interacts with non-IID instability and needs tuning.

## Federated Learning Is Not Automatically Private

Need one correction. I said hospitals send "model parameters, not individual data points." True. Still not enough. Model parameters can leak individual data.

In 2019, Zhu et al. showed **gradient inversion attack** that reconstructed individual training images from one gradient update with startling fidelity. Attacker starts with random image, computes gradient from fake image, compares it to real gradient hospital shared, then adjusts fake image until gradients match. When match happens, fake image looks a lot like true training image. Actual faces. From gradients.

So "data stays on device" does not mean "data is private." Soundproof wall has crack. Gradient updates carry information about individual records.

**Secure aggregation** patches part of problem. Central server sees only sum of all hospital updates, never one hospital's update alone. Technique uses cryptographic masking: City General adds random mask +r₁, Valley Medical adds -r₁. When server sums updates, masks cancel and true aggregate remains. Server never sees either individual update. Google deployed this for GBoard in 2017.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Secure aggregation: City General sends its update plus a random mask r1, Valley Medical sends its update minus r1. Each message alone looks random; in the server's sum the masks cancel."><title>Secure aggregation: City General sends its update plus a random mask r1, Valley Medical sends its update minus r1. Each message alone looks random; in the server's sum the masks cancel.</title><desc>The masks cancel only in the sum, so the server never sees one hospital's update by itself.</desc>
<defs><marker id="b1603h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="180" height="56" rx="5"/><text x="110" y="42" text-anchor="middle">City General</text><text class="mono s" x="110" y="64" text-anchor="middle">sends u₁ + r₁</text>
<rect class="bx" x="20" y="110" width="180" height="56" rx="5"/><text x="110" y="132" text-anchor="middle">Valley Medical</text><text class="mono s" x="110" y="154" text-anchor="middle">sends u₂ − r₁</text>
<path class="la" d="M200,48 L276,84" marker-end="url(#b1603h)"/>
<path class="la" d="M200,138 L276,104" marker-end="url(#b1603h)"/>
<text class="s m" x="214" y="44">random</text><text class="s m" x="226" y="152">random</text>
<rect class="bxo" x="280" y="56" width="180" height="76" rx="6"/>
<text x="370" y="78" text-anchor="middle">server sum</text>
<text class="mono s" x="370" y="100" text-anchor="middle">u₁+r₁ + u₂−r₁</text>
<text class="mono s ok" x="370" y="120" text-anchor="middle">= u₁ + u₂</text>
<rect class="bxw" x="20" y="186" width="440" height="52" rx="5"/>
<text class="s wa" x="30" y="207">not enough alone: server + 2 of 3 hospitals</text>
<text class="s wa" x="30" y="226">can subtract and find the third update</text>
</svg>
<figcaption>The masks cancel only in the sum, so the server never sees one hospital's update by itself.</figcaption>
</figure>

Secure aggregation alone still fails to give full privacy. If adversary controls server and two of three hospitals, it can subtract known updates and infer third hospital's update. Real guarantees need all three layers: federated learning for local data, secure aggregation for hidden individual updates, differential privacy noise on each update for statistical invisibility. Belt, suspenders, safety pins.

## Computing on Data You Can't See

Secure aggregation is special case of broader idea: let multiple parties compute shared result without any party seeing others' inputs. That is **secure multi-party computation** (SMPC).

Core trick is **secret sharing**. Suppose City General wants to contribute patient count without revealing exact number. Split 5000 into random shares like 1847, -923, and 4076, which sum to 5000. Send one share to each hospital. No single hospital can recover original count. Combine shares at end, and computation is still correct.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Secret sharing: City General's count 5000 is split into shares 1847, minus 923 and 4076, one per hospital. No share alone reveals 5000; the sum does."><title>Secret sharing: City General's count 5000 is split into shares 1847, minus 923 and 4076, one per hospital. No share alone reveals 5000; the sum does.</title><desc>Each hospital holds a random-looking piece; only the sum of all pieces gives the real count.</desc>
<defs><marker id="b1603i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1603j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="14" width="140" height="40" rx="6"/><text class="l" x="240" y="40" text-anchor="middle">5000</text>
<text class="s m" x="318" y="38">City's secret count</text>
<path class="ln" d="M210,54 L96,92" marker-end="url(#b1603i)"/>
<path class="ln" d="M240,54 V92" marker-end="url(#b1603i)"/>
<path class="ln" d="M270,54 L384,92" marker-end="url(#b1603i)"/>
<rect class="bx" x="30" y="96" width="130" height="56" rx="5"/><text class="mono" x="95" y="120" text-anchor="middle">1847</text><text class="s m" x="95" y="140" text-anchor="middle">to City</text>
<rect class="bx" x="175" y="96" width="130" height="56" rx="5"/><text class="mono" x="240" y="120" text-anchor="middle">−923</text><text class="s m" x="240" y="140" text-anchor="middle">to Valley</text>
<rect class="bx" x="320" y="96" width="130" height="56" rx="5"/><text class="mono" x="385" y="120" text-anchor="middle">4076</text><text class="s m" x="385" y="140" text-anchor="middle">to Riverside</text>
<text class="s m" x="240" y="170" text-anchor="middle">one share alone: says nothing</text>
<path class="lo" d="M240,180 V196" marker-end="url(#b1603j)"/>
<rect class="bxo" x="110" y="200" width="260" height="36" rx="5"/><text class="mono s" x="240" y="223" text-anchor="middle">1847 − 923 + 4076 = 5000</text>
</svg>
<figcaption>Each hospital holds a random-looking piece; only the sum of all pieces gives the real count.</figcaption>
</figure>

Addition on secret shares is free — each party adds shares locally, and totals still line up. Multiplication is hard — it needs communication round between parties, which creates overhead. For aggregation and linear regression, SMPC is practical. For billion-parameter neural network training, communication blows up because every multiplication in forward and backward pass needs coordination.

Then dream scenario: **homomorphic encryption** (HE). HE lets you compute directly on encrypted data. Hospital encrypts patient records, sends ciphertext to cloud server, server runs model on ciphertext, returns encrypted result, hospital decrypts. Server never sees raw data.

First time I read about fully homomorphic encryption, I did not buy it. Computing on encrypted data sounds like magic. Reality is slower: **fully homomorphic encryption is 1,000 to 1,000,000 times slower than plaintext computation**. Neural network inference that takes 10 milliseconds in plaintext may take 10 seconds to 3 hours under FHE. Libraries like Microsoft SEAL and Zama's Concrete-ML have made strong progress, especially for simple models — logistic regression on encrypted medical records is practical now. Large transformer on encrypted data? Not yet.

Practical stack today looks like this: use federated learning + DP for model training. Use SMPC for secure aggregation and other small computations with 2 to 10 parties. Use HE for inference on sensitive data when latency is acceptable. Each tool blocks different threats, and production systems often layer them.

## The Law Catches Up: GDPR, CCPA, and Machine Unlearning

So far, problem was technical: how to protect privacy mathematically. There is also legal problem, and it changes system design.

**GDPR** (General Data Protection Regulation), effective in EU in 2018, sets rules that hit ML engineering directly. **Data minimization**: collect only features you need — 200- column profile table needs justification for every column. **Purpose limitation**: data collected for disease prediction cannot become insurance scoring without new consent. **Right to explanation** (Article 22): automated decisions with major effects need meaningful explanation, which ties to interpretability.

Hardest requirement is **Article 17: right to erasure**. Patient at City General can demand deletion. Deleting database row is easy. Hard part is model trained on that data. Model weights were shaped by patient's record. In real sense, model remembers patient. Question: retrain from scratch or not?

For three-hospital consortium, retraining federated model from scratch every time patient uses erasure rights could cost tens of thousands of dollars in compute and take days. That is **machine unlearning** problem. Probably hardest open problem in privacy engineering.

**CCPA** (California Consumer Privacy Act) creates similar pressure in US. It is less specific than GDPR about what "deletion" means for models, but direction is clear: regulators are moving toward requirement that trained models can remove individuals too.

Smartest engineering workaround is **SISA training** (Sharded, Isolated, Sliced, and Aggregated). Instead of one big model on all data, split data into, say, 10 shards and train separate sub-model on each shard. Prediction comes from ensemble of all 10 sub-models. When patient requests deletion, retrain only shard that held that data — one-tenth cost of full retrain.

```python
class SISATrainer:
    def __init__(self, model_fn, num_shards=10):
        self.model_fn = model_fn
        self.num_shards = num_shards
        self.shard_models = [None] * num_shards
        self.record_to_shard = {}

    def assign_record(self, record_id, shard_idx):
        self.record_to_shard[record_id] = shard_idx

    def train_shard(self, shard_idx, data, labels, epochs=10, lr=0.01):
        model = self.model_fn()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = loss_fn(model(data), labels)
            loss.backward()
            optimizer.step()
        self.shard_models[shard_idx] = model

    def predict(self, x):
        logits = []
        for m in self.shard_models:
            m.eval()
            with torch.no_grad():
                logits.append(m(x))
        return torch.stack(logits).mean(dim=0)

    def unlearn(self, record_id, remaining_data, remaining_labels):
        shard_idx = self.record_to_shard.pop(record_id)
        # Retrain only the affected shard — 1/10th the compute
        self.train_shard(shard_idx, remaining_data, remaining_labels)
```

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="SISA: data split into 10 shards, one sub-model per shard, prediction is the mean of the 10 sub-models' logits. Deleting a record in shard 3 retrains only sub-model 3."><title>SISA: data split into 10 shards, one sub-model per shard, prediction is the mean of the 10 sub-models' logits. Deleting a record in shard 3 retrains only sub-model 3.</title><desc>Each shard trains its own sub-model, so forgetting one record means retraining one shard, not everything.</desc>
<defs><marker id="b1603k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="28">shards</text>
<g>
<rect class="bx" x="20" y="36" width="40" height="30"/><text class="s" x="40" y="56" text-anchor="middle">S1</text>
<rect class="bx" x="64" y="36" width="40" height="30"/><text class="s" x="84" y="56" text-anchor="middle">S2</text>
<rect class="bxw" x="108" y="36" width="40" height="30"/><text class="s" x="128" y="56" text-anchor="middle">S3</text>
<rect class="bx" x="152" y="36" width="40" height="30"/><text class="s" x="172" y="56" text-anchor="middle">S4</text>
<rect class="bx" x="196" y="36" width="40" height="30"/><text class="s" x="216" y="56" text-anchor="middle">S5</text>
<rect class="bx" x="240" y="36" width="40" height="30"/><text class="s" x="260" y="56" text-anchor="middle">S6</text>
<rect class="bx" x="284" y="36" width="40" height="30"/><text class="s" x="304" y="56" text-anchor="middle">S7</text>
<rect class="bx" x="328" y="36" width="40" height="30"/><text class="s" x="348" y="56" text-anchor="middle">S8</text>
<rect class="bx" x="372" y="36" width="40" height="30"/><text class="s" x="392" y="56" text-anchor="middle">S9</text>
<rect class="bx" x="416" y="36" width="44" height="30"/><text class="s" x="438" y="56" text-anchor="middle">S10</text>
</g>
<path class="ln" d="M40,66 V92 M84,66 V92 M172,66 V92 M216,66 V92 M260,66 V92 M304,66 V92 M348,66 V92 M392,66 V92 M438,66 V92"/>
<path class="lw" d="M128,66 V92"/>
<rect class="bx" x="20" y="94" width="40" height="30"/><text class="s" x="40" y="114" text-anchor="middle">M1</text>
<rect class="bx" x="64" y="94" width="40" height="30"/><text class="s" x="84" y="114" text-anchor="middle">M2</text>
<rect class="bxw dash" x="108" y="94" width="40" height="30"/><text class="s wa" x="128" y="114" text-anchor="middle">M3</text>
<rect class="bx" x="152" y="94" width="40" height="30"/><text class="s" x="172" y="114" text-anchor="middle">M4</text>
<rect class="bx" x="196" y="94" width="40" height="30"/><text class="s" x="216" y="114" text-anchor="middle">M5</text>
<rect class="bx" x="240" y="94" width="40" height="30"/><text class="s" x="260" y="114" text-anchor="middle">M6</text>
<rect class="bx" x="284" y="94" width="40" height="30"/><text class="s" x="304" y="114" text-anchor="middle">M7</text>
<rect class="bx" x="328" y="94" width="40" height="30"/><text class="s" x="348" y="114" text-anchor="middle">M8</text>
<rect class="bx" x="372" y="94" width="40" height="30"/><text class="s" x="392" y="114" text-anchor="middle">M9</text>
<rect class="bx" x="416" y="94" width="44" height="30"/><text class="s" x="438" y="114" text-anchor="middle">M10</text>
<path class="ln" d="M40,124 L200,168 M84,124 L208,168 M128,124 L216,168 M172,124 L224,168 M216,124 L232,168 M260,124 L248,168 M304,124 L256,168 M348,124 L264,168 M392,124 L272,168 M438,124 L280,168"/>
<rect class="bxa" x="140" y="170" width="200" height="40" rx="5"/><text class="s" x="240" y="195" text-anchor="middle">mean of 10 logits</text>
<rect class="bxw" x="20" y="226" width="440" height="44" rx="5"/>
<text class="s" x="30" y="244">delete a record in S3: retrain only M3</text>
<text class="s wa" x="30" y="262">about 1/10 of a full retrain</text>
</svg>
<figcaption>Each shard trains its own sub-model, so forgetting one record means retraining one shard, not everything.</figcaption>
</figure>

**Exact unlearning** means retrained model matches one that never saw deleted record. SISA gives this. **Approximate unlearning** uses gradient-based tricks to push model away from deleted point's influence — faster, harder to verify. Regulators still have not settled required standard. Legal and technical meaning of "forgotten" is still being negotiated.

## Synthetic Data: Fake Records, Real Problems

Popular idea: stop protecting real data, generate fake data with same statistics instead. Train generative model — GAN, VAE, diffusion model — on real hospital records, then publish synthetic dataset. Synthetic records do not map to real patients, so re-identification sounds impossible.

In theory, free lunch. In practice, discounted lunch with hidden fees.

Without differential privacy during training, generative model can still memorize individual records. Membership inference attack on GAN can reveal whether specific patient's data trained it. Synthetic records look different, but model still carries information. **DP-GAN** — GAN trained with DP-SGD — gives formal guarantees, but quality drops hard. Downstream accuracy can fall 5 to 20 percentage points at ε between 2 and 5.

Synthetic data is genuinely great for one job: development and testing. Engineers can build and debug pipelines on synthetic records without touching real patient data. For regulatory compliance or publishable analysis, you still need differential privacy guarantees on generative model or formal privacy analysis showing synthetic data does not leak. Treat synthetic data as development convenience, not privacy guarantee.

## The Fundamental Tradeoff

Whole section comes back to one tension: privacy and utility pull opposite ways. Every tool here — DP noise, gradient clipping, federated training, encryption overhead — trades some performance or efficiency for privacy protection.

Three hospitals face this directly. With no privacy protections, they could pool records and train best model. With DP-SGD at ε = 1, model might lose 8 accuracy points — enough to cross line from clinically useful to useless. With federated learning, non-IID data adds convergence pain on top of DP noise. With homomorphic encryption, inference takes minutes instead of milliseconds.

No magic setting gives perfect privacy and perfect accuracy. But frontier can move. Larger datasets help because noise averages over more examples. Better accounting — Rényi DP and moments accountant — squeezes more utility from same budget. Pre-training on public data, then fine-tuning with DP on private data, is emerging strong pattern: model learns general features publicly, then uses small DP-protected step on sensitive data.

Honest answer for choosing ε: depends on system, people at risk, and cost of failure. Medical diagnosis model that could leak HIV status needs very different ε than emoji frequency counter. No universal right answer. Anyone selling one is selling something else too.

## Recall
1. What does a membership inference attack ask, and what signal does it use?
2. What do epsilon and delta control in differential privacy?
3. What two changes does DP-SGD make to normal SGD?
4. Why is federated learning not automatically private, and what three layers give real guarantees?
5. How does SISA training make machine unlearning cheaper?

<details><summary>Answers</summary>

1. "Was this specific data point in the training set?" It uses the gap in model behavior: higher confidence or lower loss on points the model saw in training.
2. Epsilon controls how much the output can change when one person's data is added or removed (the wall thickness). Delta is the probability that the guarantee fails catastrophically; it should be much smaller than 1/n.
3. Per-example gradient clipping to a maximum norm C (bounds sensitivity) and Gaussian noise added to the averaged clipped gradients (makes each update differentially private).
4. Shared gradients and model updates can leak data (gradient inversion reconstructs images). Real guarantees need federated learning, secure aggregation, and differential privacy noise together.
5. It splits the data into shards with one sub-model each and predicts with the ensemble. On a deletion request, only the shard that held the record is retrained (about one-tenth of the cost with 10 shards).

</details>

## Related on BackpropBytes
- [05 Deep Learning](../parts/05-deep-learning.html)
- [124 — Training loop stability](../topics/124-training-loop-stability.html)
- [12 MLOps](../parts/12-mlops.html)
