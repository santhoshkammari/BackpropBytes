# Trusting the explanations

A saliency map is not evidence. It is a claim about which pixels mattered to a model, produced by a procedure that can be wrong in several independent ways. This note collects the tests and the failure modes that separate a picture from an explanation: sanity checks, stability checks, manipulation attacks, debugging tests, and the practical question of which tool answers which question.

The short version:

1. A map must depend on the model. Test it by randomizing the weights.
2. A map must be stable. Test it with tiny input changes that keep the prediction.
3. A map must survive an adversary who wants to change it. Try to manipulate it.
4. A map must help you find a real bug. Test it against a known contamination.
5. No single method does all of this. Use a small panel of complementary tools.

## 1. The map can ignore the model

### Sanity Checks for Saliency Maps

Adebayo, Gilmer, Muelly, Goodfellow, Hardt and Kim (NeurIPS 2018) asked a simple question: does a saliency method actually depend on the trained weights and the training labels, or would it produce a similar picture for an untrained network? Their test borrows the logic of a randomization test. Compare the explanation from the trained model with the explanation from a copy whose weights (or labels) have been randomized, and measure how much the two maps agree.

Two versions were run:

- **Model parameter randomization.** Replace the weights layer by layer, from the top down, with random values. The output map should change as the model becomes less trained.
- **Data randomization.** Train the same architecture on data with shuffled labels. The map should change if it is sensitive to what the model learned.

The result was uncomfortable. Guided Backpropagation and Guided Grad-CAM were almost unchanged under both tests. In fact, Guided Backprop behaved much like an edge detector: its maps were largely a function of the input image, not of the network's parameters. Gradients and Grad-CAM passed: their maps degraded as the weights were randomized. The paper concluded that some widely deployed methods are independent of both the data and the model, and therefore cannot help with model-dependent tasks such as debugging.

This is the key mental shift. A beautiful map is not a pass. The correct first question is not "does it look right?" but "would it look the same if the model were random?"

### Checking the metrics, not only the maps

A map can pass a sanity check while the metric used to rank methods is broken. Tomsett, Harborne, Chakraborty, Gurram and Preece ("Sanity Checks for Saliency Metrics", AAAI 2020) showed that common fidelity metrics can be gamed. They proposed two checks for a metric itself:

- **RPC (random model, random parameter).** A metric should give a low score to an explanation of a randomly initialized model.
- **ABPC (area between performance curves).** Compare the metric's curve for a real explanation against the curve for a random one.

Many popular metrics failed. The lesson generalizes: every layer of the evaluation stack needs its own sanity check, including the metric.

### Remove and retrain

Hooker, Erhan, Kindermans and Kim (NeurIPS 2019) introduced ROAR, Remove And Retrain. Most deletion tests remove the "important" pixels and measure the drop in accuracy of the *same* model. That is unfair, because removing pixels pushes the input off the training distribution: the drop may measure distribution shift rather than feature importance. ROAR removes the estimated-important fraction, retrains the model on the modified data, and then measures accuracy. Under this protocol many popular methods were no better than a random ranking of pixels.

Rong, Leemann, Borisov, Kasneci and Kasneci (ICML 2022) found a related problem with pixel-perturbation metrics: the score is strongly affected by the *shape* of the removed region rather than the values of the removed pixels, i.e. information leaks through the shape. Their ROAD (Remove And Debias) evaluation removes that leak. Again: an explanation benchmark is itself a measuring instrument, and instruments need calibration.

### Stability and invariance

- **Input invariance.** Kindermans et al. ("The (Un)reliability of Saliency Methods", NeurIPS 2017 workshop; later a book chapter) showed that many saliency methods are not invariant to a constant shift in the input, even when the model's decision is unchanged. A preprocessing step that does not alter the model's behavior can still flip the attribution. This is a unit test that several methods fail.
- **Local robustness.** Alvarez-Melis and Jaakkola ("On the Robustness of Interpretability Methods", WHI 2018) argued that similar inputs should get similar explanations, quantified this with a local Lipschitz measure, and found that LIME and SHAP can be *less* robust than gradient-based methods. A brittle explanation is not a valid local proxy for the model.
- **Infidelity and sensitivity.** Yeh, Hsieh, Suggala, Inouye and Ravikumar (NeurIPS 2019) formalized two desiderata: an explanation should be faithful when the input is perturbed (low infidelity) and should not change wildly under noise (low sensitivity). They showed that the optimal explanation for sensitivity alone is a constant, useless map, which is a nice warning about single-number evaluation.

### Attention is not automatically an explanation

For transformers, attention weights are often shown as if they were attributions. Jain and Wallace ("Attention is not Explanation", NAACL 2019) found that attention distributions often do not correlate with other feature-importance measures, and that one can produce different attention distributions with the same prediction. Wiegreffe and Pinter ("Attention is not not Explanation", EMNLP 2019) pushed back: attention can still be useful if tested properly, and the adversarial-attention experiment is not decisive. Abnar and Zuidema ("Quantifying Attention Flow in Transformers", ACL 2020) proposed attention rollout and attention flow, which propagate attention through layers and correlate better with ablation and gradient-based importance than raw attention. The practical conclusion: raw attention is an internal signal, not an explanation. Treat it like any other map and test it.

## 2. The map can be changed without changing the prediction

### Adversarial examples, briefly

Szegedy et al. (2013) found that imperceptible perturbations can flip a classifier's prediction, and that the same examples transfer between models and even datasets. Goodfellow, Shlens and Szegedy ("Explaining and Harnessing Adversarial Examples", ICLR 2015) argued that the vulnerability is largely a consequence of linear behavior in high dimensions and proposed the fast gradient sign method (FGSM). Madry et al. (ICLR 2018) framed robustness as a min-max problem and showed that projected gradient descent (PGD) is a strong first-order attack. Ilyas et al. (NeurIPS 2019) showed that adversarial examples are not only bugs: datasets contain non-robust but predictive features, and a model trained on them is vulnerable by construction. Tsipras, Santurkar, Engstrom, Turner and Madry (ICLR 2019) proved a tension between standard accuracy and robust accuracy in a simple distribution, and noted that robust models learn features that align better with human perception.

Robustness claims also need adversarial evaluation. Athalye, Carlini and Wagner ("Obfuscated Gradients Give a False Sense of Security", ICML 2018) found that 7 of 9 ICLR-2018 defenses relied on obfuscated gradients; they circumvented 6 completely and 1 partially. RobustBench (Croce et al., NeurIPS 2021 Datasets and Benchmarks) standardized evaluation with AutoAttack and restricts entries to models that are deterministic, have useful input gradients, and do not run an optimization loop at inference.

### Explanations are fragile too

Ghorbani, Abid and Zou ("Interpretation of Neural Networks Is Fragile", AAAI 2019) added a tiny perturbation that keeps the predicted label but drastically changes the explanation. They measured this with top-k overlap and showed the effect for feature-importance maps, Integrated Gradients and DeepLIFT on ImageNet and CIFAR-10. So an explanation can be an artifact of an arbitrary point near the decision boundary, not a stable property of the decision.

Dombrowski et al. ("Explanations can be manipulated and geometry is to blame", NeurIPS 2019) showed that visually imperceptible perturbations can manipulate explanations almost arbitrarily while keeping the model output approximately constant. They related this to the geometry of the network and derived an upper bound on susceptibility, then proposed ways to make explanations more robust.

Heo, Joo and Moon ("Fooling Neural Network Interpretations via Adversarial Model Manipulation", NeurIPS 2019) attacked the *model* instead of the input: fine-tune the model so that accuracy is preserved but the explanations change completely. LRP, Grad-CAM and SimpleGrad were all fooled, in both "passive" and "active" variants, and the effect transferred across explanation methods. If a model provider can tune the network to show you a nice map, the map is not a guarantee.

Slack, Hilgard, Jia, Singh and Lakkaraju ("Fooling LIME and SHAP", AIES 2020) applied the same idea to post-hoc, model-agnostic methods: a biased classifier can be made to look unbiased to LIME and SHAP. This matters in high-stakes settings where explanations are used as an audit.

### Robustness and explanations are linked

The connection runs both ways. Robust models tend to have more human-aligned saliency maps (Tsipras et al. 2019 observed this; Etmann, Lunz, Maass and Schönlieb, ICML 2019, quantified it as alignment between the input and its saliency map and tied it to distance from the decision boundary). Conversely, explanations of non-robust models are fragile because the model itself is fragile: a small change in the input can cross a nearby boundary and change everything.

Practical consequence: evaluating an explanation on a non-robust model without an adversarial input test is like evaluating a bridge without load. Use PGD or AutoAttack to check whether the explanation survives inside the epsilon-ball.

## 3. Different tools answer different questions

No single method answers "why". The methods form a small panel, each with a different question, cost and failure mode. Mixing them is not indecision; it is triangulation.

| Method | Question it answers | Cost | Main failure mode |
| --- | --- | --- | --- |
| Vanilla gradient | Which input pixels have local influence? | 1 backward pass | Noise; saturation; not invariant to input shift (Kindermans) |
| SmoothGrad | Where is the gradient consistently influential? | Many backward passes | Averages away sharp but real features; still a local sensitivity |
| Integrated Gradients | How does the score change along a path from a baseline? | Many backward passes | Depends on the baseline; completeness holds only for that path |
| Grad-CAM / CAM | Which spatial regions does a chosen layer support? | 1 forward + 1 backward | Very coarse (7×7 for ResNet-50 at 224); can fail sanity checks if built on Guided Backprop |
| Score-CAM | Which activation channels actually raise the class score? | Many forward passes | Expensive; channel count drives cost |
| Occlusion / RISE | Which regions, when removed, lower the score? | Hundreds to thousands of forward passes | Perturbation distribution matters (blur vs black vs noise); can be gamed |
| Meaningful perturbation (Fong & Vedaldi) | Which minimal mask best explains the score under a defined deletion? | Optimization per image | Artifact attractor: the mask may find a border or stamp, not the object |
| Attention rollout | How does attention flow from input tokens through layers? | Cheap, one forward | Still not an attribution; layers are mixed heuristically |
| TCAV | Is a human-defined concept (stripes, color) important for a class? | Concept datasets + many passes | CAV quality depends on the chosen examples; statistical noise |
| Feature visualization | What pattern maximizes a neuron or channel? | Optimization per unit | Produces patterns the model likes, not necessarily ones it uses on real data |

Two useful grouping principles:

- **Local input attribution** (gradient family, IG, SmoothGrad) is cheap and fine-grained, but noisy and unstable.
- **Perturbation-based** methods (occlusion, RISE, meaningful perturbation, Score-CAM) are expensive but closer to causal: they ask what happens when information is removed. They still depend on the perturbation operator, and the deletion distribution can create artifacts.
- **Concept and feature-level** methods (TCAV, feature visualization) answer a different question: what kind of thing does the model respond to, rather than where in this image.
- **Internal** methods (attention, layer CAM) are cheap windows into the network but need external validation before being called explanations.

Fong and Vedaldi made an important point that applies to the whole panel: explanations are attracted to artifacts. A mask that suppresses the class score may find a black border, a stamp, or a ruler, because those are easy to remove and were spuriously predictive. That is not a failure of the method; it is a finding about the model. But you must be able to tell the two apart.

## 4. A debugging playbook

The purpose of a trusting-explanation workflow is not to decorate a slide. It is to find and fix a bug. A practical loop:

**Symptom: accuracy is suspiciously high.**
- Test for leakage first. Kaufman, Rosset, Perlich and Stitelman ("Leakage in data mining", KDD 2011; TKDD 2012) formalized leakage as information about the target that should not be available at prediction time, and recommended legitimacy tags plus a learn-predict separation. Their examples include the INFORMS 2008 breast cancer challenge, where a patient ID was strongly correlated with the target, and KDD Cup 2007, where overlapping data across tasks leaked the answer.
- Quick check: shuffle a column, drop an ID, or train on a subset of features. If the score barely moves, you may be reading the label.

**Symptom: the model works in-distribution but fails outside.**
- Zech et al. (PLOS Medicine 2018) trained pneumonia CNNs on chest radiographs from two hospital systems. Internal AUC was 0.931; at a third hospital it fell to 0.815. A CNN trained only to identify the source hospital reached 99.95% on NIH and 99.98% on Mount Sinai images. Pneumonia prevalence was 34.2% at Mount Sinai against 1.2% and 1.0% at the other sites, so sorting by hospital alone gave AUC 0.861. The model had learned the hospital.
- The explanation for this is not a pixel map: it is a dataset audit. Stratify by site, by scanner, by department, and by acquisition protocol. Use an external test set.

**Symptom: the saliency map highlights the border, a ruler, or a colored mark.**
- This is a real finding. Winkler et al. (JAMA Dermatology 2019) showed that gentian-violet surgical ink on dermoscopic images changed the performance of a melanoma CNN; the unmarked set had sensitivity 95.7%, specificity 84.1% and ROC AUC 0.969. Follow-up work (Winkler et al., European Journal of Cancer 2021) examined ruler and scale-bar artifacts too. The fix is not a better map; it is masking or standardizing the artifact, or collecting images without it.
- The general name is shortcut learning (Geirhos et al., Nature Machine Intelligence 2020): a model uses a feature that is predictive in the dataset but not causal for the task.

**Symptom: the model's attention looks right but behavior is wrong.**
- Do not trust the map. Run a deletion test on the highlighted region and a preservation test on the rest. If deleting the highlighted region does not change the score, the map is not faithful.
- Compare at least two methods with different assumptions (a gradient method and a perturbation method). Agreement is weak evidence; disagreement is a finding to investigate.

**Symptom: the model is right for the wrong reason, but you only have a global story.**
- Use SpRAy (Lapuschkin et al., Nature Communications 2019): compute relevance maps for many samples, cluster them, and inspect the clusters. Their Clever Hans examples show models using a horse tag or background text rather than the animal. The same approach found a model that used a copyright watermark.
- Or use TCAV to test a specific hypothesis ("is fur important for wolf vs husky?") with concept examples.

**Symptom: the explanation changed after a retrain, but accuracy did not.**
- This is expected. Explanations are not identifiable. Check stability across seeds and folds before drawing conclusions from one map. If a claim depends on a single explanation, it is not a claim yet.

**Symptom: you are about to ship a robust model.**
- Evaluate with AutoAttack or an adaptive attack, not with FGSM alone. Check that the model satisfies the assumptions of the attack (non-zero gradients, no randomness, no inference-time optimization), or use an attack designed for the defense. Report clean and robust accuracy together.

## 5. The toolbox

- **Captum** (Meta, PyTorch): one API for primary, layer and neuron attribution: gradients, Integrated Gradients, SmoothGrad, Grad-CAM, Occlusion, LRP variants, DeepLIFT, and noise tunnel. Also ships infidelity and sensitivity metrics. Best for a quick panel of methods on one model.
- **pytorch-grad-cam** (jacobgil): a large collection of CAM variants (Grad-CAM, Grad-CAM++, Score-CAM, Eigen-CAM, Layer-CAM, XGrad-CAM, FullGrad) with hooks for CNNs and Vision Transformers. Best when you specifically want CAM-family comparisons.
- **SHAP** (Lundberg & Lee, NeurIPS 2017): Shapley-value attributions with a unified additive framework and several explainers (Kernel, Tree, Deep, Gradient). Model-agnostic in its Kernel form; expensive because it samples coalitions. Best for tabular and for a theoretically grounded attribution.
- **LIME** (Ribeiro, Singh & Guestrin, KDD 2016): fit a sparse linear model around one prediction using perturbed samples. Cheap and model-agnostic, but unstable: the sampled neighborhood and the segmentation determine the answer.
- **Quantus** (JMLR 2023): a library of 30+ evaluation metrics across faithfulness, robustness, localization, complexity, axiomatic and randomization categories. Use it to evaluate explanations rather than eyeballing them.
- **OpenXAI** (NeurIPS 2022 Datasets and Benchmarks): a benchmark with datasets, models, explanation methods, 22 metrics and public leaderboards for faithfulness, stability and fairness.
- **Foolbox** (Rauber, Brendel & Bethge): adversarial attacks for PyTorch, TensorFlow and JAX. **ART** (IBM Adversarial Robustness Toolbox): attacks and defenses across data types, including tabular. **RobustBench** / **AutoAttack**: standardized robustness evaluation and a model zoo.

A minimal, honest workflow that uses only a few of these:

```
one model + one image
├── map from a gradient method      (Captum: IG, SmoothGrad)
├── map from a perturbation method  (Captum: Occlusion; or RISE)
├── sanity check: randomize weights (must change the map)
├── stability check: ±epsilon input (must not change the map much)
└── deletion test: remove top-k     (score must drop)
```

If the four checks disagree, believe the deletion test over the pretty picture, and believe the external test set over both.

## 6. What to remember

- A saliency method is a hypothesis, not a measurement. Every hypothesis needs a test.
- The cheapest test is weight randomization; the strongest is remove-and-retrain; the most realistic is an external dataset.
- Explanations are fragile by construction: small input changes, a fine-tune of the model, or a different random seed can change them without changing accuracy.
- Every method has a blind spot. Gradient methods are noisy and can be insensitive to the model (Guided Backprop); CAM methods are coarse; perturbation methods depend on the perturbation; attention is not attribution; concept methods depend on the concepts you chose.
- The best explanation is often a data audit: the bug is in the dataset (hospital stamp, ruler, ink, leakage), and the map is only the pointer that made you look.
