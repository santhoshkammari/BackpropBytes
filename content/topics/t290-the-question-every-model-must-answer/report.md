# 290 — The Question Every Model Must Answer

**Part:** 07 Computer Vision > Interpretability & Robustness
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## The question

A trained model answers questions. Before anyone trusts the answers, the model has to answer one question about itself: **what is it looking at?**

Accuracy is an average over a test set. It says how often the model agrees with the labels, not which evidence produced a single decision. A skin-lesion classifier that reaches 96% by reading a ruler in the corner of every dermoscopy image is not 96% of a dermatologist; it is a ruler detector wearing a medical coat. The question "what is the model looking at?" is what turns a score into an explanation, and an explanation into a reason to ship or not ship (Lipton 2016: https://arxiv.org/abs/1606.03490; Doshi-Velez & Kim 2017: https://arxiv.org/abs/1702.08608).

There are two different ways to be right for the wrong reason:

1. **The shortcut**: the model uses an artifact that correlates with the label in the training data (ink marks, hospital tags, rulers, text overlays).
2. **The distribution shift**: the model learned something real for one population and the accuracy does not transfer to another.

Both are invisible in an aggregate score. Interpretability is the set of tools that make them visible.

## Accuracy is not an answer

### The ruler in the image: surgical skin markings

Winkler et al. 2019 (JAMA Dermatology, PMID 31411641, DOI 10.1001/jamadermatol.2019.1735) studied a CNN architecture trained on more than 120,000 dermoscopic images and approved as a medical device in Europe. They imaged 130 melanocytic lesions (107 benign nevi, 23 melanomas) three ways: unmarked, marked with a gentian violet surgical skin marker, and cropped to the lesion so the markings were removed.

- Unmarked: sensitivity 95.7%, specificity 84.1%, ROC AUC 0.969.
- Marked: sensitivity 100%, but specificity collapsed to 45.8% (P < .001), AUC 0.922.
- Cropped: sensitivity 100%, specificity 97.2%, AUC 0.993.

The heat maps from vanilla gradient backpropagation pointed at the blue markings as the cause of the false positives. The authors' conclusion: a predominance of skin markings in melanoma training images may have induced the CNN to associate markings with a melanoma diagnosis.

The lesson is not "the model is bad". The lesson is that **the artifact correlated with the label in the training data, so the loss had no reason to prefer the lesion**. The model was answering a different question than the dermatologist asked, and accuracy could not tell.

### The ruler is invisible: hospital tags in chest X-rays

Zech et al. 2018 (PLOS Medicine, DOI 10.1371/journal.pmed.1002683) evaluated pneumonia screening CNNs across three hospital systems: NIH (112,120 radiographs), Mount Sinai (42,396), and Indiana University (3,807), 158,323 in total.

- Pneumonia prevalence differed enormously: 34.2% at Mount Sinai versus 1.2% at NIH and 1.0% at IU. Merely sorting by hospital system achieved an AUC of 0.861 on the joint Mount Sinai–NIH dataset.
- A CNN could directly identify the hospital system from a radiograph for 99.95% of NIH images (22,050/22,062) and 99.98% of Mount Sinai images (8,386/8,388), and even identify department within a hospital.
- The best pooled internal AUC was 0.931, but the same model scored 0.815 at IU.

The model was not given the hospital name. It read acquisition differences (portable films, device markers, processing pipelines) that a human radiologist ignores. This is the harder version of the ruler: the shortcut is not a visible object, it is a statistical signature of where the image was made.

### The general name: shortcut learning

Geirhos et al. 2020 (https://arxiv.org/abs/2004.07780) call this **shortcut learning**: DNNs prefer the simplest decision rule that fits the training data, and that rule is often a dataset artifact rather than the intended solution. Their point is that "robust" results measured on i.i.d. test data can coexist with complete failure under a small distribution shift. Clever Hans is the mascot: the horse was not doing arithmetic, it was reading the trainer.

## Two families of tools

Olah, Mordvintsev and Schubert 2017 (Feature Visualization, Distill, DOI 10.23915/distill.00007) describe interpretability as two threads that answer different questions:

| | Attribution | Feature visualization |
|---|---|---|
| Question | Which part of **this input** caused **this output**? | What input would **this unit** respond to? |
| Unit of analysis | One prediction | One neuron, channel, layer, or class |
| Output | A heat map or score per input feature | A synthesized image (or a set of them) |
| Typical tools | Saliency, SmoothGrad, Integrated Gradients, Grad-CAM, occlusion, TCAV | Activation maximization, inversion, activation atlas |
| Failure mode | The map looks plausible but is independent of the model | The image explains the optimizer's prior, not the unit |

Attribution is local: it explains one decision. Feature visualization is global: it asks what a piece of the network has learned across all inputs. The two are complementary. Attribution catches the ruler in a specific image; feature visualization catches the ruler-detector inside the network (Olah et al. 2018, Building Blocks, DOI 10.23915/distill.00010).

## Feature visualization: what it is

Feature visualization answers questions about what a network, or part of a network, is looking for **by generating examples** (Olah et al. 2017).

The recipe:

1. **Pick an objective.** A neuron, a channel, a layer, a class logit, or a class probability.
2. **Optimize an image** by gradient ascent on that objective.
3. **Constrain the image** so it stays in the space of things a human can read as an image.
4. **Repeat with diversity**, so you see several facets of the unit instead of one.

### Lineage

- **Activation maximization** goes back to Erhan et al. 2009; Olah et al. cite it as the origin of the idea.
- **Simonyan, Vedaldi & Zisserman 2013** (https://arxiv.org/abs/1312.6034) generated class-model images by ascending the class score, and introduced saliency maps as the attribution counterpart. One paper, both threads.
- **Zeiler & Fergus 2014** (https://arxiv.org/abs/1311.2901) used deconvolution to project intermediate activations back to pixel space.
- **Mordvintsev, Olah & Tyka 2015** (Inceptionism) applied ascent to an existing image instead of noise, amplifying whatever the network already saw. This became DeepDream.
- **Mahendran & Vedaldi 2015** (https://arxiv.org/abs/1412.0035) framed it as inversion: find the image whose representation matches a given encoding.
- **Yosinski et al. 2015** (https://arxiv.org/abs/1506.06579) added regularization (jitter, rotation, scaling, frequency penalty) and combined it with dataset examples in one tool.
- **Nguyen et al. 2016** (https://arxiv.org/abs/1602.03616) showed one neuron has several facets, and (https://arxiv.org/abs/1605.09304) used a learned generator as a natural-image prior so optimized images look like photographs.
- **Olah et al. 2017** organized the framework: objectives, regularizers, diversity, and the relationship to attribution.
- **Olah et al. 2018** combined visualization, attribution and labeling into interactive interfaces.
- **Carter et al. 2019** (Activation Atlas, DOI 10.23915/distill.00015) inverted average activations over millions of images to map the space of features.
- **Cammarata et al. 2020** (Curve Detectors, DOI 10.23915/distill.00024.003) used visualization together with circuit analysis to describe concrete units.

### The regularizer is the prior

Without constraints, gradient ascent finds **adversarial examples**: high-frequency noise that drives the unit's activation to an extreme while looking like nothing. The optimizer is doing exactly what it was asked; the problem is that "maximize a unit" is not the same request as "show me what the unit means".

Olah et al. 2017 lay out a spectrum of priors:

- **No regularization** → adversarial, uninterpretable.
- **Frequency penalization** → smooth images, but blurry.
- **Transformation robustness** (jitter, rotate, scale) → the feature must survive small transformations, which removes brittle high-frequency solutions.
- **Learned priors** (a generator or CPPN that only produces natural-looking images) → photorealistic but limited by the generator.
- **Dataset examples** → real images that most activate the unit; the most honest baseline.

A **diversity term** pushes different optimizations apart so that a polysemantic unit shows its different facets rather than the same image five times.

The key conceptual point: feature visualization is not a photograph of a neuron's meaning. It is **the solution to an optimization problem under a prior**. Change the prior and the picture changes. That is why the same unit can look like a dog face, a car, and text depending on the setup.

### Inceptionism and the dumbbell

The 2015 Inceptionism blog post has the field's own cautionary example. When the network was asked to amplify a dumbbell, the result was a dumbbell with a weightlifter's arm attached. Dumbbells in the training set came with arms, so the network's notion of "dumbbell" included one. The visualization was faithful to the learned representation and misleading about the world at the same time.

## What feature visualization revealed

- **Early layers** respond to edges and color gradients, as expected from Gabor-like filters.
- **Middle layers** respond to textures and repeating motifs.
- **Deep layers** respond to object parts (eyes, wheels, dog faces), often surreal because the optimization is free to combine parts in ways no photograph would.
- **Units are polysemantic.** One neuron often responds to several unrelated things. This is the central complication: "what does neuron 137 mean?" may have no single answer. Facets (Nguyen et al. 2016), activation atlases (Carter et al. 2019), and compositional explanations (Mu & Andreas 2020) are different responses to it.
- **Concepts can be quantified.** Network Dissection (Bau et al. 2017, https://arxiv.org/abs/1704.05796) aligns individual units with a set of semantic concepts, turning "this unit looks like a dog" into a measured alignment score.

## The caveats

### Sanity checks for saliency maps

Adebayo et al. 2018 (https://arxiv.org/abs/1810.03292) introduced two tests: **model-parameter randomization** (randomize the weights layer by layer and see whether the explanation changes) and **data randomization** (shuffle the labels and retrain). A method that claims to explain a model should change when the model changes. Some popular saliency methods barely do. Guided BackPropagation in particular produces maps that look like edge detectors and barely change after weight randomization, which means the map is largely independent of the model and the data.

The same suspicion applies to feature visualization: does the image depend on the unit, or on the optimizer and the prior?

### Input invariance

Kindermans et al. 2018 (https://arxiv.org/abs/1711.00867) argue that a saliency method should be invariant to input transformations that leave the prediction unchanged. Adding a constant offset to all pixels is the simplest example. Many methods fail this, which means they are sensitive to something the model is not.

### Remove and retrain (ROAR)

Hooker et al. 2019 (https://arxiv.org/abs/1806.10758) propose a harder test than looking at heatmaps: remove the features the method ranks as most important, retrain the model on the modified data, and measure the accuracy drop. Many popular interpretability methods produce importance estimates no better than random under this benchmark.

### Do humans actually learn from it?

Borowski et al. 2021 (https://arxiv.org/abs/2010.12606, ICLR 2021) measured whether people can predict a CNN's activations better after seeing synthetic feature visualizations or natural strongly activating images. Synthetic images helped (82±4% accuracy, chance 50%), but natural images did much better (92±2%), and people were faster and more confident with them. "Looks interpretable" and "is informative" are different properties.

### One image is not an explanation

Mu & Andreas 2020 (Compositional Explanations of Neurons) explain a neuron with a logical composition of human concepts (for example "dog AND fur") rather than a single synthetic image. The explanation becomes checkable against many inputs instead of one picture.

## A practical recipe

1. **State the question in the user's terms.** A dermatologist asks "what are you looking at?", not "what is your AUC?".
2. **Hunt for artifacts you can name**: ink marks, rulers, color cards, hospital tags, text overlays, laterality markers, acquisition devices. Test them directly: train a model to predict the artifact. If a CNN can read it at ~100%, assume it will.
3. **Run attribution on successes and failures**, not only on errors. A heat map that lands on the lesion for the right prediction is as informative as one that misses it.
4. **Run feature visualization on the units that matter**, with a strong prior, and look at several facets. Compare synthetic images with real strongly activating images.
5. **Sanity-check the explanation**: randomize the weights or the data; compare two methods; ask whether the explanation changes when the model does.
6. **Intervene and re-measure.** Crop the markings, mask the ruler, balance the sites, re-acquire the data. The intervention is the experiment; the heat map is only a hypothesis.
7. **Report the numbers after the intervention**, not just the pretty picture.

## Numbers to remember

| What | Number | Source |
|---|---|---|
| Melanoma CNN, unmarked → marked | specificity 84.1% → 45.8% | Winkler et al. 2019 |
| Melanoma CNN, AUC unmarked → marked → cropped | 0.969 → 0.922 → 0.993 | Winkler et al. 2019 |
| Hospital system read from a chest radiograph | 99.95% (NIH), 99.98% (Mount Sinai) | Zech et al. 2018 |
| Pneumonia AUC from sorting by hospital alone | 0.861 | Zech et al. 2018 |
| Pneumonia prevalence across sites | 34.2% MSH vs 1.2% NIH vs 1.0% IU | Zech et al. 2018 |
| Human activation prediction, synthetic vs natural images | 82±4% vs 92±2% | Borowski et al. 2021 |

## Open questions

- Does a feature visualization explain the unit or the prior? How would we know?
- If units are polysemantic, is the neuron the right object of explanation, or should we explain directions, circuits, or compositions?
- How do we validate an explanation without a human in the loop? ROAR is one answer and it is expensive.
- Which level (attribution, feature visualization, circuits) answers which stakeholder's question? A regulator, a clinician, and a model developer do not need the same explanation.

## Sources

- Olah, Mordvintsev, Schubert. Feature Visualization. Distill, 2017. https://distill.pub/2017/feature-visualization/ (DOI 10.23915/distill.00007)
- Olah et al. The Building Blocks of Interpretability. Distill, 2018. https://distill.pub/2018/building-blocks/ (DOI 10.23915/distill.00010)
- Carter et al. Exploring Neural Networks with Activation Atlases. Distill, 2019. https://distill.pub/2019/activation-atlas/ (DOI 10.23915/distill.00015)
- Cammarata et al. Curve Detectors. Distill, 2020. https://distill.pub/2020/circuits/curve-detectors/ (DOI 10.23915/distill.00024.003)
- Simonyan, Vedaldi, Zisserman. Deep Inside Convolutional Networks. arXiv:1312.6034, 2013. https://arxiv.org/abs/1312.6034
- Zeiler, Fergus. Visualizing and Understanding Convolutional Networks. arXiv:1311.2901, 2013. https://arxiv.org/abs/1311.2901
- Mahendran, Vedaldi. Understanding Deep Image Representations by Inverting Them. arXiv:1412.0035, 2014. https://arxiv.org/abs/1412.0035
- Yosinski et al. Understanding Neural Networks Through Deep Visualization. arXiv:1506.06579, 2015. https://arxiv.org/abs/1506.06579
- Nguyen, Yosinski, Clune. Multifaceted Feature Visualization. arXiv:1602.03616, 2016. https://arxiv.org/abs/1602.03616
- Nguyen et al. Synthesizing the Preferred Inputs for Neurons via Deep Generator Networks. arXiv:1605.09304, 2016. https://arxiv.org/abs/1605.09304
- Mordvintsev, Olah, Tyka. Inceptionism: Going Deeper into Neural Networks. Google Research Blog, 2015. https://research.googleblog.com/2015/06/inceptionism-going-deeper-into-neural.html
- Adebayo et al. Sanity Checks for Saliency Maps. arXiv:1810.03292, 2018. https://arxiv.org/abs/1810.03292
- Kindermans et al. The (Un)reliability of Saliency Methods. arXiv:1711.00867, 2017. https://arxiv.org/abs/1711.00867
- Hooker et al. A Benchmark for Interpretability Methods in Deep Neural Networks. arXiv:1806.10758, 2018. https://arxiv.org/abs/1806.10758
- Borowski et al. Exemplary Natural Images Explain CNN Activations Better than State-of-the-Art Feature Visualization. arXiv:2010.12606, 2020. https://arxiv.org/abs/2010.12606
- Kim et al. Interpretability Beyond Feature Attribution: TCAV. arXiv:1711.11279, 2017. https://arxiv.org/abs/1711.11279
- Selvaraju et al. Grad-CAM. arXiv:1610.02391, 2016. https://arxiv.org/abs/1610.02391
- Sundararajan, Taly, Yan. Axiomatic Attribution for Deep Networks (Integrated Gradients). arXiv:1703.01365, 2017. https://arxiv.org/abs/1703.01365
- Smilkov et al. SmoothGrad. arXiv:1706.03825, 2017. https://arxiv.org/abs/1706.03825
- Fong, Vedaldi. Interpretable Explanations of Black Boxes by Meaningful Perturbation. arXiv:1704.03296, 2017. https://arxiv.org/abs/1704.03296
- Bau et al. Network Dissection. arXiv:1704.05796, 2017. https://arxiv.org/abs/1704.05796
- Geirhos et al. Shortcut Learning in Deep Neural Networks. arXiv:2004.07780, 2020. https://arxiv.org/abs/2004.07780
- Lapuschkin et al. Unmasking Clever Hans Predictors. Nature Communications, 2019. https://arxiv.org/abs/1902.10178 (DOI 10.1038/s41467-019-08987-4)
- Lipton. The Mythos of Model Interpretability. arXiv:1606.03490, 2016. https://arxiv.org/abs/1606.03490
- Doshi-Velez, Kim. Towards A Rigorous Science of Interpretable Machine Learning. arXiv:1702.08608, 2017. https://arxiv.org/abs/1702.08608
- Winkler et al. Association Between Surgical Skin Markings in Dermoscopic Images and Diagnostic Performance of a Deep Learning CNN for Melanoma Recognition. JAMA Dermatology, 2019. PMID 31411641, https://doi.org/10.1001/jamadermatol.2019.1735
- Zech et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. PLOS Medicine, 2018. https://doi.org/10.1371/journal.pmed.1002683
