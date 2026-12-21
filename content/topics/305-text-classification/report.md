# 305 — Text Classification: Sorting Mail into Bins

**Part:** 08 NLP & Applications
**Status:** done
**Started:** 2026-12-22
**Method:** Read the long reads in this section first, then primary sources (papers, dataset pages, library docs), and cross-check every number.

## What we are looking at

One mail arrives and four different questions can be asked about it:

- Is it spam? Two answers: spam or not spam. **Binary classification.**
- Which team should handle it: billing, travel, engineering, newsletter? One of many. **Multiclass classification.**
- What does the sender want done: cancel, refund, reschedule, unsubscribe, reply? **Intent detection.**
- Which tags apply, and how does the sender feel: invoice + urgent + angry? Several at once. **Multi-label classification** and **sentiment analysis.**

All four are the same supervised shape: learn a function from text to labels. What changes is the output space (one bit, one of K, a set of L), and the output space decides the head, the loss and the metric. That is the whole topic in one sentence.

The running example is mail because it is the canonical one: Jurafsky and Martin open their text-classification chapter with "sorting mail", and Gmail ships exactly this product (Primary, Social, Promotions, Updates, Forums). The same machinery labels tickets, reviews, news and legal documents.

## Deep reads: source notes

### Source 1: Jurafsky & Martin, Speech and Language Processing, ch. 4 (draft 2026)
**URL:** https://web.stanford.edu/~jurafsky/slp3/4.pdf

- Text classification = assigning a category to an input; examples include letters, words, faces, mail, homework grades.
- Binary logistic regression: `z = w·x + b`, then `P(y=1|x) = σ(z) = 1/(1+e^-z)`.
- The confusion matrix is the base of evaluation: true positive, false positive, false negative, true negative.
- `precision = tp/(tp+fp)`, `recall = tp/(tp+fn)`, `accuracy = (tp+tn)/(tp+fp+tn+fn)`.
- Accuracy fails under imbalance: a "no pie" classifier on a million tweets (100 positive) scores 99.99% and finds nothing.
- `F1 = 2PR/(P+R)` is the harmonic mean; β > 1 favors recall, β < 1 favors precision.
- **Macroaveraging**: compute the metric per class, then average over classes. **Microaveraging**: pool all decisions into one confusion matrix, then compute.
- [checked]

### Source 2: NLTK book, ch. 6 "Learning to Classify Text"
**URL:** https://www.nltk.org/book/ch06.html

- Supervised classification = a feature extractor plus a learning algorithm; train on labelled examples, predict on unseen input.
- Classic text models: naive Bayes, decision trees, maximum entropy (logistic regression).
- Metrics section repeats precision, recall, F-measure `2PR/(P+R)`, confusion matrices, and cross-validation.
- Cross-validation exists because a small held-out test set gives a noisy estimate, while a large one shrinks training data.
- [checked]

### Source 3: Pang, Lee & Vaithyanathan (2002), "Thumbs up?"
**URL:** https://aclanthology.org/W02-1011/

- 1,400 movie reviews, 700 positive and 700 negative, three-fold cross-validation.
- Unigram-presence accuracy: Naive Bayes 81.0, maximum entropy 80.4, SVM 82.9 (percent).
- Human word-list baselines scored 58%, 64%, and 69% (the last peeked at test statistics).
- The same classifiers reach 90%+ on topic categorization; **sentiment is harder than topic**.
- Negation tagging (marking words between "not" and the next punctuation) is a cheap sentiment-specific feature.
- [checked]

### Source 4: Socher et al. (2013), Sentiment Treebank
**URL:** https://aclanthology.org/D13-1170/

- 11,855 sentences from movie reviews, with fine-grained sentiment labels on **215,154 phrases** in their parse trees.
- Five labels from very negative to very positive; binary positive/negative is derived from them.
- Recursive Neural Tensor Network pushed single-sentence positive/negative accuracy from 80% to **85.4%**; fine-grained phrase accuracy **80.7%**.
- [checked]

### Source 5: Maas et al. (2011), IMDb large movie review dataset
**URL:** https://aclanthology.org/P11-1015/ · https://ai.stanford.edu/~amaas/data/sentiment/

- 50,000 polarized movie reviews, 25,000 train and 25,000 test, plus 50,000 unlabeled reviews.
- Labels come from star ratings: a review counts as positive at 7/10 or above and negative at 4/10 or below, so the task is unambiguous.
- This became the standard document-level sentiment benchmark.
- [checked]

### Source 6: Demszky et al. (2020), GoEmotions
**URL:** https://arxiv.org/abs/2005.00547

- 58,009 Reddit comments, manually annotated with **27 emotion categories plus Neutral**.
- A comment can carry more than one emotion: it is a multi-label problem, not a single-label one.
- Split: 43,410 train, 5,426 validation, 5,427 test.
- A BERT baseline reaches an average F1 of about .46 across the taxonomy, so fine-grained emotion is far from solved.
- [checked]

### Source 7: 20 Newsgroups
**URL:** http://qwone.com/~jason/20Newsgroups/ · https://scikit-learn.org/stable/datasets/real_world.html

- About 20,000 newsgroup documents, nearly evenly spread over 20 topic classes; some groups are very close (pc vs mac hardware), some unrelated (misc.forsale vs religion).
- The scikit-learn loaded version has 18,846 documents and 20 classes.
- It is the standard "easy" topic classification benchmark.
- [checked]

### Source 8: Zhang, Zhao & LeCun (2015), AG News
**URL:** https://arxiv.org/abs/1509.01626 · https://huggingface.co/datasets/fancyzhx/ag_news

- Four news classes (World, Sports, Business, Sci/Tech), 120,000 train and 7,600 test examples.
- Built for character-level ConvNets, with bag-of-words and n-gram baselines.
- [checked]

### Source 9: Reuters-21578
**URL:** https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html

- Reuters newswire from 1987, indexed with topic categories. I downloaded the corpus and counted **21,578 documents** and **135 topic strings** in `all-topics-strings.lc.txt`.
- Many categories have only a handful of documents; most work keeps only the categories with enough examples.
- It is the classic multi-label text benchmark because one article often carries several topics.
- [checked]

### Source 10: Blei, Ng & Jordan (2003), LDA
**URL:** https://www.jmlr.org/papers/v3/blei03a.html

- Generative model: each document is a mixture over topics, each topic a distribution over words.
- Inference gives each document a topic-proportion vector.
- **It is unsupervised**: it finds latent topics, it does not predict your bins. Topic proportions can become features for a classifier, but LDA is not a classifier.
- [checked]

### Source 11: Larson et al. (2019), CLINC150
**URL:** https://arxiv.org/abs/1909.02027 · https://github.com/clinc/oos-eval

- **150 intents over 10 domains**, plus out-of-scope (OOS) queries.
- Full split: 100 train, 20 validation, 30 test per intent; 100 train and validation OOS; 1,000 test OOS.
- Main finding: classifiers do well on in-scope intents but struggle to recognize OOS queries. A closed label set will still answer something.
- [checked]

### Source 12: Coucke et al. (2018), Snips Voice Platform
**URL:** https://arxiv.org/abs/1805.10190

- Embedded spoken-language understanding for small devices, built for privacy by design.
- The released NLU benchmark covers **seven intents** with more than 2,000 crowd-generated queries per intent.
- [checked]

### Source 13: ATIS (via the JointSLU data)
**URL:** https://github.com/yvchen/JointSLU

- Air-travel information utterances with an intent label and per-token slot tags.
- I counted the files: **4,978 train** and **893 test** utterances, 22 distinct intent strings in train (including composites such as `atis_flight#atis_airfare`).
- Intent classification and slot filling are taught together here because one utterance needs both.
- [checked]

### Source 14: FitzGerald et al. (2022), MASSIVE
**URL:** https://arxiv.org/abs/2204.08582

- 1M realistic virtual-assistant utterances, parallel in **51 languages**, covering **18 domains, 60 intents and 55 slots**.
- SLURP localized into 50 more languages by professional translators.
- [checked]

### Source 15: Chen, Zhuo & Wang (2019), BERT for joint intent and slots
**URL:** https://arxiv.org/abs/1902.10909

- One encoder, two heads: intent from the `[CLS]` state, slot labels from the token states.
- Joint training beats separate models, especially for rare words and small labelled data.
- [checked]

### Source 16: Tsoumakas & Katakis (2007), multi-label overview
**URL:** https://doi.org/10.4018/jdwm.2007070101

- In multi-label learning each example can belong to several labels at once; the set can be empty or large.
- Two families: problem transformation (turn it into several single-label problems) and algorithm adaptation (change the learner).
- Standard transforms: binary relevance (one binary classifier per label), label powerset (one class per observed label combination), and label ranking.
- [checked]

### Source 17: Read, Pfahringer, Holmes & Frank (2011), classifier chains
**URL:** https://doi.org/10.1007/s10994-011-5256-5

- A chain of L binary classifiers; classifier j also sees the true labels of earlier labels in the chain during training.
- At prediction time it sees their predictions, so it models label dependencies instead of treating labels as independent.
- The chain order matters; averaging several random chains helps.
- [checked]

### Source 18: scikit-learn, multiclass and multioutput
**URL:** https://scikit-learn.org/stable/modules/multiclass.html

- Multiclass: one target, more than two classes. Multilabel: several targets, each 0/1. Multiclass-multioutput: several targets with more than two classes each.
- `OneVsRestClassifier` fits one classifier per class and also handles multilabel indicator matrices.
- `ClassifierChain` is the scikit-learn implementation of chained binary classifiers.
- [checked]

### Source 19: scikit-learn, metrics
**URL:** https://scikit-learn.org/stable/modules/model_evaluation.html

- F1 variants: `f1_micro`, `f1_macro`, `f1_weighted`, `f1_samples`.
- Multilabel tools include `hamming_loss`, `multilabel_confusion_matrix`, `accuracy` (subset accuracy for multilabel), `jaccard_score` and ranking losses such as average precision.
- `log_loss` is cross-entropy and needs probability outputs.
- [checked]

### Source 20: Kowsari et al. (2019), text classification survey
**URL:** https://arxiv.org/abs/1904.08067

- Organizes the field by feature extraction, dimensionality reduction, classifiers and evaluation.
- Spans naive Bayes, linear models, trees, SVMs, neural networks and deep learning.
- [checked]

### Source 21: Minaee et al. (2021), deep text classification review
**URL:** https://arxiv.org/abs/2004.03705

- Reviews more than 150 deep models and more than 40 datasets across sentiment, news, QA and NLI.
- Confirms the pattern: pretrained encoders plus a small classification head dominate modern benchmarks.
- [checked]

### Source 22: Kim (2014), CNN for sentence classification
**URL:** https://arxiv.org/abs/1408.5882

- A one-layer CNN over pretrained word vectors beat or matched stronger models on 4 of 7 sentence tasks, including sentiment.
- [checked]

### Source 23: Devlin et al. (2019), BERT
**URL:** https://arxiv.org/abs/1810.04805

- Pretrain bidirectionally on unlabeled text, then fine-tune with one extra output layer per task.
- Pushed GLUE to 80.5% (7.7 points absolute improvement) and MultiNLI to 86.7%.
- Classification is just a head over the `[CLS]` representation. One architecture, many tasks.
- [checked]

### Source 24: Wang et al. (2018), GLUE
**URL:** https://arxiv.org/abs/1804.07461

- A model-agnostic benchmark bundling varied NLU tasks (including sentiment with SST-2, and grammaticality with CoLA) plus a diagnostic suite.
- It pushed the field toward shared evaluation and pretraining.
- [checked]

### Source 25: Tunstall et al. (2022), SetFit
**URL:** https://arxiv.org/abs/2209.11055

- Few-shot text classification without prompts: fine-tune a sentence transformer contrastively on a handful of pairs, then train a small head on the embeddings.
- Competitive with much larger prompted models while being far cheaper, which matters when you have 8 labels per class, not 8,000.
- [checked]

### Source 26: Guo et al. (2017), calibration
**URL:** https://arxiv.org/abs/1706.04599

- Modern neural networks are often poorly calibrated: the softmax score is not the true correctness probability.
- Temperature scaling, a one-parameter post-processing step, is a strong and cheap fix.
- This matters when the score drives a decision (route vs escalate, spam vs inbox).
- [checked]

### Source 27: He & Garcia (2009), learning from imbalanced data
**URL:** https://doi.org/10.1109/tkde.2008.239

- Imbalance is the norm in real classification (spam, fraud, rare intents, tail labels).
- Fix families: resampling, cost-sensitive learning, threshold moving, and algorithms designed for skew.
- Evaluate with per-class and macro metrics, not accuracy alone.
- [checked]

### Source 28: Zhang et al. (2022), extreme multi-label survey
**URL:** https://arxiv.org/abs/2210.03968

- Extreme multi-label learning (XML) handles target spaces so large that per-label classifiers no longer fit: hundreds of thousands to millions of labels.
- Methods exploit sparsity, label embeddings, trees and clustering, and care about the long tail.
- Metrics shift to precision@k and nDCG@k because an exact set match is unrealistic.
- [checked]

### Source 29: Raschka (2014), naive Bayes for text
**URL:** https://arxiv.org/abs/1410.5329

- The Bayes rule view: posterior proportional to prior times likelihood; the "naive" part is the conditional independence of features given the class.
- Multinomial NB models word counts, Bernoulli NB models presence/absence; smoothing handles unseen words.
- [checked]

### Source 30: Sun et al. (2023), CARP
**URL:** https://arxiv.org/abs/2305.08377

- Plain LLM prompting often underperforms a fine-tuned classifier on text classification.
- The paper adds clue-finding and reasoning steps to the prompt and retrieves demonstrations with kNN, recovering much of the gap.
- Lesson: an LLM is a strong baseline, not an automatic win.
- [checked]

### Source 31: Gmail categories
**URL:** https://support.google.com/mail/answer/3094499

- Gmail's default inbox sorts mail into Primary, Social, Promotions, Updates and Forums.
- A user can move a message to the right category, which Gmail uses to sort more accurately: a deployed classifier with a human-correction loop.
- [checked]

### Source 32: Enron email corpus
**URL:** https://www.cs.cmu.edu/~enron/

- About 150 users, mostly senior management, about 0.5M messages, organized into folders.
- The folder structure is a natural, noisy label set for mail triage research.
- [checked]

### Source 33: SpamAssassin public corpus
**URL:** https://spamassassin.apache.org/old/publiccorpus/

- Real ham and spam mails in tarballs (easy ham, hard ham, spam), the classic spam-filter test bed.
- Spam filtering is the oldest high-volume deployed text classifier.
- [checked]

## 1. Classification fundamentals

### The shape of the problem

Given a training set of pairs `(x_i, y_i)`, learn `f: X → Y` that generalizes to unseen text. The vocabulary is the input; the label set is the output. Everything else is a choice inside that frame:

| Output space | Head | Loss | Typical metric |
|---|---|---|---|
| binary `y ∈ {0,1}` | sigmoid | binary cross-entropy | precision, recall, F1, PR-AUC |
| multiclass `y ∈ {1..K}` | softmax | cross-entropy | accuracy, macro-F1, per-class P/R |
| multi-label `y ∈ {0,1}^L` | L sigmoids | binary cross-entropy per label | micro/macro-F1, Hamming loss, P@k |
| intent (+ slots) | softmax + token head | cross-entropy ×2 | intent accuracy, slot F1 |

### From text to features

- **Bag of words:** count each token in a fixed vocabulary. Word order is gone, but for topic and spam that is often enough.
- **N-grams:** add pairs or triples ("not good", "cancel order") so some local order survives.
- **TF-IDF:** weight a term by its frequency in the document and down-weight it by how many documents contain it: `tf(t,d) · log(N/df(t))`. Frequent-but-useless words fade; rare-but-informative words stand out.
- **Embeddings:** dense vectors per token or per document, from word2vec up to sentence transformers. They generalize across synonyms but lose the interpretability of a sparse feature.
- **Normalization:** lowercase, strip headers and signatures, handle HTML; for mail also keep quoted-reply structure, because "On ... wrote:" changes who said what.

scikit-learn's `TfidfVectorizer` + `Pipeline` is the honest default: the vectorizer is fit on the training fold only, never on the test data.

### Scoring and loss

A linear model scores each class: `z = Wx + b`, with `W` of shape `(K, V)` and `z` of shape `(K,)`. Then:

- multiclass: `p = softmax(z)`, `p_c = e^{z_c} / Σ_j e^{z_j}`; loss `= -log p_y`.
- binary: `p = σ(z)`; loss `= -[y log p + (1-y) log(1-p)]`.
- multi-label: `p_j = σ(z_j)` independently; loss is the sum of per-label binary cross-entropies.

Cross-entropy punishes confident mistakes hardest. `argmax p` is the decision rule for single-label; for multi-label you need a threshold per label, tuned on validation data, not fixed at 0.5 by faith.

### The decision boundary

Naive Bayes is a generative model with a linear decision boundary in log space. Logistic regression is discriminative and linear. An SVM finds the maximum-margin hyperplane and was the classic winner on sparse text. Trees and boosting add non-linearity; a CNN or transformer learns its own features. In practice, on small-to-medium text data, TF-IDF plus a linear model is a stubbornly strong baseline, and a pretrained encoder beats it only when you have enough labels to fine-tune.

### Metrics that survive imbalance

Accuracy is the first metric everyone computes and the first one that lies. Jurafsky and Martin's example: always answering "not pie" on a million tweets gets 99.99% accuracy and zero usefulness. What to use instead:

- **Precision** (of the items flagged, how many were right) when a false positive costs something: marking a real mail as spam, escalating a non-urgent ticket.
- **Recall** (of the real items, how many were found) when a miss costs something: missing an urgent mail, missing a complaint.
- **F1** when you need one number and both errors matter; it is the harmonic mean, so it is pulled toward the weaker side.
- **Macro-F1** averages classes equally: every intent counts the same, so a rare class can't hide. Use it when all classes matter.
- **Micro-F1** pools the decisions: dominated by frequent classes. Use it when you care about overall decisions, and report macro next to it.
- **Weighted-F1** averages by class support: between the two, still dominated by the head.
- **PR-AUC / average precision** for rare positives; ROC-AUC looks optimistic when negatives dominate.
- **Hamming loss** for multi-label: the fraction of label bits that are wrong. It rewards the easy all-zero prediction, so pair it with micro-F1 or P@k.
- **Calibration** (reliability diagram, expected calibration error): a score of `p=0.9` should be right 90% of the time, especially when you threshold.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A two by two confusion matrix for urgent mail: 40 true positives, 10 false positives, 20 false negatives and 930 true negatives. Precision is 40 over 50, 0.80. Recall is 40 over 60, 0.67. Accuracy is 970 over 1000, 0.97, yet a third of urgent mail is missed.">
<text class="h" x="20" y="24">Urgent vs not: one 2x2 table</text>
<rect class="bx" x="150" y="44" width="140" height="34"/>
<text class="s m" x="220" y="66" text-anchor="middle">gold urgent</text>
<rect class="bx" x="290" y="44" width="140" height="34"/>
<text class="s m" x="360" y="66" text-anchor="middle">gold not</text>
<rect class="bx" x="20" y="78" width="130" height="40"/>
<text class="s m" x="85" y="103" text-anchor="middle">pred urgent</text>
<rect class="bxo" x="150" y="78" width="140" height="40"/>
<text class="mono" x="220" y="103" text-anchor="middle">TP 40</text>
<rect class="bxw" x="290" y="78" width="140" height="40"/>
<text class="mono" x="360" y="103" text-anchor="middle">FP 10</text>
<rect class="bx" x="20" y="118" width="130" height="40"/>
<text class="s m" x="85" y="143" text-anchor="middle">pred not</text>
<rect class="bxw" x="150" y="118" width="140" height="40"/>
<text class="mono" x="220" y="143" text-anchor="middle">FN 20</text>
<rect class="bxo" x="290" y="118" width="140" height="40"/>
<text class="mono" x="360" y="143" text-anchor="middle">TN 930</text>
<path class="gr" d="M20,180 H460"/>
<text class="s" x="20" y="206">precision = 40/(40+10) = 0.80</text>
<text class="s" x="20" y="228">recall = 40/(40+20) = 0.67</text>
<text class="s" x="20" y="250">accuracy = (40+930)/1000 = 0.97</text>
<text class="s" x="20" y="272">F1 = 2PR/(P+R) = 0.73</text>
<text class="s wa" x="20" y="304">97% accuracy still misses a third of urgent mail.</text>
<text class="s m" x="20" y="326">Macro: average each class's score. Micro: pool TP, FP, FN.</text>
</svg>
<figcaption>Accuracy hides the 20 missed urgent mails; precision and recall split the two kinds of error.</figcaption>
</figure>

### Splits, leakage and labels

- Split train / validation / test, stratified by label. Tune on validation, touch test once.
- **Leakage** is the classic bug: fitting the vectorizer, the threshold or the class weights on all data. Put every learned step inside a `Pipeline` and cross-validate the whole thing.
- Cross-validation gives a mean and a spread; a single split can be lucky.
- Labels are the real ceiling. Write an annotation guide, measure agreement (Cohen's kappa), adjudicate disagreements, and audit label noise. A model cannot learn a distinction the annotators did not make consistently.
- Look at errors by slice (per class, per length, per sender domain), not just the aggregate.

### The baseline ladder

1. Majority class. Always compute it; it is the accuracy floor.
2. Naive Bayes on counts.
3. TF-IDF + logistic regression / linear SVM.
4. A small fine-tuned encoder (BERT-family) if labels suffice.
5. A prompted LLM, zero- or few-shot, with a fixed label list and constrained output.
6. Only then something fancy.

At every rung, use the same split and the same metric. Most gains come from better labels and features, not from a bigger model.

## 2. Sentiment analysis

Sentiment is classification where the label is an opinion: polarity, emotion or attitude. It is harder than topic because the signal is often not a keyword. "How could anyone sit through this movie?" has no negative word, yet it is negative.

**Granularities:**

- **Document**: one label per review or mail. IMDb (50k reviews) is the standard benchmark.
- **Sentence**: one label per sentence. SST gives every phrase a label, not just the sentence, which is what makes it a compositionality benchmark.
- **Aspect**: polarity per aspect. "The room was clean but the staff was rude" is positive on cleanliness and negative on service. SemEval-2014 Task 4 made aspect-based sentiment analysis a shared task with aspect term, aspect category and polarity.
- **Emotion**: more than polarity, 27 fine-grained emotions in GoEmotions, multi-label.

**Classical signals:** lexicon methods (VADER is a hand-built lexicon plus rules for negation, intensity and punctuation, designed for social media), naive Bayes or SVM over n-grams, and explicit negation marking. Pang et al. showed the ceiling is lower than topic classification: about 82-83% with SVM on 1,400 reviews, versus human word-list baselines at 58-69%.

**The compositionality turn:** SST's phrase-level labels let a model learn that "not very good" is negative even though "good" is positive. The RNTN pushed binary sentence accuracy from 80% to 85.4%; recursive networks, then CNNs, then pretrained encoders kept moving it.

**Modern practice:** fine-tune an encoder or prompt an LLM; but check calibration and class balance (reviews skew positive), and test for domain shift (movie reviews to mail to product support).

**For mail:** sentiment is a routing feature: angry customer → priority queue; gratitude → maybe no reply needed; neutral invoice → automated path. It is not the same as urgency, though they correlate.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Sentiment zooms from the whole document to sentences, then aspects, then emotions. The mail 'I love the product, but support never replied' is mixed overall, positive on the product sentence, negative on the support sentence, positive on the product aspect, negative on the support aspect, and multi-label on emotions such as joy and frustration.">
<defs><marker id="t305r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Sentiment gets finer as you zoom in</text>
<rect class="bxa" x="20" y="44" width="440" height="40" rx="5"/>
<text class="s" x="240" y="69" text-anchor="middle">document: "I love the product, but support never replied."</text>
<text class="s m" x="20" y="106">one label: mixed / negative overall</text>
<path class="ln" d="M140,120 V148" marker-end="url(#t305r3a)"/>
<path class="ln" d="M340,120 V148" marker-end="url(#t305r3a)"/>
<rect class="bxo" x="20" y="152" width="220" height="34" rx="5"/>
<text class="s" x="130" y="174" text-anchor="middle">"I love the product." +</text>
<rect class="bxw" x="240" y="152" width="220" height="34" rx="5"/>
<text class="s" x="350" y="174" text-anchor="middle">"Support never replied." −</text>
<text class="s m" x="20" y="208">sentence labels</text>
<path class="ln" d="M130,216 V238" marker-end="url(#t305r3a)"/>
<path class="ln" d="M350,216 V238" marker-end="url(#t305r3a)"/>
<rect class="bx" x="20" y="242" width="220" height="30" rx="5"/>
<text class="s" x="130" y="262" text-anchor="middle">aspect: product +</text>
<rect class="bx" x="240" y="242" width="220" height="30" rx="5"/>
<text class="s" x="350" y="262" text-anchor="middle">aspect: support −</text>
<text class="s m" x="20" y="298">aspect labels (SemEval-2014 Task 4)</text>
<path class="ln" d="M240,314 V336" marker-end="url(#t305r3a)"/>
<rect class="bx" x="20" y="340" width="440" height="30" rx="5"/>
<text class="s" x="240" y="360" text-anchor="middle">emotions (multi-label): joy, frustration, gratitude ...</text>
</svg>
<figcaption>One mail can have a mixed overall polarity, opposite sentence polarities, per-aspect labels and several emotions at once.</figcaption>
</figure>

## 3. Topic classification

Topic classification assigns a subject category: news section, mail folder, ticket queue, document type. It is usually multiclass (one topic per document) but can be multi-label (an article is both "finance" and "politics") or hierarchical (a tree of topics).

**Benchmarks:**

- 20 Newsgroups: 20 classes, nearly balanced, easy; a good sanity check.
- AG News: 4 classes, 120k train; good for deep models.
- Reuters-21578: 21,578 documents, 135 topics, heavily skewed; the classic multi-label topic set.
- Mail: Enron folders for a real, messy label source; Gmail categories as the product example.

**Methods:** TF-IDF + naive Bayes or linear SVM is the baseline; word embeddings + CNN/RNN was the 2014-17 step; a fine-tuned BERT-style encoder is the modern default; an LLM with the label list is the zero-shot option. For long documents, truncation loses information: use chunking, a sparse first stage, or hierarchical models.

**Topic modeling is not topic classification.** LDA (Blei et al.) finds latent topics without labels; it is great for exploration and for building a taxonomy, but it does not know your bins. You can feed its topic proportions to a classifier, but the classifier still needs labels.

**What goes wrong:** confusing related classes (pc vs mac hardware), long-tail classes with few examples, label taxonomies that drift, and domain shift (news topics vs mail topics). Report macro-F1 and per-class support so the tail is visible.

## 4. Intent detection

Intent detection maps an utterance or message to the user's goal: what they want done. In task-oriented dialogue it is paired with **slot filling**, which extracts the arguments: intent `book_flight`, slots `from=Boston`, `to=Denver`, `time=838 am`.

**Benchmarks and what they teach:**

- **ATIS**: air-travel utterances, 4,978 train / 893 test in the JointSLU copy; a small, skewed, single-domain set dominated by `atis_flight`.
- **SNIPS**: seven intents, >2,000 queries each, embedded/private setting.
- **CLINC150**: 150 intents over 10 domains plus out-of-scope; the paper's point is that OOS is the hard part.
- **MASSIVE**: 1M utterances, 51 languages, 60 intents, 55 slots; the scale/multilingual test.

**The OOS problem:** a classifier with K labels must still answer when the input belongs to none. Options: an explicit `other` class, a confidence threshold with abstention, an embedding-distance check, or an LLM that is allowed to say "not one of these". All need calibration. CLINC150 showed strong in-scope accuracy with poor OOS detection, which in production means confidently wrong routing.

**Joint intent and slots:** one encoder with two heads (BERT: `[CLS]` for intent, token states for slots) shares representations and helps both tasks, especially with small data.

**Few-shot:** SetFit-style sentence-embedding fine-tuning or an LLM prompt with a handful of examples per intent. The label set changes often in real products, so retraining must be cheap.

**For mail:** intent is the action: `pay_invoice`, `cancel_order`, `reschedule`, `unsubscribe`, `ask_question`, `reply_needed`. It is different from topic (billing vs travel) and from sentiment (angry). A mail can be topic `billing`, intent `refund`, sentiment `negative`, all at once.

## 5. Multi-label classification

Here the answer is a set, not a single class: `y ∈ {0,1}^L`, and a mail can be `invoice`, `urgent` and `finance` simultaneously. GoEmotions (27 emotions) and Reuters topics are multi-label; mail tags are the everyday case.

**Approaches:**

- **Binary relevance:** L independent binary classifiers. Simple, parallel, ignores label correlations, and each label gets its own threshold.
- **Classifier chains:** L binary classifiers in an order; each sees the earlier labels as extra features. Captures correlations, but the order matters and errors propagate. Average several random orders.
- **Label powerset:** one multiclass problem over observed label subsets. Models correlations exactly, but the number of subsets explodes and rare subsets have no data.
- **Embedding / extreme methods:** project labels into a low-dimensional space, or use trees and one-vs-all clusters; the standard route when L is 100k+.
- **Neural heads:** L sigmoids over an encoder, trained with per-label BCE; or a seq2seq model that generates the label set.

**Metrics:** Hamming loss (wrong bits / all bits), micro-F1 (pool over all labels), macro-F1 (average per label), subset accuracy (exact set match; brutal when L is large), and ranking metrics P@k / nDCG@k for extreme label spaces. A model that predicts nothing gets perfect Hamming loss on a sparse set, so never report it alone.

**Thresholds:** the 0.5 default is rarely optimal. Tune per-label thresholds on validation to trade precision and recall, or pick the top-k labels. Report the operating point.

**Extreme multi-label (XML):** Amazon-670K has 670,000 labels, Wiki-500K half a million; most labels have a handful of examples. Per-label classifiers don't fit in memory, so methods use sparsity, label embeddings, tree-based routing and negative sampling, and evaluation moves to P@k / nDCG@k. The long tail is the point: micro-F1 can look fine while the tail is dead.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Binary relevance trains three independent classifiers for billing, urgent and refund, all from the same mail. A classifier chain runs them in order: the urgent classifier also gets the billing prediction, and the refund classifier gets both earlier predictions.">
<defs><marker id="t305r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Binary relevance: L independent heads</text>
<rect class="bxa" x="20" y="44" width="100" height="30" rx="5"/>
<text class="s" x="70" y="63" text-anchor="middle">mail</text>
<path class="ln" d="M120,59 H135 M135,32 V59"/>
<path class="ln" d="M135,32 H197 V42" marker-end="url(#t305r4a)"/>
<path class="ln" d="M135,32 H297 V42" marker-end="url(#t305r4a)"/>
<path class="ln" d="M135,32 H397 V42" marker-end="url(#t305r4a)"/>
<rect class="bx" x="152" y="44" width="90" height="30" rx="5"/>
<text class="s" x="197" y="63" text-anchor="middle">billing?</text>
<rect class="bx" x="252" y="44" width="90" height="30" rx="5"/>
<text class="s" x="297" y="63" text-anchor="middle">urgent?</text>
<rect class="bx" x="352" y="44" width="90" height="30" rx="5"/>
<text class="s" x="397" y="63" text-anchor="middle">refund?</text>
<text class="s ok" x="197" y="92" text-anchor="middle">0/1</text>
<text class="s ok" x="297" y="92" text-anchor="middle">0/1</text>
<text class="s ok" x="397" y="92" text-anchor="middle">0/1</text>
<text class="s m" x="20" y="92">each label alone</text>
<path class="gr" d="M20,110 H460"/>
<text class="h" x="20" y="134">Classifier chain: order + earlier answers</text>
<rect class="bxa" x="20" y="150" width="90" height="30" rx="5"/>
<text class="s" x="65" y="169" text-anchor="middle">mail</text>
<path class="la" d="M110,165 H136" marker-end="url(#t305r4a)"/>
<rect class="bx" x="138" y="150" width="90" height="30" rx="5"/>
<text class="s" x="183" y="169" text-anchor="middle">billing?</text>
<path class="la" d="M228,165 H254" marker-end="url(#t305r4a)"/>
<text class="s ac" x="241" y="158" text-anchor="middle">y1</text>
<rect class="bx" x="256" y="150" width="90" height="30" rx="5"/>
<text class="s" x="301" y="169" text-anchor="middle">urgent?</text>
<path class="la" d="M346,165 H372" marker-end="url(#t305r4a)"/>
<text class="s ac" x="359" y="158" text-anchor="middle">y2</text>
<rect class="bx" x="374" y="150" width="86" height="30" rx="5"/>
<text class="s" x="417" y="169" text-anchor="middle">refund?</text>
<text class="s m" x="138" y="200">sees mail + y1</text>
<text class="s m" x="256" y="200">sees mail + y1, y2</text>
<text class="s wa" x="20" y="226">Chain order matters; errors travel down it.</text>
<text class="s m" x="20" y="246">Average several random orders to reduce the luck.</text>
<path class="gr" d="M20,264 H460"/>
<text class="s" x="20" y="286">Thresholds: tune per label, not 0.5 by faith.</text>
</svg>
<figcaption>Binary relevance treats labels as independent; a chain feeds earlier predictions forward, buying correlation modeling at the cost of order sensitivity.</figcaption>
</figure>

## The mail stack: putting the bins together

A production mail triage is a cascade, not one model:

1. **Spam gate** (binary, precision first): a false positive loses a real mail, which is worse than letting spam through. Tune the threshold with that asymmetry.
2. **Topic router** (multiclass or hierarchical): which team or folder.
3. **Intent** (multiclass + `other`): what the sender wants done.
4. **Sentiment / urgency** (multiclass or ordinal): tone and priority.
5. **Tags** (multi-label): invoice, needs-reply, legal, ...
6. **Action**: auto-reply, route, hold, escalate.

Each stage has its own labels, its own metric and its own cost matrix. Cheap stages run first; uncertain items escalate. Per-stage confidence comes from calibrated probabilities, not raw softmax.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="A mail cascade: spam gate, topic router, intent, sentiment and priority, then an action. Each stage is cheaper than the next and can exit early when confident, and each keeps its own labels and metrics.">
<defs><marker id="t305r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One mail, a cascade of bins</text>
<rect class="bxa" x="20" y="40" width="180" height="36" rx="5"/>
<text class="s" x="110" y="63" text-anchor="middle">incoming mail</text>
<path class="ln" d="M110,76 V96" marker-end="url(#t305r1a)"/>
<rect class="bxw" x="20" y="100" width="180" height="36" rx="5"/>
<text class="s" x="110" y="123" text-anchor="middle">1. spam gate (binary)</text>
<text class="s m" x="216" y="116">cheap, precision first</text>
<text class="s m" x="216" y="132">ham wrongly binned is costly</text>
<path class="ln" d="M110,136 V156" marker-end="url(#t305r1a)"/>
<rect class="bx" x="20" y="160" width="180" height="36" rx="5"/>
<text class="s" x="110" y="183" text-anchor="middle">2. topic router (K)</text>
<text class="s m" x="216" y="176">billing, travel, ...</text>
<text class="s m" x="216" y="192">hierarchy helps the tail</text>
<path class="ln" d="M110,196 V216" marker-end="url(#t305r1a)"/>
<rect class="bx" x="20" y="220" width="180" height="36" rx="5"/>
<text class="s" x="110" y="243" text-anchor="middle">3. intent + other</text>
<text class="s m" x="216" y="236">refund, cancel, ...</text>
<text class="s m" x="216" y="252">closed set must abstain</text>
<path class="ln" d="M110,256 V276" marker-end="url(#t305r1a)"/>
<rect class="bx" x="20" y="280" width="180" height="36" rx="5"/>
<text class="s" x="110" y="303" text-anchor="middle">4. sentiment / priority</text>
<text class="s m" x="216" y="296">angry, neutral, happy</text>
<text class="s m" x="216" y="312">urgency is ordinal</text>
<path class="ln" d="M110,316 V336" marker-end="url(#t305r1a)"/>
<rect class="bxo" x="20" y="340" width="180" height="36" rx="5"/>
<text class="s" x="110" y="363" text-anchor="middle">5. action</text>
<text class="s m" x="216" y="356">reply, route, hold,</text>
<text class="s m" x="216" y="372">escalate</text>
<text class="s ac" x="20" y="404">Each stage: own labels, own metric, own cost matrix.</text>
</svg>
<figcaption>A mail passes several classifiers; cheap high-precision stages run first and uncertain items escalate.</figcaption>
</figure>

## Approach lineage in one paragraph

Naive Bayes on word counts (Maron, 1961; Lewis, 1998) ruled early text categorization. Then sparse features plus discriminative models: TF-IDF with SVMs (Joachims, 1998) became the strong baseline. Sentiment work in the 2000s showed the task was not just topic keywords (Pang et al., 2002) and moved to phrase-level compositionality (SST, 2013). Word embeddings plus CNNs (Kim, 2014) brought neural feature learning. Pretrained encoders (BERT, 2019; GLUE) made fine-tuning the default. Few-shot embedding methods (SetFit, 2022) and LLM prompting (2023+) now cover the low-label end. 306 covers this lineage in depth; the practical summary is that the old baselines never really died, they became the first rungs.

## Dataset cheat sheet

| Dataset | Task | Labels | Size |
|---|---|---|---|
| 20 Newsgroups | topic | 20 | 18,846 docs |
| AG News | topic | 4 | 120k train / 7.6k test |
| Reuters-21578 | topic | 135 topics | 21,578 docs |
| SST | sentiment | 5 (binary derived) | 11,855 sentences, 215,154 phrases |
| IMDb | sentiment | 2 | 50k labelled (25k / 25k) |
| GoEmotions | emotion | 27 + neutral | 58,009 comments |
| ATIS | intent + slots | 22 label strings | 4,978 train / 893 test |
| SNIPS | intent + slots | 7 | >2,000 per intent |
| CLINC150 | intent + OOS | 150 + OOS | 100/20/30 per intent, 1,000 OOS test |
| MASSIVE | intent + slots | 60 intents, 55 slots | 1M utterances, 51 languages |

## Numbers to remember

- 99.99% accuracy for a useless always-negative classifier (SLP's pie example).
- Pang et al.: SVM 82.9 vs NB 81.0 vs human word lists 58-69 on movie reviews.
- SST: 11,855 sentences, 215,154 phrase labels, binary 85.4%, fine-grained 80.7%.
- IMDb: 50,000 labelled reviews, 25,000 train and 25,000 test.
- GoEmotions: 58,009 comments, 27 emotions + neutral, BERT average F1 about .46.
- CLINC150: 150 intents, 10 domains, 1,000 OOS test; OOS detection is the weak spot.
- MASSIVE: 1M utterances, 51 languages, 60 intents, 55 slots.
- 20 Newsgroups: 18,846 docs, 20 classes. Reuters-21578: 21,578 docs, 135 topics.

## Next targets

- 306: Approach lineage
- 307: Shipping it

---

<!-- Continue appending research findings as we go -->
