# 150 — Naive Bayes

**Part:** 04 Classical Machine Learning · Linear, Probabilistic, Neighbor & Kernel Models
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Naive Bayes is Bayes' theorem plus one outrageous simplification: once the class is known, pretend every feature is independent of every other. That turns an impossible joint distribution into a product of small per-feature tables, all estimated by counting. No gradient descent, one pass over the data, and it is still one of the hardest text baselines to beat.

The name is old. Maron applied probabilistic indexing in 1961, Lewis reviewed the independence assumption "at forty" in 1998, and every text-classification paper still reports an NB baseline.

## The six ideas on one page

| Piece | What it does | Section |
|---|---|---|
| Bayes' theorem | posterior ∝ prior × likelihood | below |
| Naive step | P(x\|c) = ∏ P(x_j\|c) | below |
| Multinomial / Bernoulli / Gaussian | three choices for P(x_j\|c) | below |
| Smoothing | add fake counts so nothing is exactly zero | below |
| Log space | add logs instead of multiplying tiny numbers | below |
| Argmax | only the ranking matters, not the probability |

## Deep reads

### Source 1: scikit-learn user guide and `sklearn/naive_bayes.py`
**URL:** https://scikit-learn.org/stable/modules/naive_bayes.html · https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/naive_bayes.py

- Estimators: `MultinomialNB`, `BernoulliNB`, `GaussianNB`, `CategoricalNB`, plus `ComplementNB`.
- `alpha=1.0` by default (Laplace). Since 1.4, `force_alpha=True`, so a given alpha is used as-is.
- `fit_prior=True` learns P(c) from class frequencies; `class_prior` overrides it; `fit_prior=False` gives a uniform prior.
- `GaussianNB` has `var_smoothing=1e-9`: epsilon = var_smoothing × the largest feature variance, added to every class variance.
- `partial_fit` trains on chunks: out-of-core and streaming use, one counting pass per chunk.
- `MultinomialNB`'s docstring warns that the probability outputs from `predict_proba` are "not to be taken too seriously".

### Source 2: IR book, chapter 13 (Manning, Raghavan, Schütze)
**URL:** https://nlp.stanford.edu/IR-book/html/htmledition/naive-bayes-text-classification-1.html

- Multinomial NB = one unigram language model per class, times the class prior.
- P(c\|d) ∝ P(c) ∏ P(w_i\|c), with w_i the tokens in position order.
- Add-one smoothing: P̂(w\|c) = (T_cw + 1) / (Σ_w' T_cw' + B), where B = \|V\|.
- The implementation works with argmax_c [log P̂(c) + Σ_i log P̂(w_i\|c)] because the product underflows.
- Why it works despite a false assumption: classification only needs the ranking of the classes, not the exact probabilities.

### Source 3: McCallum & Nigam 1998, "A Comparison of Event Models"
**URL:** https://aaai.org/papers/041-ws98-05-007

- The multi-variate Bernoulli model is a Bayesian network with binary word features and no word-word edges; the multinomial model is a unigram language model over integer counts.
- Bernoulli does well with small vocabularies; multinomial usually wins as the vocabulary grows.
- The abstract reports an average 27% error reduction for multinomial over Bernoulli at the same vocabulary size.
- The two models disagree about what a document is: a set of words, or a sequence of draws.

### Source 4: Rennie et al. 2003, "Tackling the Poor Assumptions"
**URL:** https://cdn.aaai.org/ICML/2003/ICML03-081.pdf

- Three culprits: skewed class priors, unnormalized weights (document length leaks in), and the one-vs-all setup.
- Fixes: Complement NB (learn weights from the complement class), the tf transform log(1+tf), length normalization, weight normalization.
- With these, NB becomes competitive with an SVM on text, while staying fast.

### Source 5: Domingos & Pazzani 1997; Zhang 2004
**URL:** https://link.springer.com/article/10.1023/A:1007413511361 · https://cdn.aaai.org/FLAIRS/2004/Flairs04-097.pdf

- Domingos & Pazzani: NB can be optimal under zero-one loss even when its independence assumption is violated. What matters is whether the correct class gets the highest posterior, not whether each probability is right.
- Zhang: the dependence distribution explains why. Dependencies that are spread evenly across classes, or that cancel each other in the comparison, leave the decision intact.

### Source 6: Ng & Jordan 2001, generative vs discriminative
**URL:** https://proceedings.neurips.cc/paper/2001/file/7b7a53e239400a13bd6be6c91c4f6c4e-Paper.pdf

- Two regimes as the training set grows: generative classifiers (NB) have higher asymptotic error but approach it much faster; discriminative ones (logistic regression) have lower asymptotic error but need more data to get there.
- So NB is not just "the cheap option"; with small n it can genuinely be the better one.

### Source 7: roots
**URL:** https://dl.acm.org/doi/10.1145/321075.321084 · https://link.springer.com/chapter/10.1007/BFb0026666

- Maron 1961: probabilistic indexing, the first NB-style use in information retrieval.
- Lewis 1998: "Naive (Bayes) at forty", a review of the independence assumption in IR.

## Counting evidence instead of measuring similarity

k-NN on text is hopeless: 50k features, distances collapse, the neighborhood is noise. Naive Bayes changes the question from "which training examples look like this one?" to "given what I see, which class is most probable?". That shift from similarity to probability is the whole move.

The classifier never needs a distance, a kernel or a scaling step. It needs counts.

## Bayes' theorem: the part we keep

P(c\|x) = P(x\|c) P(c) / P(x).

For one fixed document, P(x) is a constant across classes, so

argmax_c P(c\|x) = argmax_c P(c) P(x\|c).

The denominator only matters if you want actual probabilities: then you divide by Σ_c P(c)P(x\|c), which in log space is a log-sum-exp (see note 050).

The base-rate lesson comes free. A disease affects 1% of people; a test catches 99% of the sick and wrongly flags 5% of the healthy. A positive test gives

P(disease\|+) = 0.01·0.99 / (0.01·0.99 + 0.99·0.05) = 0.0099 / 0.0594 = 1/6 ≈ 16.7%.

The evidence is strong, but the prior is tiny. Naive Bayes multiplies the two, and so do you.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Bayes' rule for one class: a prior of 0.6 and a likelihood of 0.10 multiply to a joint of 0.060; dividing by the evidence 0.104 gives a posterior of 0.574.">
<defs><marker id="t150d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Bayes' rule, one class at a time</text>
<rect class="bxa" x="20" y="44" width="150" height="44" rx="6"/>
<text x="95" y="63" text-anchor="middle">Prior P(c)</text>
<text class="s mono m" x="95" y="81" text-anchor="middle">spam 0.6 · ham 0.4</text>
<rect class="bxa" x="20" y="110" width="150" height="44" rx="6"/>
<text x="95" y="129" text-anchor="middle">Likelihood P(x|c)</text>
<text class="s mono m" x="95" y="147" text-anchor="middle">0.10 · 0.111</text>
<rect class="bx" x="230" y="77" width="90" height="44" rx="6"/>
<text x="275" y="96" text-anchor="middle">Joint</text>
<text class="s mono m" x="275" y="114" text-anchor="middle">0.060</text>
<rect class="bxo" x="370" y="77" width="90" height="44" rx="6"/>
<text x="415" y="96" text-anchor="middle">Posterior</text>
<text class="s mono m" x="415" y="114" text-anchor="middle">0.574</text>
<path class="ln" d="M170,66 H205 V90 H230" marker-end="url(#t150d1a)"/>
<path class="ln" d="M170,132 H205 V108 H230" marker-end="url(#t150d1a)"/>
<path class="ln" d="M320,99 H370" marker-end="url(#t150d1a)"/>
<text class="s m" x="345" y="91" text-anchor="middle">÷ P(x)</text>
<text class="s m" x="20" y="190">P(x) = 0.060 + 0.044 = 0.104, the same for every class</text>
<text class="s m" x="20" y="210">ham: 0.4 × 0.111 = 0.044 → 0.044 / 0.104 = 0.426</text>
<text class="s ok" x="20" y="236">argmax: spam (0.574 &gt; 0.426)</text>
</svg>
<figcaption>The evidence P(x) is shared by all classes, so only the joint P(c)P(x|c) changes the winner.</figcaption>
</figure>

## The naive step

The exact P(x\|c) is a table over all combinations of features: with d binary features, 2^d − 1 free parameters per class. Unlearnable.

Assume conditional independence given the class:

P(x\|c) = ∏_j P(x_j\|c).

Now there are O(d) parameters per class, each estimated from one feature's values. This is a bias-for-variance trade: the model is badly wrong, but it has almost no variance and needs very little data. That is why it works small.

<figure class="dg">
<svg viewBox="0 0 480 275" role="img" aria-label="A class node points to four feature nodes: word free, word prize, word meeting and length. Dashed lines between the features mark the real dependencies the model ignores.">
<defs><marker id="t150d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The naive assumption</text>
<rect class="bxa" x="190" y="108" width="100" height="40" rx="20"/>
<text x="240" y="133" text-anchor="middle">class c</text>
<rect class="bx" x="40" y="48" width="100" height="34" rx="6"/>
<text class="s" x="90" y="70" text-anchor="middle">word "free"</text>
<rect class="bx" x="340" y="48" width="100" height="34" rx="6"/>
<text class="s" x="390" y="70" text-anchor="middle">word "prize"</text>
<rect class="bx" x="40" y="178" width="100" height="34" rx="6"/>
<text class="s" x="90" y="200" text-anchor="middle">word "meeting"</text>
<rect class="bx" x="340" y="178" width="100" height="34" rx="6"/>
<text class="s" x="390" y="200" text-anchor="middle">length</text>
<path class="ln" d="M190,116 L140,74" marker-end="url(#t150d2a)"/>
<path class="ln" d="M290,116 L340,74" marker-end="url(#t150d2a)"/>
<path class="ln" d="M190,140 L140,188" marker-end="url(#t150d2a)"/>
<path class="ln" d="M290,140 L340,188" marker-end="url(#t150d2a)"/>
<path class="gr dash" d="M140,65 H340"/>
<path class="gr dash" d="M140,195 H340"/>
<path class="gr dash" d="M90,82 V178"/>
<path class="gr dash" d="M390,82 V178"/>
<text class="s mono ac" x="240" y="244" text-anchor="middle">P(x | c) = P(x₁|c) · P(x₂|c) · … </text>
<text class="s m" x="240" y="264" text-anchor="middle">dashed: real dependence, ignored by the model</text>
</svg>
<figcaption>Each feature is scored as if it were alone with the class; the correlations between them are thrown away.</figcaption>
</figure>

## Multinomial NB: documents as token counts

A document is a bag of tokens drawn one at a time from a class-specific distribution over the vocabulary:

P(d\|c) ∝ ∏_w θ_cw^{x_w},

where x_w is the count of word w in d. The multinomial coefficient that counts orderings does not depend on c, so it drops out of the argmax. The MLE is just the relative frequency θ̂_cw = N_cw / N_c, with N_cw the count of w in class c and N_c the total tokens in c.

In log space the score is linear in x:

score_c(x) = log π_c + Σ_w x_w log θ_cw.

So multinomial NB is a linear classifier with one weight per (word, class), a dot product and a bias. A word that appears twice contributes twice.

## Laplace smoothing

One unseen word gives θ = 0, the product becomes 0, and every other word's evidence is wiped out. Add fake counts:

θ̂_cw = (N_cw + α) / (N_c + αV), V = vocabulary size.

- α = 1 is Laplace (add-one); 0 < α < 1 is Lidstone; α → 0 is the MLE.
- It is the posterior mean under a symmetric Dirichlet(α) prior, or plainly: start every word with α imaginary occurrences.
- The denominator needs αV, not just α, or the row stops summing to 1.
- α is a real hyperparameter: small when classes are big, larger for tiny classes or huge vocabularies.

## Bernoulli NB: presence, and the cost of absence

Here x is binary: 1 if the word appears, 0 otherwise. The likelihood is

P(x\|c) = ∏_j p_cj^{x_j} (1 − p_cj)^{1−x_j},

with θ̂_cj = (N_cj + α) / (N_c + 2α), because each feature has two outcomes.

- Repeats vanish: a word five times is the same as once.
- Every absent word contributes log(1 − p). A long document pays many penalties, which can outweigh the words it does contain.
- The vocabulary must be fixed up front, since absence is a feature.
- It shines with short documents, small vocabularies and aggressive feature selection; multinomial usually wins on long text.

## Gaussian NB: real-valued features

For continuous features, assume x_j \| c ~ Normal(μ_cj, σ²_cj) and estimate a mean and variance per class per feature. The log score is

log π_c − ½ Σ_j [ log(2πσ²_cj) + (x_j − μ_cj)² / σ²_cj ].

- With class-specific variances the boundary is quadratic: this is QDA with a diagonal covariance per class.
- Share one variance per feature across classes and it becomes linear: LDA with a diagonal covariance.
- A feature that is constant inside a class has σ² = 0 and divides by zero; scikit-learn adds var_smoothing × max variance to every variance.
- It needs enough samples per class to estimate each variance; it is not a text model.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Three panels. Multinomial counts tokens: free four times, prize twice, meeting once. Bernoulli uses presence bits 1, 0, 1 and charges for the missing word. Gaussian draws a bell curve with mean and variance per class.">
<text class="h" x="20" y="24">Three ways to model P(x_j | c)</text>
<rect class="bx" x="15" y="40" width="145" height="160" rx="6"/>
<rect class="bx" x="168" y="40" width="145" height="160" rx="6"/>
<rect class="bx" x="321" y="40" width="145" height="160" rx="6"/>
<text class="ac" x="87" y="62" text-anchor="middle">Multinomial</text>
<text class="ac" x="240" y="62" text-anchor="middle">Bernoulli</text>
<text class="ac" x="393" y="62" text-anchor="middle">Gaussian</text>
<rect class="bxa" x="27" y="78" width="121" height="24" rx="3"/>
<text class="s mono" x="87" y="95" text-anchor="middle">free × 4</text>
<rect class="bxa" x="27" y="108" width="121" height="24" rx="3"/>
<text class="s mono" x="87" y="125" text-anchor="middle">prize × 2</text>
<rect class="bxa" x="27" y="138" width="121" height="24" rx="3"/>
<text class="s mono" x="87" y="155" text-anchor="middle">meeting × 1</text>
<text class="s m" x="87" y="182" text-anchor="middle">bag of tokens</text>
<rect class="bx" x="180" y="86" width="35" height="24" rx="3"/>
<text class="s mono" x="197" y="103" text-anchor="middle">1</text>
<rect class="bx" x="219" y="86" width="35" height="24" rx="3"/>
<text class="s mono" x="236" y="103" text-anchor="middle">0</text>
<rect class="bx" x="258" y="86" width="35" height="24" rx="3"/>
<text class="s mono" x="275" y="103" text-anchor="middle">1</text>
<text class="s m" x="197" y="128" text-anchor="middle">free</text>
<text class="s m" x="236" y="128" text-anchor="middle">prize</text>
<text class="s m" x="275" y="128" text-anchor="middle">meet</text>
<text class="s m" x="240" y="160" text-anchor="middle">a 0 still counts:</text>
<text class="s mono m" x="240" y="178" text-anchor="middle">+ log(1 − p)</text>
<path class="la" d="M333,158 C353,158 360,96 393,96 C426,96 433,158 453,158"/>
<path class="ln" d="M333,158 H453"/>
<path class="gr dash" d="M393,96 V158"/>
<text class="s m" x="401" y="130">σ</text>
<text class="s m" x="385" y="174">μ</text>
<text class="s m" x="393" y="192" text-anchor="middle">μ, σ² per class</text>
<text class="s m" x="20" y="222">Same Bayes rule; only the likelihood table changes.</text>
</svg>
<figcaption>The three flavors differ only in how they score one feature; the counting and the argmax are identical.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Token counts for the spam example: spam has 4 free, 2 prize, 1 meeting and 7 tokens; ham has 0, 0, 3 and 3 tokens. After smoothing with alpha 1, spam probabilities are 0.5, 0.3, 0.2 and ham are one sixth, one sixth, two thirds.">
<text class="h" x="20" y="24">Just count: the token table</text>
<text class="s m" x="99" y="56" text-anchor="middle">free</text>
<text class="s m" x="177" y="56" text-anchor="middle">prize</text>
<text class="s m" x="255" y="56" text-anchor="middle">meeting</text>
<text class="s m" x="333" y="56" text-anchor="middle">tokens</text>
<text class="s m" x="411" y="56" text-anchor="middle">P(c)</text>
<text class="s" x="20" y="85">spam</text>
<rect class="bxa" x="60" y="64" width="78" height="32"/>
<text class="s mono" x="99" y="85" text-anchor="middle">4</text>
<rect class="bxa" x="138" y="64" width="78" height="32"/>
<text class="s mono" x="177" y="85" text-anchor="middle">2</text>
<rect class="bxa" x="216" y="64" width="78" height="32"/>
<text class="s mono" x="255" y="85" text-anchor="middle">1</text>
<rect class="bx" x="294" y="64" width="78" height="32"/>
<text class="s mono" x="333" y="85" text-anchor="middle">7</text>
<rect class="bx" x="372" y="64" width="78" height="32"/>
<text class="s mono" x="411" y="85" text-anchor="middle">0.6</text>
<text class="s" x="20" y="125">ham</text>
<rect class="bxa" x="60" y="104" width="78" height="32"/>
<text class="s mono" x="99" y="125" text-anchor="middle">0</text>
<rect class="bxa" x="138" y="104" width="78" height="32"/>
<text class="s mono" x="177" y="125" text-anchor="middle">0</text>
<rect class="bxa" x="216" y="104" width="78" height="32"/>
<text class="s mono" x="255" y="125" text-anchor="middle">3</text>
<rect class="bx" x="294" y="104" width="78" height="32"/>
<text class="s mono" x="333" y="125" text-anchor="middle">3</text>
<rect class="bx" x="372" y="104" width="78" height="32"/>
<text class="s mono" x="411" y="125" text-anchor="middle">0.4</text>
<line class="gr" x1="20" y1="156" x2="460" y2="156"/>
<text class="h" x="20" y="182">Smoothed θ (α = 1)</text>
<text class="s m" x="108" y="206" text-anchor="middle">free</text>
<text class="s m" x="208" y="206" text-anchor="middle">prize</text>
<text class="s m" x="308" y="206" text-anchor="middle">meeting</text>
<text class="s" x="20" y="235">spam</text>
<rect class="bxo" x="60" y="214" width="96" height="32"/>
<text class="s mono" x="108" y="235" text-anchor="middle">0.5</text>
<rect class="bxo" x="160" y="214" width="96" height="32"/>
<text class="s mono" x="208" y="235" text-anchor="middle">0.3</text>
<rect class="bxo" x="260" y="214" width="96" height="32"/>
<text class="s mono" x="308" y="235" text-anchor="middle">0.2</text>
<text class="s" x="20" y="275">ham</text>
<rect class="bxo" x="60" y="254" width="96" height="32"/>
<text class="s mono" x="108" y="275" text-anchor="middle">1/6</text>
<rect class="bxo" x="160" y="254" width="96" height="32"/>
<text class="s mono" x="208" y="275" text-anchor="middle">1/6</text>
<rect class="bxo" x="260" y="254" width="96" height="32"/>
<text class="s mono" x="308" y="275" text-anchor="middle">2/3</text>
<text class="s mono m" x="20" y="299">θ = (count + 1) / (tokens + 3)</text>
</svg>
<figcaption>Smoothing turns the zeros for "free" and "prize" in ham into small positive numbers; the row still sums to one.</figcaption>
</figure>

## Log space

Hundreds of probabilities multiply to something far below the smallest float. In float64 the smallest positive number is about 5e-324; 0.01^400 = 1e-800 rounds to exactly 0.0. Every class then ties at zero and the argmax is meaningless.

log is monotone, so it preserves the ranking:

score_c = log π_c + Σ_j log P(x_j\|c).

To recover probabilities, subtract the largest score and exponentiate: softmax(score). sklearn exposes `predict_log_proba` (the raw sums) and `predict_proba` (the normalized exponentials).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="400 factors of 0.01: multiplying underflows to 0.0, while adding the 400 logs gives minus 1842.1, which still keeps the class order.">
<text class="h" x="20" y="24">400 tokens, each p = 0.01</text>
<rect class="bxw" x="20" y="44" width="210" height="120" rx="6"/>
<text class="s" x="125" y="70" text-anchor="middle">multiply 400 factors</text>
<text class="s mono m" x="125" y="92" text-anchor="middle">0.01 × 0.01 × … × 0.01</text>
<text class="l wa" x="125" y="124" text-anchor="middle">= 0.0</text>
<text class="s m" x="125" y="148" text-anchor="middle">underflow: all classes 0</text>
<rect class="bxo" x="250" y="44" width="210" height="120" rx="6"/>
<text class="s" x="355" y="70" text-anchor="middle">add 400 logs</text>
<text class="s mono m" x="355" y="92" text-anchor="middle">log 0.01 + … + log 0.01</text>
<text class="l ok" x="355" y="124" text-anchor="middle">= −1842.1</text>
<text class="s m" x="355" y="148" text-anchor="middle">argmax still correct</text>
<text class="s m" x="20" y="194">log is monotone: the class with the biggest product</text>
<text class="s m" x="20" y="212">also has the biggest sum of logs.</text>
<text class="s m" x="20" y="236">probabilities: exp(score − max) / Σ … (log-sum-exp)</text>
</svg>
<figcaption>The product dies at 0.0; the sum of logs stays finite and keeps the order that argmax needs.</figcaption>
</figure>

## Worked example (the numbers on the page)

Corpus, five already-tokenized documents:

- spam: "free prize", "free free prize", "free meeting"
- ham: "meeting meeting", "meeting"

Token counts: spam has 7 tokens (free 4, prize 2, meeting 1); ham has 3 (meeting 3). Vocabulary V = 3 (free, prize, meeting), α = 1. Priors from document counts: P(spam) = 0.6, P(ham) = 0.4.

θ̂ spam = (5/10, 3/10, 2/10) = (0.5, 0.3, 0.2); θ̂ ham = (1/6, 1/6, 4/6).

Test document "free meeting", with only two tokens:

| class | prior | likelihood | joint | posterior |
|---|---|---|---|---|
| spam | 0.6 | 0.5 × 0.2 = 0.10 | 0.060 | 0.574 |
| ham | 0.4 | 1/6 × 2/3 = 0.111 | 0.044 | 0.426 |

Log scores: spam log 0.6 + log 0.5 + log 0.2 = −2.8134; ham log 0.4 + log 1/6 + log 2/3 = −3.1135. Margin 0.3001. Spam wins, but not by much: two words is little evidence.

The Bernoulli model on the same data uses presence only. With the same α = 1: p_spam = (0.8, 0.6, 0.4) and p_ham = (0.25, 0.25, 0.75). For "free meeting" it scores spam at log(0.6·0.8·0.4·0.4) = −2.566 and ham at log(0.4·0.25·0.75·0.75) = −2.878: same winner, different margin, because the absent "prize" is charged in both classes.

## Code

```python
import numpy as np

docs = ["free prize", "free free prize", "free meeting", "meeting meeting", "meeting"]
y = np.array([1, 1, 1, 0, 0])            # 1 = spam, 0 = ham
vocab = ["free", "prize", "meeting"]
X = np.array([[d.split().count(w) for w in vocab] for d in docs])

def fit(X, y, alpha=1.0):
    classes = np.unique(y)
    prior = np.log([np.mean(y == c) for c in classes])
    counts = np.array([X[y == c].sum(0) + alpha for c in classes])
    return classes, prior, np.log(counts / counts.sum(1, keepdims=True))

classes, prior, log_theta = fit(X, y)
test = np.array([[1, 0, 1]])             # "free meeting"
scores = test @ log_theta.T + prior
print(classes, scores.round(4), (np.exp(scores) / np.exp(scores).sum()).round(4))
# [0 1] [-3.1135 -2.8134] [0.4255 0.5745]
```

Prediction is one matrix product plus the prior. Training is one counting pass.

## When it wins, when it lies

- **Wins:** tiny data, many features, text, sparse counts, streaming (`partial_fit`), a baseline you can trust, and any setting where one pass is all you get.
- **Lies:** the probabilities are overconfident and badly calibrated, because dozens of correlated features get multiplied as if independent. Use them for ranking, not for risk.
- **Double counting:** correlated features (duplicate words, near-synonyms) push the score too far.
- **Imbalance:** the prior can dominate; ComplementNB or class weights help.
- **Continuous features:** Gaussian NB only fits blobs that are roughly normal per class.
- **Fixes:** feature selection (χ², mutual information), tf-idf, tuning α, calibration (isotonic or sigmoid), ComplementNB.

It is often the best cheap model and rarely the best model. That is a good deal for ten lines of code.

## Recall

1. Why can the evidence P(x) be dropped?
2. What does the independence assumption buy, in parameters?
3. Why add α, and why add logs?
4. Multinomial vs Bernoulli: what changes about a document?

<details><summary>Answers</summary>

1. It is identical for every class, so it only rescales all posteriors; the winner is unchanged.
2. Parameters per class fall from 2^d − 1 to O(d): one table per feature instead of one per combination.
3. α stops a zero count from zeroing the whole product (and is the posterior mean under a Dirichlet prior); logs turn the product into a sum that does not underflow, and argmax survives because log is monotone.
4. Multinomial counts repeats and ignores absence; Bernoulli uses presence bits and charges for absence with log(1 − p), so five repeats equal one.

</details>

## What to verify next

- Run the code above and compare with `sklearn.naive_bayes.MultinomialNB(alpha=1)` on the same X, y.
- Check the calibration claim: reliability curve of `GaussianNB` before and after isotonic calibration.
- Try α = 0.1 vs 1 vs 10 on a small text set and watch the accuracy move.
