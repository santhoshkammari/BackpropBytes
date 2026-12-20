# 257 — Tabular deep learning

**Part:** 06 Sequence Models & Transformers
**Section:** Transformers Beyond Text
**Status:** done
**Started:** 2026-12-21
**Method:** primary papers -> read like code -> point notes -> grow report

## What we are looking at

A table is the oldest data shape in machine learning: rows are examples, columns are features, and the columns do not look alike. One column is a price, the next is a city name, the next is a count with many zeros, the next is missing half the time. For twenty years the best model on that shape has been a tree ensemble, not a neural network (Grinsztajn et al., 2022, arXiv:2207.08815; Shwartz-Ziv & Armon, 2021, arXiv:2106.03253). This topic is the story of the five ideas deep learning used to catch up: keeping each column's identity (feature tokenization), choosing a few columns at a time (TabNet), making the tree itself differentiable (NODE), letting attention work across columns (FT-Transformer), and pretraining one model on millions of synthetic tables (TabPFN).

The last idea is the one that changed the leaderboard. TabPFN-2.5 (arXiv:2511.08667, November 2025) handles 50,000 rows and 2,000 features in a single forward pass and matches an AutoGluon ensemble tuned for four hours. That is why this topic sits in "Transformers Beyond Text": the transformer is no longer just a text machine.

## 1. The baseline to beat: trees on tables

The default answer for a tabular problem is a gradient-boosted decision tree (GBDT): XGBoost, LightGBM or CatBoost. They are fast, need little preprocessing, handle mixed types, and are hard to beat.

- **Shwartz-Ziv & Armon (2021, arXiv:2106.03253)** compared XGBoost with a set of deep models on tabular classification and regression tasks, including the datasets the deep models themselves used. Their finding: "XGBoost outperforms these deep models across the datasets", and "XGBoost requires much less tuning". The positive result was an ensemble of deep models plus XGBoost beating XGBoost alone.
- **Grinsztajn, Oyallon & Varoquaux (2022, arXiv:2207.08815)** built a careful benchmark of 45 datasets from varied domains, with a fixed preprocessing recipe and a fixed hyperparameter-search budget, and concluded that "tree-based models remain state-of-the-art on medium-sized tabular datasets, even without accounting for the slower training of deep learning algorithms".
- **Gorishniy et al. (2021, arXiv:2106.11959)** tuned an MLP, a ResNet and an FT-Transformer fairly and found no universal winner between deep models and GBDT, though an ensemble of FT-Transformers mostly beat an ensemble of GBDTs.
- **McElfresh et al. (2023, arXiv:2305.02997)**, the TabZilla study, compared 19 algorithms across 176 datasets with up to 30 hyperparameter settings each. Their conclusion is that the "NN vs. GBDT" debate is overemphasized: on many datasets the gap is negligible, and tuning matters more than the family. The two best average performers were CatBoost and TabPFN. GBDTs were clearly better when feature distributions were skewed or heavy-tailed.

The lesson is not "trees forever". It is that trees encode the right priors for tables, so a neural model has to earn its win by adding a prior that trees cannot express.

## 2. Why dense networks struggle on tables

A plain MLP sees a row as a vector in R^F. That single design choice causes three problems, which Grinsztajn et al. (2022) isolated experimentally:

1. **Nets are biased toward overly smooth solutions.** They smoothed each dataset's target with a Gaussian kernel and re-ran every model. Neural nets improved a lot as the target got smoother; tree-based models barely changed. The real targets are not smooth, and trees fit irregular, piecewise-constant functions naturally.
2. **Uninformative features hurt MLP-like models most.** They dropped features one by one, then added random noise features. Removing useless columns narrowed the gap for MLPs far more than for trees. A tree can ignore a column it never splits on; an MLP must still assign it a weight.
3. **Data are not invariant to rotation.** An MLP's first layer is rotation-invariant in the sense of Ng (2004): rotate all inputs and its behavior rotates with them. Trees make axis-aligned splits, so rotating the axes changes what they can express. The experiments show tabular data has meaningful axes, and that rotation hurts tree models while barely touching MLPs. The useful prior is the opposite of the MLP's.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A step-shaped target function. The tree fit is a staircase that matches every jump exactly. The MLP fit is a smooth curve that rounds the jumps.">
<text class="h" x="20" y="20">The target is a step, not a slope</text>
<path class="gr" d="M50,170 H230 M50,170 V50"/>
<path class="ln dash" d="M50,140 H90 V100 H130 V125 H170 V70 H210 V90 H230"/>
<path class="la" d="M50,140 H90 V100 H130 V125 H170 V70 H210 V90 H230"/>
<path class="lw" d="M50,140 C70,140 80,104 90,102 C105,99 120,124 130,124 C145,124 158,72 170,72 C185,72 198,89 210,89 L230,89"/>
<text class="s m" x="255" y="80">dashed: target</text>
<text class="s ac" x="255" y="100">tree fit</text>
<text class="s wa" x="255" y="120">MLP fit</text>
<text class="s m" x="50" y="196">trees: piecewise constant, axis-aligned splits</text>
<text class="s m" x="50" y="214">MLPs: smooth and global, so jumps get rounded</text>
</svg>
<figcaption>The tree reproduces the jumps exactly with axis-aligned cuts; the MLP can only bend smoothly toward them.</figcaption>
</figure>

There are secondary reasons too: missing values, categorical columns, wildly different scales, and small n with many features. Trees handle most of these for free. A neural model needs explicit machinery for each one, which is exactly what the next four sections build.

## 3. Feature tokenization: one token per column

The first fix is to stop treating a row as an anonymous vector. Give every column its own embedding path, then let a sequence model mix the resulting tokens.

- **TabTransformer (Huang et al., 2020, arXiv:2012.06678)** embedded the categorical columns and passed them through transformer layers to get contextual embeddings; continuous columns were concatenated to the transformer output before the top MLP. It also pretrained with masked-language-style objectives on the categorical columns.
- **SAINT (Somepalli et al., 2021, arXiv:2106.01342)** added self-attention over features inside a row plus "intersample attention" across rows, and used contrastive self-supervised pretraining.
- **FT-Transformer (Gorishniy et al., 2021, arXiv:2106.11959)** made the idea complete. Its Feature Tokenizer maps every feature, numeric or categorical, to a vector:

  `T_j = b_j + f_j(x_j)`

  where `f_j` is a small MLP for a numeric column and an embedding lookup for a categorical one. The tokens are stacked with a learned `[CLS]` token and passed through PreNorm transformer blocks. The `[CLS]` output is the prediction: `y = Linear(ReLU(LayerNorm(T_L[CLS])))`.

- **Numerical embeddings (Gorishniy et al., 2022, arXiv:2203.05556)** studied the numeric half. A scalar is a poor token, because one number has to become a whole vector. Two encodings worked well: a piecewise linear encoding built from feature binning (the scalar is placed inside its bin and encoded as a soft one-hot), and periodic activations such as sine. Their ablation found the embedding of numeric features mattered more than the choice of backbone.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="One table row becomes a sequence of tokens: a CLS token plus three feature tokens, each a vector of dimension four. A transformer block lets every token attend to every other token, and the CLS output gives the prediction.">
<text class="h" x="20" y="20">A row becomes a sequence of tokens</text>
<text class="s m" x="20" y="38">row: age = 34, city = B, income = 52k</text>
<rect class="bxa" x="30" y="60" width="26" height="72"/>
<rect class="bxa" x="30" y="60" width="26" height="18"/>
<rect class="bxa" x="30" y="78" width="26" height="18"/>
<rect class="bxa" x="30" y="96" width="26" height="18"/>
<rect class="bxa" x="30" y="114" width="26" height="18"/>
<text class="s m" x="43" y="150" text-anchor="middle">[CLS]</text>
<rect class="bx" x="110" y="60" width="26" height="18"/>
<rect class="bx" x="110" y="78" width="26" height="18"/>
<rect class="bx" x="110" y="96" width="26" height="18"/>
<rect class="bx" x="110" y="114" width="26" height="18"/>
<text class="s m" x="123" y="150" text-anchor="middle">T1</text>
<text class="s m" x="20" y="54">T_j = b_j + f_j(x_j), one path per column</text>
<rect class="bx" x="190" y="60" width="26" height="18"/>
<rect class="bx" x="190" y="78" width="26" height="18"/>
<rect class="bx" x="190" y="96" width="26" height="18"/>
<rect class="bx" x="190" y="114" width="26" height="18"/>
<text class="s m" x="203" y="150" text-anchor="middle">T2</text>
<rect class="bx" x="270" y="60" width="26" height="18"/>
<rect class="bx" x="270" y="78" width="26" height="18"/>
<rect class="bx" x="270" y="96" width="26" height="18"/>
<rect class="bx" x="270" y="114" width="26" height="18"/>
<text class="s m" x="283" y="150" text-anchor="middle">T3</text>
<path class="la" d="M170,160 V176" marker-end="url(#t257b)"/>
<defs><marker id="t257b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="30" y="180" width="310" height="40" rx="6"/>
<text class="s" x="185" y="205" text-anchor="middle">attention mixes the tokens</text>
<path class="la" d="M185,220 V238" marker-end="url(#t257b)"/>
<text class="s mono" x="197" y="250">y-hat</text>
<text class="s m" x="352" y="86">each column keeps</text>
<text class="s m" x="352" y="104">its own embedding</text>
<text class="s m" x="352" y="122">path</text>
</svg>
<figcaption>Tokenization turns a heterogeneous row into a set of typed vectors, so one attention block can compare columns.</figcaption>
</figure>

Tokenization matters because attention is permutation-equivariant over a set. A table's columns are a set, not an ordered sequence, so the transformer's structure fits the data better than an MLP's fixed coordinate order.

## 4. TabNet: sparse, sequential feature selection

TabNet (Arik & Pfister, 2019, arXiv:1908.07442) keeps the tree-like idea of using few features at a time, but makes the selection learned and instance-wise. It processes a row through `N_steps` decision steps. Each step has two blocks: a feature transformer and an attentive transformer.

The mask at step `i` is:

`M[i] = sparsemax(P[i-1] * h_i(a[i-1]))`

and the prior scale is the running product:

`P[i] = prod_{j<=i} (gamma - M[j])`

`sparsemax` (Martins & Astudillo, 2016) returns a sparse probability vector, so most features get exactly zero. The prior `P` tracks how much each feature has already been used: when `gamma = 1`, a feature used once gets prior zero and is never chosen again. `gamma > 1` relaxes that and allows reuse. The masked input `M[i] * f` goes through the feature transformer, whose output is split into `d[i]` (contributes to the final output) and `a[i]` (feeds the next step's mask). Summing the masks over steps gives an aggregate mask `M_agg` for global feature importance, while each step's mask explains a single row.

TabNet also pretrains with self-supervision: hide a fraction of the features and train a decoder to reconstruct them. The encoder that learns the table's dependencies is then fine-tuned on the labels, which helps when labels are few.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two TabNet decision steps over four features. Step one puts masks 0.6, 0, 0.3, 0.1 on the features. The prior for step two becomes 0.9, 1.5, 1.2, 1.4 with gamma 1.5. Step two then picks feature two with mask 0.7.">
<text class="h" x="20" y="20">TabNet: one decision step at a time</text>
<text class="s m" x="125" y="48" text-anchor="middle">f1</text>
<text class="s m" x="185" y="48" text-anchor="middle">f2</text>
<text class="s m" x="245" y="48" text-anchor="middle">f3</text>
<text class="s m" x="305" y="48" text-anchor="middle">f4</text>
<text class="s mono" x="20" y="74">M1</text>
<rect class="bxa" x="100" y="55" width="50" height="28"/>
<text class="s mono ac" x="125" y="74" text-anchor="middle">0.6</text>
<rect class="bx" x="160" y="55" width="50" height="28"/>
<text class="s mono m" x="185" y="74" text-anchor="middle">0</text>
<rect class="bxa" x="220" y="55" width="50" height="28"/>
<text class="s mono ac" x="245" y="74" text-anchor="middle">0.3</text>
<rect class="bxa" x="280" y="55" width="50" height="28"/>
<text class="s mono ac" x="305" y="74" text-anchor="middle">0.1</text>
<text class="s mono" x="20" y="124">P1</text>
<rect class="bx" x="100" y="105" width="50" height="28"/>
<text class="s mono" x="125" y="124" text-anchor="middle">0.9</text>
<rect class="bx" x="160" y="105" width="50" height="28"/>
<text class="s mono" x="185" y="124" text-anchor="middle">1.5</text>
<rect class="bx" x="220" y="105" width="50" height="28"/>
<text class="s mono" x="245" y="124" text-anchor="middle">1.2</text>
<rect class="bx" x="280" y="105" width="50" height="28"/>
<text class="s mono" x="305" y="124" text-anchor="middle">1.4</text>
<text class="s mono" x="20" y="174">M2</text>
<rect class="bx" x="100" y="155" width="50" height="28"/>
<text class="s mono m" x="125" y="174" text-anchor="middle">0</text>
<rect class="bxo" x="160" y="155" width="50" height="28"/>
<text class="s mono ok" x="185" y="174" text-anchor="middle">0.7</text>
<rect class="bx" x="220" y="155" width="50" height="28"/>
<text class="s mono m" x="245" y="174" text-anchor="middle">0</text>
<rect class="bx" x="280" y="155" width="50" height="28"/>
<text class="s mono m" x="305" y="174" text-anchor="middle">0</text>
<text class="s mono" x="20" y="215">M[i] = sparsemax( P[i-1] * h(a[i-1]) )</text>
<text class="s mono" x="20" y="237">P[i] = P[i-1] * (gamma - M[i]),  gamma = 1.5</text>
<text class="s m" x="20" y="259">a feature used before gets a smaller prior, so step 2 moves on</text>
</svg>
<figcaption>The prior is a memory of past masks: features already used lose weight, and sparsemax keeps only a few columns alive.</figcaption>
</figure>

On the paper's benchmarks TabNet reached 96.99% accuracy on Forest Cover Type and 99.2% on Poker Hand, with a compact model (about 470k parameters on Forest Cover). The catch is that the steps are sequential: inference cannot parallelize them, and later independent benchmarks often found tuned GBDTs still ahead.

## 5. NODE: differentiable oblivious trees

NODE (Popov, Morozov & Babenko, 2019, arXiv:1909.06312) attacks the problem from the other side: instead of adding a tree-like bias to a neural net, make a tree ensemble itself trainable by backpropagation.

The base learner is an **oblivious decision tree** (ODT), the same weak learner CatBoost uses. An ODT of depth `d` uses one splitting feature and one threshold per level, shared by every node at that level, so it is really a decision table with `2^d` entries. Inference is cheap and the ensemble is fast.

To make it differentiable, NODE replaces the hard feature choice with `alpha`-entmax over a learned feature-selection matrix `F`:

`f_hat_i(x) = sum_j x_j * entmax_alpha(F_ij)`

and replaces the Heaviside threshold with a two-class entmax:

`sigma_alpha(x) = entmax_alpha([x, 0])`
`c_i(x) = sigma_alpha( (f_i(x) - b_i) / tau_i )`

with learnable thresholds `b_i` and scales `tau_i`. The choice tensor is the outer product of all per-level pairs:

`C(x) = [c_1; 1-c_1] ⊗ [c_2; 1-c_2] ⊗ ... ⊗ [c_d; 1-c_d]`

and the tree output is the weighted sum of the response tensor `R`:

`h(x) = sum R[i1..id] * C[i1..id](x)`

Entmax with `alpha > 1` produces sparse distributions, so a level can commit to one feature, like a real tree. A NODE layer holds `m` such trees; layers are stacked DenseNet-style, and the final prediction averages every tree in every layer.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A depth-two oblivious tree. The root splits on feature three with probability 0.7 and 0.3. Both children split on feature one, the same feature at the same level, with 0.6 and 0.4. Leaf weights are 0.42, 0.28, 0.18 and 0.12.">
<text class="h" x="20" y="20">NODE: one split per level, shared</text>
<defs><marker id="t257d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="190" y="36" width="100" height="32" rx="5"/>
<text class="s mono" x="240" y="57" text-anchor="middle">x3 &gt; 0.5</text>
<path class="ln" d="M240,68 L150,110" marker-end="url(#t257d)"/>
<text class="s ac" x="180" y="96">0.7</text>
<path class="ln" d="M240,68 L330,110" marker-end="url(#t257d)"/>
<text class="s ac" x="300" y="96">0.3</text>
<rect class="bx" x="100" y="110" width="100" height="32" rx="5"/>
<text class="s mono" x="150" y="131" text-anchor="middle">x1 &gt; 0.2</text>
<rect class="bx" x="280" y="110" width="100" height="32" rx="5"/>
<text class="s mono" x="330" y="131" text-anchor="middle">x1 &gt; 0.2</text>
<path class="ln" d="M150,142 L80,205" marker-end="url(#t257d)"/>
<text class="s ac" x="100" y="180">0.6</text>
<path class="ln" d="M150,142 L190,205" marker-end="url(#t257d)"/>
<text class="s ac" x="180" y="180">0.4</text>
<path class="ln" d="M330,142 L300,205" marker-end="url(#t257d)"/>
<text class="s ac" x="300" y="180">0.6</text>
<path class="ln" d="M330,142 L410,205" marker-end="url(#t257d)"/>
<text class="s ac" x="380" y="180">0.4</text>
<rect class="bxo" x="40" y="205" width="80" height="30" rx="5"/>
<text class="s mono" x="80" y="225" text-anchor="middle">0.42</text>
<rect class="bx" x="150" y="205" width="80" height="30" rx="5"/>
<text class="s mono" x="190" y="225" text-anchor="middle">0.28</text>
<rect class="bx" x="260" y="205" width="80" height="30" rx="5"/>
<text class="s mono" x="300" y="225" text-anchor="middle">0.18</text>
<rect class="bx" x="370" y="205" width="80" height="30" rx="5"/>
<text class="s mono" x="410" y="225" text-anchor="middle">0.12</text>
<text class="s m" x="20" y="258">leaf weight = product of edge probabilities</text>
<text class="s m" x="20" y="276">output = sum of leaf weight times leaf value</text>
</svg>
<figcaption>Only one feature is compared per level, but the routing is soft, so gradients reach every leaf.</figcaption>
</figure>

NODE was a strong 2019 result, but it is also a cautionary tale: Gorishniy et al. (2021) found NODE did not consistently outperform GBDT once everyone was tuned, so a differentiable tree is not automatically a better tree.

## 6. FT-Transformer: attention across features

FT-Transformer (Gorishniy et al., 2021) is the cleanest "table as a set of tokens" design. After the Feature Tokenizer, the model is just a standard PreNorm transformer encoder over the `F + 1` tokens (features plus `[CLS]`). Because the sequence dimension is the number of columns, attention costs `O(F^2)` rather than `O(n^2)` over rows; rows are the batch.

Attention maps turn into a free interpretability tool. For a row, average the `[CLS]` attention over heads and layers, and you get a distribution over features that can rank importances. The paper checked this ranking against integrated gradients and found the simple average was a reasonable signal.

The paper's honest summary is that no family wins everywhere. A well-tuned ResNet was often better than attention models, and FT-Transformer was strongest exactly where GBDT-friendly structure appeared (the "intriguing property" the authors probe with a synthetic interpolation between tree-friendly and MLP-friendly targets). It also scales badly in the width of the table: double the columns and attention quadruples.

## 7. TabPFN: pretrain on synthetic tables

TabPFN (Hollmann et al., 2022, arXiv:2207.01848) is a prior-data fitted network (PFN). The idea comes from Müller et al. (2022): choose a prior over datasets `p(D)`, sample millions of datasets from it, and train a transformer to predict a held-out label given the rest of the dataset as context. The trained model approximates the posterior predictive distribution

`p(y_test | x_test, X_train, y_train)`

for that prior in a single forward pass. There is no per-dataset gradient step, no hyperparameter search, no fitting. The prior is the algorithm.

For tables the prior is a structural causal model: a random DAG, edges that are small neural nets with nonlinearities, Gaussian noise, and post-processing to make features discrete, skewed, or missing. A Bayesian neural network sits on top, and simpler graphs get higher probability, so the prior has an Occam bias toward simple causal explanations.

- **v1 (2022):** 12-layer transformer trained for 18,000 batches of 512 synthetic datasets, about 20 hours on one machine with 8 RTX 2080 Ti GPUs. Limits: 1,000 rows, 100 numeric features, 10 classes. A 32-pass ensemble over dataset permutations improved accuracy. Reported speedups up to 5,700× over tuned baselines.
- **v2 (Nature, January 2025, s41586-024-08328-6):** the key architectural change is two-way attention. Each cell attends to the other features in its row, then to the same feature across its column. That makes the model invariant to the order of both samples and features, and lets it extrapolate to tables bigger than those seen in training. It is pretrained on around 100 million synthetic datasets, supports 10,000 rows and 500 features, and needs less than 1,000 bytes per cell, so 50 million cells fit on one H100. It beats baselines tuned for 4 hours in 2.8 seconds (5,140× on classification, 3,000× on regression), and train-state caching gives about 300× CPU speedup when the training set is reused.
- **TabICL (Qu et al., 2025, arXiv:2502.05564)** splits the work into column-then-row attention: a column stage embeds rows into fixed-size vectors, then a row-stage transformer does in-context learning. It is pretrained on up to 60K samples, handles up to 500K, is on par with TabPFNv2, and is up to 10× faster.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A structural causal model is sampled, turned into a small synthetic table with one masked label, and fed to a transformer that learns to predict the masked label. At test time the same model predicts in one forward pass.">
<text class="h" x="20" y="20">TabPFN: learn the algorithm, not the dataset</text>
<defs><marker id="t257f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="36" width="42" height="24" rx="4"/>
<text class="s mono" x="41" y="52" text-anchor="middle">X1</text>
<rect class="bxa" x="92" y="36" width="42" height="24" rx="4"/>
<text class="s mono" x="113" y="52" text-anchor="middle">X2</text>
<rect class="bxo" x="56" y="86" width="42" height="24" rx="4"/>
<text class="s mono" x="77" y="102" text-anchor="middle">y</text>
<path class="ln" d="M62,48 H92" marker-end="url(#t257f)"/>
<path class="ln" d="M41,60 L66,86" marker-end="url(#t257f)"/>
<path class="ln" d="M113,60 L88,86" marker-end="url(#t257f)"/>
<text class="s m" x="20" y="130">sample an SCM</text>
<path class="la" d="M140,60 H160" marker-end="url(#t257f)"/>
<rect class="bx" x="165" y="30" width="168" height="80"/>
<rect class="gr" x="165" y="30" width="168" height="80"/>
<path class="gr" d="M165,50 H333 M165,70 H333 M165,90 H333 M207,30 V110 M249,30 V110 M291,30 V110"/>
<text class="s mono m" x="207" y="45" text-anchor="middle">x1</text>
<text class="s mono m" x="249" y="45" text-anchor="middle">x2</text>
<text class="s mono m" x="291" y="45" text-anchor="middle">x3</text>
<text class="s mono m" x="333" y="45" text-anchor="middle">y</text>
<text class="s mono" x="207" y="65" text-anchor="middle">1.2</text>
<text class="s mono" x="249" y="65" text-anchor="middle">0.4</text>
<text class="s mono" x="291" y="65" text-anchor="middle">2.1</text>
<text class="s mono" x="333" y="65" text-anchor="middle">0</text>
<text class="s mono" x="207" y="83" text-anchor="middle">0.3</text>
<text class="s mono" x="249" y="83" text-anchor="middle">1.1</text>
<text class="s mono" x="291" y="83" text-anchor="middle">0.2</text>
<text class="s mono" x="333" y="83" text-anchor="middle">1</text>
<text class="s mono" x="207" y="101" text-anchor="middle">2.0</text>
<text class="s mono" x="249" y="101" text-anchor="middle">0.8</text>
<text class="s mono" x="291" y="101" text-anchor="middle">1.4</text>
<text class="s mono wa" x="333" y="101" text-anchor="middle">?</text>
<text class="s m" x="350" y="62">millions of</text>
<text class="s m" x="350" y="80">synthetic tasks</text>
<path class="la" d="M249,115 V140" marker-end="url(#t257f)"/>
<rect class="bxa" x="80" y="145" width="338" height="40" rx="6"/>
<text class="s" x="249" y="170" text-anchor="middle">transformer: predict the masked label from the context</text>
<path class="la" d="M249,185 V210" marker-end="url(#t257f)"/>
<rect class="bxo" x="150" y="215" width="198" height="32" rx="6"/>
<text class="s mono" x="249" y="236" text-anchor="middle">p(y | x, train)</text>
<text class="s m" x="20" y="272">test time: one forward pass, no gradient steps</text>
</svg>
<figcaption>The prior defines a universe of tables; pretraining turns that universe into an algorithm that fits any new table in one pass.</figcaption>
</figure>

Why this works as a transformer topic: in-context learning is exactly the mechanism language models use, and a table is a prompt whose examples are rows. The model has learned to do the learning inside the forward pass.

## 8. TabPFN-2.5: scale, and the leaderboard

TabPFN-2.5 (Prior Labs, arXiv:2511.08667, November 2025) is the version that made tabular foundation models the default for small and medium data. Its technical report lists:

- **Scale:** 50,000 rows and 2,000 features, a 20× increase in data cells over TabPFNv2 (5× rows, 4× features).
- **Architecture:** depth raised from 12 to 18 layers for regression and 24 for classification, feature group size 3 (three features embedded together), and 64 additional learned "thinking" rows added to the input, which let the model refine its representation before predicting.
- **TabArena:** the living benchmark (Erickson et al., 2025, arXiv:2506.16791) curated 1,053 candidate datasets down to 51, ran 16 models including 3 foundation models, and ranks them with Elo (default random forest = 1000). TabPFN-2.5 leads TabArena in a single forward pass and matches AutoGluon 1.4 extreme mode tuned for 4 hours.
- **Win rates:** 100% against default XGBoost on small to medium classification sets (≤10,000 rows, 500 features), and 87% on larger ones up to 100,000 rows.
- **Product path:** Real-TabPFN-2.5 fine-tunes on real datasets, and a distillation engine converts the foundation model into an MLP or tree ensemble for fast deployment.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Three TabPFN generations drawn as bars on a log scale of data cells. Version one handles 1,000 rows by 100 features. Version two handles 10,000 rows by 500 features. Version 2.5 handles 50,000 rows by 2,000 features, twenty times the cells of version two.">
<text class="h" x="20" y="20">TabPFN grows by orders of magnitude</text>
<text class="s m" x="20" y="68">v1 (2022)</text>
<text class="s m" x="20" y="118">v2 (2025)</text>
<text class="s m" x="20" y="168">2.5 (2025)</text>
<rect class="bxa" x="120" y="48" width="50" height="28" rx="4"/>
<rect class="bxa" x="120" y="98" width="135" height="28" rx="4"/>
<rect class="bxo" x="120" y="148" width="200" height="28" rx="4"/>
<text class="s mono" x="180" y="68">1K rows x 100</text>
<text class="s mono" x="265" y="118">10K rows x 500</text>
<text class="s mono" x="330" y="168">50K rows x 2K</text>
<text class="s m" x="20" y="205">bar length is log scale of data cells (rows x features)</text>
<text class="s ok" x="20" y="223">2.5 is 20x the cells of v2</text>
</svg>
<figcaption>Each generation multiplies the size of the tables the model can read in one pass.</figcaption>
</figure>

A caveat belongs here. Foundation-model wins are benchmark wins, and benchmarks have contamination and selection risks; TabArena was built partly to reduce them. The other caveat is cost: in-context inference is fast compared with tuning an ensemble, but slower per prediction than a single tuned tree, and memory grows with the table.

## What actually matters

Five ideas separate the models that worked from the ones that did not:

1. **Feature identity.** A column is not a coordinate. Give it its own embedding path, then mix with a set-aware operator (tokenization, then attention).
2. **Sparse selection.** Real tables have many useless columns. TabNet's masks and trees' axis-aligned splits both spend capacity on few features.
3. **Axis-aligned, irregular functions.** Trees win because they cut on single features and stay piecewise constant. NODE tries to keep that bias while making it differentiable.
4. **Attention across columns.** FT-Transformer shows the transformer's natural fit is the feature axis, not the row axis.
5. **Pretraining across datasets.** TabPFN turns millions of synthetic tables into an algorithm, which beats per-dataset training when the table is small or medium.

The practical ranking at the end of 2025 looks like this: GBDT (CatBoost or XGBoost) is still the safe default for a single model on a medium table; TabPFN-family models win on small and medium tables and are the top of TabArena; AutoGluon-style ensembles win when compute is available. Deep tabular architectures trained from scratch are no longer the interesting frontier; pretrained tabular foundation models are.

## Model zoo (one line each)

| Model | Year | Core idea | Limit |
| --- | --- | --- | --- |
| TabTransformer | 2020 | transformer over categorical embeddings | numeric columns bypass attention |
| SAINT | 2021 | row attention + intersample attention | costs grow with batch |
| TabNet | 2019 | sequential sparse masks with a prior | steps are sequential |
| NODE | 2019 | differentiable oblivious trees | not reliably better than GBDT |
| FT-Transformer | 2021 | tokenizer + transformer over columns | O(F^2) in feature count |
| TabPFN v1 | 2022 | in-context learning on an SCM prior | 1K rows, 100 features |
| TabPFN v2 | 2025 | two-way attention on millions of synthetic sets | 10K rows, 500 features |
| TabICL | 2025 | column-then-row attention | 500K rows |
| TabPFN-2.5 | 2025 | deeper model, grouped features, scale | 50K rows, 2K features |

## Sources

- Grinsztajn, Oyallon, Varoquaux. *Why do tree-based models still outperform deep learning on tabular data?* arXiv:2207.08815.
- Shwartz-Ziv, Armon. *Tabular Data: Deep Learning is Not All You Need.* arXiv:2106.03253.
- Gorishniy, Rubachev, Khrulkov, Babenko. *Revisiting Deep Learning Models for Tabular Data.* arXiv:2106.11959.
- Gorishniy, Rubachev, Babenko. *On Embeddings for Numerical Features in Tabular Deep Learning.* arXiv:2203.05556.
- Huang, Khetan, Cvitkovic, Karnin. *TabTransformer.* arXiv:2012.06678.
- Somepalli et al. *SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training.* arXiv:2106.01342.
- Arik, Pfister. *TabNet: Attentive Interpretable Tabular Learning.* arXiv:1908.07442.
- Popov, Morozov, Babenko. *Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data.* arXiv:1909.06312.
- Hollmann, Müller, Eggensperger, Hutter. *TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second.* arXiv:2207.01848.
- Hollmann et al. *Accurate predictions on small data with a tabular foundation model.* Nature 637, 319-326 (2025). https://www.nature.com/articles/s41586-024-08328-6
- Prior Labs. *TabPFN-2.5: A tabular foundation model for small and medium data.* arXiv:2511.08667.
- Erickson et al. *TabArena: A Living Benchmark for Machine Learning on Tabular Data.* arXiv:2506.16791.
- Qu, Holzmüller, Varoquaux, Le Morvan. *TabICL.* arXiv:2502.05564.
- McElfresh et al. *When Do Neural Nets Outperform Boosted Trees on Tabular Data?* arXiv:2305.02997.
- Borisov et al. *Deep Neural Networks and Tabular Data: A Survey.* arXiv:2110.01889.
- Müller, Hollmann, Pineda, Hutter. *PFNs: Transformers Can Do Bayesian Inference.* arXiv:2112.10510.
