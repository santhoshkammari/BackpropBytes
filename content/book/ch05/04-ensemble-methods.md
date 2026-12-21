# Ensemble Methods

*Bagging · Random Forests · Gradient Boosting · XGBoost · LightGBM · CatBoost · Stacking*

## Idea
Ensembles combine many models into one stronger prediction. Bagging and Random Forests average independent trees to cut variance. Boosting adds trees one after another to fix errors and cut bias. Stacking learns how to combine different models.

## Picture
```mermaid
flowchart TD
    accTitle: Ensemble Methods
    accDescr: Flowchart: Deep trees: high variance; Bagging: bootstrap samples, average; Random Forest: random feature subsets; Shallow trees: high bias; Boosting: fix errors in sequence; ...
  A["Deep trees: high variance"] --> B["Bagging: bootstrap samples, average"]
  B --> C["Random Forest: random feature subsets"]
  K["Shallow trees: high bias"] --> D["Boosting: fix errors in sequence"]
  D --> E["AdaBoost: reweight samples"]
  D --> F["Gradient boosting: fit residuals"]
  F --> G["XGBoost"]
  F --> H["LightGBM"]
  F --> I["CatBoost"]
  C --> J["Stacking: meta-learner on out-of-fold predictions"]
  G --> J
  H --> J
  I --> J
```

Ensemble methods make gradient boosted trees dominate almost every tabular ML competition and production system. Build one decision tree and stop, leave huge performance behind. Understand *why* model combination works — and how bagging, boosting, and stacking differ — reach next level. Here dive.

Ensemble methods combine multiple models into one stronger prediction. Idea goes back to 1990s: Leo Breiman introduced bagging, later Random Forests; Freund and Schapire introduced AdaBoost. Today, gradient boosted trees (XGBoost, LightGBM, CatBoost) are default models for structured data across industries — fraud detection, recommendation engines, medical diagnosis.

## The Problem with a Single Tree

Imagine predicting house prices. We have five houses.

| **House** | **Sqft** | **Bedrooms** | **Near School?** | **Price ($k)** |
|---|---|---|---|---|
| A | 1200 | 2 | Yes | 250 |
| B | 1800 | 3 | No | 340 |
| C | 2400 | 4 | Yes | 510 |
| D | 1600 | 3 | Yes | 320 |
| E | 2000 | 3 | No | 400 |

Fit decision tree. It splits on sqft, then bedrooms, and predicts training data well. Now remove house C and retrain. Tree structure changes completely — different splits, different leaf values, wildly different predictions for new houses. Remove house A instead, get yet another tree. Each individual tree is *unstable*. Small training-data changes produce large model changes. Hallmark of high variance.

For long time, I thought "high variance" was abstract statistical concept. Not true. It means model is unreliable. Predictions deployed on Monday could look nothing like predictions from Tuesday retrain on slightly different data. Big problem.

## The Committee Idea

Analogy that helped me. Imagine appraising house. Ask one real estate agent. You get one number, colored by experience, recent deals, biases. One opinion.

Or ask fifty agents, each with different specialties and neighborhoods they know well, and average estimates. Some guess high, some low, but if errors do not all point same way, average lands closer to truth than any single guess.

Core ensemble idea. Train many models. Each makes mistakes. If mistakes are *diverse* — not all in same direction — combining them cancels noise. Committee knows more than any one member.

Make this precise. Suppose we have B models, each with variance σ² and average pairwise correlation ρ between predictions. Variance of average is:

`Var(average) = ρ·σ² + (1-ρ)·σ²/B`

If ρ = 1 — all models make same errors — averaging does nothing. If ρ = 0 — completely uncorrelated errors — variance shrinks by factor B. Lower model correlation means more help from averaging. That insight drives rest.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Variance of the average of B models, each with variance 1, against B. With rho 1 it stays at 1. With rho 0.3 it falls toward a floor of 0.3. With rho 0 it falls as 1 over B toward 0."><title>Variance of the average of B models, each with variance 1, against B. With rho 1 it stays at 1. With rho 0.3 it falls toward a floor of 0.3. With rho 0 it falls as 1 over B toward 0.</title><desc>Averaging helps only the uncorrelated part: the curve falls toward a floor of ρ·σ².</desc>
<defs><marker id="b0504an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M54,214 H424" marker-end="url(#b0504an)"/>
<path class="ln" d="M54,214 V24" marker-end="url(#b0504an)"/>
<text class="s m" x="50" y="18">Var(average) / σ²</text>
<path class="lw" d="M54,50.4 L57.6,50.4 L61.2,50.4 L64.8,50.4 L68.4,50.4 L72,50.4 L75.6,50.4 L79.2,50.4 L82.8,50.4 L86.4,50.4 L90,50.4 L93.6,50.4 L97.2,50.4 L100.8,50.4 L104.4,50.4 L108,50.4 L111.6,50.4 L115.2,50.4 L118.8,50.4 L122.4,50.4 L126,50.4 L129.6,50.4 L133.2,50.4 L136.8,50.4 L140.4,50.4 L144,50.4 L147.6,50.4 L151.2,50.4 L154.8,50.4 L158.4,50.4 L162,50.4 L165.6,50.4 L169.2,50.4 L172.8,50.4 L176.4,50.4 L180,50.4 L183.6,50.4 L187.2,50.4 L190.8,50.4 L194.4,50.4 L198,50.4 L201.6,50.4 L205.2,50.4 L208.8,50.4 L212.4,50.4 L216,50.4 L219.6,50.4 L223.2,50.4 L226.8,50.4 L230.4,50.4 L234,50.4 L237.6,50.4 L241.2,50.4 L244.8,50.4 L248.4,50.4 L252,50.4 L255.6,50.4 L259.2,50.4 L262.8,50.4 L266.4,50.4 L270,50.4 L273.6,50.4 L277.2,50.4 L280.8,50.4 L284.4,50.4 L288,50.4 L291.6,50.4 L295.2,50.4 L298.8,50.4 L302.4,50.4 L306,50.4 L309.6,50.4 L313.2,50.4 L316.8,50.4 L320.4,50.4 L324,50.4 L327.6,50.4 L331.2,50.4 L334.8,50.4 L338.4,50.4 L342,50.4 L345.6,50.4 L349.2,50.4 L352.8,50.4 L356.4,50.4 L360,50.4 L363.6,50.4 L367.2,50.4 L370.8,50.4 L374.4,50.4 L378,50.4 L381.6,50.4 L385.2,50.4 L388.8,50.4 L392.4,50.4 L396,50.4 L399.6,50.4 L403.2,50.4 L406.8,50.4 L410.4,50.4 L414,50.4"/>
<text class="s wa" x="414" y="42.4" text-anchor="end">ρ = 1: no help</text>
<path class="la" d="M54,50.4 L57.6,88 L61.2,107.1 L64.8,118.5 L68.4,126.2 L72,131.7 L75.6,135.8 L79.2,139.1 L82.8,141.6 L86.4,143.7 L90,145.5 L93.6,147 L97.2,148.3 L100.8,149.4 L104.4,150.3 L108,151.2 L111.6,152 L115.2,152.6 L118.8,153.2 L122.4,153.8 L126,154.3 L129.6,154.8 L133.2,155.2 L136.8,155.6 L140.4,155.9 L144,156.3 L147.6,156.6 L151.2,156.9 L154.8,157.1 L158.4,157.4 L162,157.6 L165.6,157.8 L169.2,158 L172.8,158.2 L176.4,158.4 L180,158.6 L183.6,158.8 L187.2,158.9 L190.8,159.1 L194.4,159.2 L198,159.3 L201.6,159.5 L205.2,159.6 L208.8,159.7 L212.4,159.8 L216,159.9 L219.6,160 L223.2,160.1 L226.8,160.2 L230.4,160.3 L234,160.4 L237.6,160.5 L241.2,160.6 L244.8,160.7 L248.4,160.7 L252,160.8 L255.6,160.9 L259.2,160.9 L262.8,161 L266.4,161.1 L270,161.1 L273.6,161.2 L277.2,161.3 L280.8,161.3 L284.4,161.4 L288,161.4 L291.6,161.5 L295.2,161.5 L298.8,161.6 L302.4,161.6 L306,161.7 L309.6,161.7 L313.2,161.8 L316.8,161.8 L320.4,161.8 L324,161.9 L327.6,161.9 L331.2,162 L334.8,162 L338.4,162 L342,162.1 L345.6,162.1 L349.2,162.1 L352.8,162.2 L356.4,162.2 L360,162.2 L363.6,162.3 L367.2,162.3 L370.8,162.3 L374.4,162.3 L378,162.4 L381.6,162.4 L385.2,162.4 L388.8,162.4 L392.4,162.5 L396,162.5 L399.6,162.5 L403.2,162.5 L406.8,162.6 L410.4,162.6 L414,162.6"/>
<text class="s ac" x="414" y="154.6" text-anchor="end">ρ = 0.3: floor 0.3</text>
<path class="lo" d="M54,50.4 L57.6,104.2 L61.2,131.4 L64.8,147.8 L68.4,158.7 L72,166.6 L75.6,172.5 L79.2,177.1 L82.8,180.7 L86.4,183.8 L90,186.3 L93.6,188.4 L97.2,190.2 L100.8,191.8 L104.4,193.2 L108,194.4 L111.6,195.5 L115.2,196.5 L118.8,197.3 L122.4,198.1 L126,198.8 L129.6,199.5 L133.2,200.1 L136.8,200.7 L140.4,201.2 L144,201.7 L147.6,202.1 L151.2,202.5 L154.8,202.9 L158.4,203.2 L162,203.6 L165.6,203.9 L169.2,204.2 L172.8,204.5 L176.4,204.7 L180,205 L183.6,205.2 L187.2,205.4 L190.8,205.7 L194.4,205.9 L198,206.1 L201.6,206.2 L205.2,206.4 L208.8,206.6 L212.4,206.7 L216,206.9 L219.6,207 L223.2,207.2 L226.8,207.3 L230.4,207.5 L234,207.6 L237.6,207.7 L241.2,207.8 L244.8,207.9 L248.4,208 L252,208.1 L255.6,208.2 L259.2,208.3 L262.8,208.4 L266.4,208.5 L270,208.6 L273.6,208.7 L277.2,208.8 L280.8,208.9 L284.4,208.9 L288,209 L291.6,209.1 L295.2,209.2 L298.8,209.2 L302.4,209.3 L306,209.4 L309.6,209.4 L313.2,209.5 L316.8,209.5 L320.4,209.6 L324,209.7 L327.6,209.7 L331.2,209.8 L334.8,209.8 L338.4,209.9 L342,209.9 L345.6,210 L349.2,210 L352.8,210.1 L356.4,210.1 L360,210.2 L363.6,210.2 L367.2,210.2 L370.8,210.3 L374.4,210.3 L378,210.4 L381.6,210.4 L385.2,210.4 L388.8,210.5 L392.4,210.5 L396,210.6 L399.6,210.6 L403.2,210.6 L406.8,210.7 L410.4,210.7 L414,210.7"/>
<text class="s ok" x="414" y="202.7" text-anchor="end">ρ = 0: falls as 1/B</text>
<line class="gr dash" x1="54" y1="164.9" x2="414" y2="164.9"/>
<text class="s m" x="54" y="232" text-anchor="middle">1</text>
<text class="s m" x="230.3" y="232" text-anchor="middle">25</text>
<text class="s m" x="414" y="232" text-anchor="middle">50</text>
<text class="s m" x="230.3" y="254" text-anchor="middle">B = number of models averaged</text>
<text class="s m" x="48" y="218" text-anchor="end">0</text>
<text class="s m" x="48" y="168.9" text-anchor="end">0.3</text>
<text class="s m" x="48" y="54.4" text-anchor="end">1</text>
</svg>
<figcaption>Averaging helps only the uncorrelated part: the curve falls toward a floor of ρ·σ².</figcaption>
</figure>

## Bootstrap Sampling

We need diverse models. One way: give each model different view of data. But we have one dataset. Cannot conjure new data.

Next best thing. Take N training examples and sample N examples *with replacement*. Reach into dataset, grab random example, put it back, repeat N times. Some examples get picked twice or three times. Others never get picked. Resulting dataset — **bootstrap sample** — has same size as original, different composition.

Back to five houses. One bootstrap sample might be {A, A, C, D, E} — house A appears twice, house B is missing. Another might be {B, C, C, D, E}. Each bootstrap sample captures about 63.2% of unique original examples. Remaining 36.8% stay out — and soon become useful.

Where does 63.2% come from? Each example has (1 - 1/N) probability of getting skipped in one draw, and there are N draws. Probability of getting skipped entirely is (1 - 1/N)^N, which approaches 1/e ≈ 0.368 as N grows. Fraction that gets in is 1 - 1/e ≈ 0.632.

## Bagging: Train Independently, Average Together

Leo Breiman's 1996 insight joined these pieces into **bagging** — short for **bootstrap aggregating**. Create many bootstrap samples, train independent model on each one, and aggregate results. For regression, take mean. For classification, take majority vote.

Walk through with houses. We create three bootstrap samples from five houses:

```text
Bootstrap 1: {A, A, C, D, E}  → Train tree₁ → predicts new house at $375k
Bootstrap 2: {B, C, C, D, E}  → Train tree₂ → predicts new house at $410k
Bootstrap 3: {A, B, D, D, E}  → Train tree₃ → predicts new house at $355k

Bagged prediction: mean(375, 410, 355) = $380k
```

Each tree saw different house mix. Tree₁ never saw house B. Tree₂ never saw house A. They overfit in different directions — average them, individual overfitting patterns wash out. Variance drops, bias stays same, because each tree is still deep, high-capacity model that can approximate complex patterns.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Five houses A to E. Bootstrap 1 is A, A, C, D, E and leaves out B; tree 1 predicts 375k. Bootstrap 2 is B, C, C, D, E and leaves out A; tree 2 predicts 410k. Bootstrap 3 is A, B, D, D, E and leaves out C; tree 3 predicts 355k. The bagged prediction is the mean, 380k."><title>Five houses A to E. Bootstrap 1 is A, A, C, D, E and leaves out B; tree 1 predicts 375k. Bootstrap 2 is B, C, C, D, E and leaves out A; tree 2 predicts 410k. Bootstrap 3 is A, B, D, D, E and leaves out C; tree 3 predicts 355k. The bagged prediction is the mean, 380k.</title><desc>Each tree trains on its own sample drawn with replacement; averaging their answers gives the bagged prediction.</desc>
<defs><marker id="b0504ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0504bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">training set</text>
<rect class="bxa" x="20" y="30" width="24" height="26" rx="3"/>
<text class="s" x="32" y="48" text-anchor="middle">A</text>
<rect class="bxa" x="46" y="30" width="24" height="26" rx="3"/>
<text class="s" x="58" y="48" text-anchor="middle">B</text>
<rect class="bxa" x="72" y="30" width="24" height="26" rx="3"/>
<text class="s" x="84" y="48" text-anchor="middle">C</text>
<rect class="bxa" x="98" y="30" width="24" height="26" rx="3"/>
<text class="s" x="110" y="48" text-anchor="middle">D</text>
<rect class="bxa" x="124" y="30" width="24" height="26" rx="3"/>
<text class="s" x="136" y="48" text-anchor="middle">E</text>
<text class="s m" x="160" y="48">draw 5 with replacement</text>
<rect class="bx" x="20" y="92" width="24" height="26" rx="3"/>
<text class="s" x="32" y="110" text-anchor="middle">A</text>
<rect class="bx" x="46" y="92" width="24" height="26" rx="3"/>
<text class="s" x="58" y="110" text-anchor="middle">A</text>
<rect class="bx" x="72" y="92" width="24" height="26" rx="3"/>
<text class="s" x="84" y="110" text-anchor="middle">C</text>
<rect class="bx" x="98" y="92" width="24" height="26" rx="3"/>
<text class="s" x="110" y="110" text-anchor="middle">D</text>
<rect class="bx" x="124" y="92" width="24" height="26" rx="3"/>
<text class="s" x="136" y="110" text-anchor="middle">E</text>
<text class="s wa" x="156" y="110">out: B</text>
<path class="ln" d="M228,105 H248" marker-end="url(#b0504bn)"/>
<rect class="bx" x="252" y="92" width="64" height="26" rx="5"/>
<text class="s" x="284" y="109.2" text-anchor="middle">tree₁</text>
<path class="ln" d="M316,105 H332" marker-end="url(#b0504bn)"/>
<text class="s" x="338" y="110">$375k</text>
<path class="la" d="M384,105 L404,168" marker-end="url(#b0504ba)"/>
<rect class="bx" x="20" y="154" width="24" height="26" rx="3"/>
<text class="s" x="32" y="172" text-anchor="middle">B</text>
<rect class="bx" x="46" y="154" width="24" height="26" rx="3"/>
<text class="s" x="58" y="172" text-anchor="middle">C</text>
<rect class="bx" x="72" y="154" width="24" height="26" rx="3"/>
<text class="s" x="84" y="172" text-anchor="middle">C</text>
<rect class="bx" x="98" y="154" width="24" height="26" rx="3"/>
<text class="s" x="110" y="172" text-anchor="middle">D</text>
<rect class="bx" x="124" y="154" width="24" height="26" rx="3"/>
<text class="s" x="136" y="172" text-anchor="middle">E</text>
<text class="s wa" x="156" y="172">out: A</text>
<path class="ln" d="M228,167 H248" marker-end="url(#b0504bn)"/>
<rect class="bx" x="252" y="154" width="64" height="26" rx="5"/>
<text class="s" x="284" y="171.2" text-anchor="middle">tree₂</text>
<path class="ln" d="M316,167 H332" marker-end="url(#b0504bn)"/>
<text class="s" x="338" y="172">$410k</text>
<path class="la" d="M384,167 L404,168" marker-end="url(#b0504ba)"/>
<rect class="bx" x="20" y="216" width="24" height="26" rx="3"/>
<text class="s" x="32" y="234" text-anchor="middle">A</text>
<rect class="bx" x="46" y="216" width="24" height="26" rx="3"/>
<text class="s" x="58" y="234" text-anchor="middle">B</text>
<rect class="bx" x="72" y="216" width="24" height="26" rx="3"/>
<text class="s" x="84" y="234" text-anchor="middle">D</text>
<rect class="bx" x="98" y="216" width="24" height="26" rx="3"/>
<text class="s" x="110" y="234" text-anchor="middle">D</text>
<rect class="bx" x="124" y="216" width="24" height="26" rx="3"/>
<text class="s" x="136" y="234" text-anchor="middle">E</text>
<text class="s wa" x="156" y="234">out: C</text>
<path class="ln" d="M228,229 H248" marker-end="url(#b0504bn)"/>
<rect class="bx" x="252" y="216" width="64" height="26" rx="5"/>
<text class="s" x="284" y="233.2" text-anchor="middle">tree₃</text>
<path class="ln" d="M316,229 H332" marker-end="url(#b0504bn)"/>
<text class="s" x="338" y="234">$355k</text>
<path class="la" d="M384,229 L404,168" marker-end="url(#b0504ba)"/>
<rect class="bxo" x="406" y="140" width="66" height="56" rx="5"/>
<text class="s" x="439" y="163.2" text-anchor="middle">mean</text>
<text x="439" y="180.9" text-anchor="middle">$380k</text>
<path class="ln" d="M70,56 V86" marker-end="url(#b0504bn)"/>
<text class="s m" x="20" y="290">Each sample keeps about 63.2% of the unique rows;</text>
<text class="s m" x="20" y="308">the other 36.8% are out-of-bag.</text>
</svg>
<figcaption>Each tree trains on its own sample drawn with replacement; averaging their answers gives the bagged prediction.</figcaption>
</figure>

Critical nuance: bagging helps only models with high variance to start. Bagging linear regression wastes time — linear models are already low-variance. Errors of fifty linear regressions trained on slightly different data will be nearly identical. Averaging identical errors does nothing. Bagging deep, unpruned decision tree — famously twitchy and training-data sensitive — is where magic happens. Real estate committee, each agent seeing slightly different comparable sales, becomes much more reliable than one agent alone.

## Random Forest: Decorrelating the Committee

Bagging helped, but flaw remains. If house dataset has one extremely predictive feature — say square footage — every bagged tree splits on square footage first. Different bootstrap samples, yes, but same dominant feature creates similar tree structures. Fifty real estate agents read same playbook. Predictions become correlated, and correlated predictions do not cancel errors well.

Breiman's 2001 fix was elegant. At each split in each tree, instead of considering all available features, **consider only random subset**. Force tree to sometimes ignore square footage and split on bedrooms, school proximity, or lot size instead. This is **Random Forest**.

Sounds counterproductive. We deliberately withhold information from each tree, making each tree slightly worse. Reason: it *decorrelates* trees. Some split first on square footage. Others on bedrooms. Others on neighborhood. Each tree takes different path through feature space, producing structurally different predictions. Diverse predictions make averaging powerful.

Think back to committee analogy. If every agent uses same comparable-sales method, all go wrong same way. Force some agents to focus on school district quality, others on lot size trends, others on renovation impact — even if each estimate is slightly less informed — averaged estimate becomes far more robust. Trade individual accuracy for collective diversity. Net result: better prediction.

At each split in each tree, standard practice is √p random features for classification, or p/3 for regression, where p is total feature count. Every tree grows deep — no pruning, leaves can be as small as one sample. This gives each tree low bias (captures complex patterns) and high variance (sensitive to training data), exactly what bagging can fix.

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="Left, bagging: all three trees split first on square footage, so they look alike. Right, Random Forest: each split sees only a random subset of features, so roots differ: square footage, bedrooms, near school."><title>Left, bagging: all three trees split first on square footage, so they look alike. Right, Random Forest: each split sees only a random subset of features, so roots differ: square footage, bedrooms, near school.</title><desc>Random feature subsets force different first splits, so the trees disagree in useful ways and averaging cancels more error.</desc>
<defs><marker id="b0504dn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="24" text-anchor="middle">Bagging</text>
<text class="s m" x="120" y="42" text-anchor="middle">all features at every split</text>
<text class="h" x="360" y="24" text-anchor="middle">Random Forest</text>
<text class="s m" x="360" y="42" text-anchor="middle">random subset per split</text>
<rect class="bxw" x="76" y="58" width="88" height="28" rx="5"/>
<text class="s" x="120" y="76.2" text-anchor="middle">sqft</text>
<path class="ln" d="M120,86 L94,106" marker-end="url(#b0504dn)"/>
<rect class="bx" x="80" y="108" width="28" height="18" rx="3"/>
<path class="ln" d="M120,86 L146,106" marker-end="url(#b0504dn)"/>
<rect class="bx" x="132" y="108" width="28" height="18" rx="3"/>
<rect class="bxw" x="76" y="134" width="88" height="28" rx="5"/>
<text class="s" x="120" y="152.2" text-anchor="middle">sqft</text>
<path class="ln" d="M120,162 L94,182" marker-end="url(#b0504dn)"/>
<rect class="bx" x="80" y="184" width="28" height="18" rx="3"/>
<path class="ln" d="M120,162 L146,182" marker-end="url(#b0504dn)"/>
<rect class="bx" x="132" y="184" width="28" height="18" rx="3"/>
<rect class="bxw" x="76" y="210" width="88" height="28" rx="5"/>
<text class="s" x="120" y="228.2" text-anchor="middle">sqft</text>
<path class="ln" d="M120,238 L94,258" marker-end="url(#b0504dn)"/>
<rect class="bx" x="80" y="260" width="28" height="18" rx="3"/>
<path class="ln" d="M120,238 L146,258" marker-end="url(#b0504dn)"/>
<rect class="bx" x="132" y="260" width="28" height="18" rx="3"/>
<rect class="bxo" x="316" y="58" width="88" height="28" rx="5"/>
<text class="s" x="360" y="76.2" text-anchor="middle">sqft</text>
<path class="ln" d="M360,86 L334,106" marker-end="url(#b0504dn)"/>
<rect class="bx" x="320" y="108" width="28" height="18" rx="3"/>
<path class="ln" d="M360,86 L386,106" marker-end="url(#b0504dn)"/>
<rect class="bx" x="372" y="108" width="28" height="18" rx="3"/>
<rect class="bxo" x="316" y="134" width="88" height="28" rx="5"/>
<text class="s" x="360" y="152.2" text-anchor="middle">bedrooms</text>
<path class="ln" d="M360,162 L334,182" marker-end="url(#b0504dn)"/>
<rect class="bx" x="320" y="184" width="28" height="18" rx="3"/>
<path class="ln" d="M360,162 L386,182" marker-end="url(#b0504dn)"/>
<rect class="bx" x="372" y="184" width="28" height="18" rx="3"/>
<rect class="bxo" x="316" y="210" width="88" height="28" rx="5"/>
<text class="s" x="360" y="228.2" text-anchor="middle">school</text>
<path class="ln" d="M360,238 L334,258" marker-end="url(#b0504dn)"/>
<rect class="bx" x="320" y="260" width="28" height="18" rx="3"/>
<path class="ln" d="M360,238 L386,258" marker-end="url(#b0504dn)"/>
<rect class="bx" x="372" y="260" width="28" height="18" rx="3"/>
<line class="gr" x1="240" y1="20" x2="240" y2="280"/>
<text class="s wa" x="120" y="304" text-anchor="middle">look-alike trees</text>
<text class="s ok" x="360" y="304" text-anchor="middle">diverse trees</text>
</svg>
<figcaption>Random feature subsets force different first splits, so the trees disagree in useful ways and averaging cancels more error.</figcaption>
</figure>

And because every tree is independent, this is **embarrassingly parallel**. Train 500 trees on 500 cores and wall-clock time barely changes. In scikit-learn, set `n_jobs=-1` to use all available cores.

## Out-of-Bag Score and Feature Importance

Remember 36.8% of examples left out of each bootstrap sample? Those examples give something valuable. For any training example, about one-third of trees never saw it during training. Predict that example using *only* trees that did not train on it, get validation score without separate holdout set. This is **out-of-bag (OOB) score**, essentially leave-one-out cross-validation — for free.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Grid of houses A to E against trees 1 to 3, showing how many times each house was drawn. B is out of tree 1, A out of tree 2, C out of tree 3. The out-of-bag prediction for B uses only tree 1."><title>Grid of houses A to E against trees 1 to 3, showing how many times each house was drawn. B is out of tree 1, A out of tree 2, C out of tree 3. The out-of-bag prediction for B uses only tree 1.</title><desc>Each house is scored only by the trees that never saw it; the zeros in a row are its free validation set.</desc>
<defs><marker id="b0504eo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="24">times each house was drawn</text>
<text class="s" x="145" y="42" text-anchor="middle">tree 1</text>
<text class="s" x="215" y="42" text-anchor="middle">tree 2</text>
<text class="s" x="285" y="42" text-anchor="middle">tree 3</text>
<text x="96" y="72" text-anchor="end">A</text>
<rect class="bx" x="112" y="52" width="66" height="30" rx="3"/>
<text class="s" x="145" y="72" text-anchor="middle">2</text>
<rect class="bxw" x="182" y="52" width="66" height="30" rx="3"/>
<text class="s wa" x="215" y="72" text-anchor="middle">out</text>
<rect class="bx" x="252" y="52" width="66" height="30" rx="3"/>
<text class="s" x="285" y="72" text-anchor="middle">1</text>
<text x="96" y="106" text-anchor="end">B</text>
<rect class="bxo" x="112" y="86" width="66" height="30" rx="3"/>
<text class="s ok" x="145" y="106" text-anchor="middle">out</text>
<rect class="bx" x="182" y="86" width="66" height="30" rx="3"/>
<text class="s" x="215" y="106" text-anchor="middle">1</text>
<rect class="bx" x="252" y="86" width="66" height="30" rx="3"/>
<text class="s" x="285" y="106" text-anchor="middle">1</text>
<text x="96" y="140" text-anchor="end">C</text>
<rect class="bx" x="112" y="120" width="66" height="30" rx="3"/>
<text class="s" x="145" y="140" text-anchor="middle">1</text>
<rect class="bx" x="182" y="120" width="66" height="30" rx="3"/>
<text class="s" x="215" y="140" text-anchor="middle">2</text>
<rect class="bxw" x="252" y="120" width="66" height="30" rx="3"/>
<text class="s wa" x="285" y="140" text-anchor="middle">out</text>
<text x="96" y="174" text-anchor="end">D</text>
<rect class="bx" x="112" y="154" width="66" height="30" rx="3"/>
<text class="s" x="145" y="174" text-anchor="middle">1</text>
<rect class="bx" x="182" y="154" width="66" height="30" rx="3"/>
<text class="s" x="215" y="174" text-anchor="middle">1</text>
<rect class="bx" x="252" y="154" width="66" height="30" rx="3"/>
<text class="s" x="285" y="174" text-anchor="middle">2</text>
<text x="96" y="208" text-anchor="end">E</text>
<rect class="bx" x="112" y="188" width="66" height="30" rx="3"/>
<text class="s" x="145" y="208" text-anchor="middle">1</text>
<rect class="bx" x="182" y="188" width="66" height="30" rx="3"/>
<text class="s" x="215" y="208" text-anchor="middle">1</text>
<rect class="bx" x="252" y="188" width="66" height="30" rx="3"/>
<text class="s" x="285" y="208" text-anchor="middle">1</text>
<path class="lo" d="M326,101 H350" marker-end="url(#b0504eo)"/>
<rect class="bxo" x="354" y="77" width="120" height="48" rx="5"/>
<text class="s" x="414" y="97.2" text-anchor="middle">OOB for B:</text>
<text class="s ok" x="414" y="113.2" text-anchor="middle">tree 1 only</text>
<text class="s m" x="20" y="248">"out" cells: trees that never saw that house.</text>
<text class="s m" x="20" y="268">With 500 trees, each house has about 1/3 of them.</text>
</svg>
<figcaption>Each house is scored only by the trees that never saw it; the zeros in a row are its free validation set.</figcaption>
</figure>

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=500, oob_score=True, n_jobs=-1)
rf.fit(X_train, y_train)
print(f"OOB accuracy: {rf.oob_score_:.4f}")
```

OOB score is reliable for development and quick iteration. For final stakeholder reporting, still use proper k-fold cross-validation.

Now feature importance. Random Forest gives `.feature_importances_`, measuring average decrease in impurity (Gini or entropy) across splits using that feature. This is **mean decrease in impurity (MDI)**. Fast. Convenient. Trap.

MDI is **biased toward high-cardinality features**. Feature with thousands of unique values — zip code or user ID — gets more split chances, accumulating more importance even if mostly memorizing noise. I once shipped model where MDI said "user\_id" was third most important feature. Red flag. Overfitting, not signal.

Fix: **permutation importance**. Shuffle one feature's values, measure accuracy drop. If feature matters, performance tanks. If not, nothing changes. Model-agnostic, no cardinality bias, much more honest picture of what model depends on.

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(rf, X_test, y_test, n_repeats=10, n_jobs=-1)
feature_names = X_test.columns if hasattr(X_test, 'columns') else [f"f{i}" for i in range(X_test.shape[1])]
for i in result.importances_mean.argsort()[::-1][:10]:
    print(f"{feature_names[i]:30s} "
          f"{result.importances_mean[i]:.4f} ± {result.importances_std[i]:.4f}")
```

Use MDI for quick exploration while iterating. Use permutation importance for anything you present to stakeholder or use for feature-selection decisions.

## The Boosting Philosophy

Bagging and boosting start at opposite ends of bias-variance trade-off. Bagging takes high-variance models, trains independently, averages to reduce variance. Boosting takes high-bias models — usually very shallow trees, sometimes one-split **decision stump** — and trains them *sequentially*, where each new model focuses on fixing what current ensemble gets wrong.

Real estate committee analogy evolves. Bagging was fifty independent agents doing their own appraisal, averaged at end. Boosting is more like *relay team*. First agent gives rough estimate. Second sees where estimate is off and corrects it. Third corrects remaining errors. Each agent specializes in predecessor mistakes. After enough rounds, cumulative corrections converge to accurate answer.

This sequential, error-correcting approach reduces **bias** — it learns patterns no single weak model can capture alone, no matter how many features it sees. Trade-off: boosting overfits more easily and is more sensitive to hyperparameters than bagging. It demands more care. But tuned well, boosted trees are strongest models for structured data. Period.

## AdaBoost: The Original Booster

AdaBoost — Adaptive Boosting — arrived in 1997 from Freund and Schapire. First practical boosting algorithm. Mechanism is surprisingly intuitive.

Start with five houses, each weight 1/5. Train decision stump — weakest possible tree, one split — to predict prices. It gets houses A, B, and D roughly right, but badly misses C and E. Next step: *increase weights* of C and E and decrease weights of A, B, and D. Train new stump on reweighted data. New stump focuses on hard cases because they carry more weight. It might get C right but miss D. Reweight again. Train again.

Final prediction is *weighted vote* of all stumps, where each stump's vote weight is proportional to accuracy. Good learners get loud voice; bad learners get whisper. Specifically, learner weight α is α = ½ · ln((1 − error) / error). Stump with 10% error gets large positive weight. Stump with 50% error — no better than coin flip — gets zero weight. Exponential weighting means mistakes get penalized *exponentially* — missing hard example costs far more than getting easy one right.

AdaBoost is historically important and theoretically elegant. It showed many weak learners can become strong learner. But practical weakness limits modern use: it keeps upweighting hard examples, and some hard examples are mislabeled data or genuine outliers. Noisy labels and outliers can hijack training because AdaBoost keeps throwing more weight at fundamentally unpredictable examples. Gradient boosting mostly replaced it. Know what AdaBoost is. Know why it matters. Probably do not use it in production.

## Gradient Boosting: Hiking Down a Valley

Gradient boosting, introduced by Jerome Friedman in 2001, takes different path from AdaBoost. Instead of reweighting samples, each new tree directly predicts **residuals** — errors — of current ensemble.

Trace it with houses. Start with dumbest possible prediction: average of all prices.

```text
Step 0: Predict mean for everything
  F₀ = mean(250, 340, 510, 320, 400) = $364k for every house
Residuals (what we got wrong):
  House A: 250 - 364 = -114    (overpredicted by $114k)
  House B: 340 - 364 =  -24
  House C: 510 - 364 = +146    (underpredicted by $146k)
  House D: 320 - 364 =  -44
  House E: 400 - 364 =  +36

Step 1: Train a small tree to predict these residuals
  tree₁ learns: "big houses → positive residual, small houses → negative"
  tree₁(A) ≈ -100, tree₁(C) ≈ +130, ...

Update: F₁ = F₀ + η · tree₁    (η is the learning rate, say 0.1)
  House A: 364 + 0.1·(-100) = $354k   (closer to $250, but slowly)
  House C: 364 + 0.1·(+130) = $377k   (closer to $510, but slowly)

Step 2: Compute new residuals from F₁, train tree₂ on those...
Step 3: And again...
```

Each tree makes small correction. After enough rounds, cumulative corrections converge to true prices.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Prices of houses A to E: 250, 340, 510, 320, 400 thousand. Step 0 predicts the mean, 364, for all. Residuals are minus 114, minus 24, plus 146, minus 44, plus 36. Tree 1 learns these; with learning rate 0.1, house A moves to 354 and house C to 377."><title>Prices of houses A to E: 250, 340, 510, 320, 400 thousand. Step 0 predicts the mean, 364, for all. Residuals are minus 114, minus 24, plus 146, minus 44, plus 36. Tree 1 learns these; with learning rate 0.1, house A moves to 354 and house C to 377.</title><desc>Boosting starts from the mean and fits the next tree to the residuals; each step moves predictions a little toward the truth.</desc>
<line class="ln" x1="60" y1="230" x2="460" y2="230"/>
<text class="s m" x="54" y="205.4" text-anchor="end">250</text>
<text class="s m" x="54" y="140.3" text-anchor="end">364</text>
<text class="s m" x="54" y="62.6" text-anchor="end">500</text>
<line class="la dash" x1="60" y1="136.3" x2="460" y2="136.3"/>
<text class="s ac" x="300" y="128.3" text-anchor="middle">F₀ = 364</text>
<path class="lw" d="M100.0,136.3 V201.4"/>
<text class="s wa" x="108" y="172.85">−114</text>
<text x="100" y="248" text-anchor="middle">A</text>
<circle class="fm" cx="100" cy="201.4" r="5"/>
<path class="lw" d="M180.0,136.3 V150.0"/>
<text class="s wa" x="188" y="147.15">−24</text>
<text x="180" y="248" text-anchor="middle">B</text>
<circle class="fm" cx="180" cy="150" r="5"/>
<path class="lo" d="M260.0,136.3 V52.9"/>
<text class="s ok" x="268" y="98.6">+146</text>
<text x="260" y="248" text-anchor="middle">C</text>
<circle class="fm" cx="260" cy="52.9" r="5"/>
<path class="lw" d="M340.0,136.3 V161.4"/>
<text class="s wa" x="348" y="152.85">−44</text>
<text x="340" y="248" text-anchor="middle">D</text>
<circle class="fm" cx="340" cy="161.4" r="5"/>
<path class="lo" d="M420.0,136.3 V115.7"/>
<text class="s ok" x="428" y="130">+36</text>
<text x="420" y="248" text-anchor="middle">E</text>
<circle class="fm" cx="420" cy="115.7" r="5"/>
<text class="s" x="20" y="272">F₁ = F₀ + 0.1 · tree₁:  A 364 → 354,  C 364 → 377</text>
<text class="s m" x="20" y="292">dots: true price ($k); bars: residuals</text>
</svg>
<figcaption>Boosting starts from the mean and fits the next tree to the residuals; each step moves predictions a little toward the truth.</figcaption>
</figure>

Now why call it *gradient* boosting? This part took me time. In example above, residuals (y − ŷ) happen to be negative gradient of squared error loss with respect to predictions. Fit tree to residuals, fit tree to direction that reduces loss most. This is gradient descent — not in parameter space like neural network, but in *function space*. Each new tree is downhill step on loss surface.

Analogy that made this click. Imagine hiking down valley, but each step is new tree nudging predictions closer to truth. Gradient tells downhill direction. Learning rate controls step size. Best part: framework works for *any* differentiable loss function — not just squared error. For classification, use log-loss. For robust regression, use absolute error or Huber loss. For quantile regression, use quantile loss. Each time, compute gradient of chosen loss, train next tree on that gradient.

### The Learning Rate: Why Small Steps Win

Learning rate η (typically 0.01 to 0.1) controls how much each tree contributes. Tree predicts residual +130, but we add only 0.1 × 130 = 13. Seems wasteful — why not take full correction?

Because small steps generalize better. Each tree may overfit residuals a little. If we trust it fully (η = 1), overfitting goes straight into predictions. Shrink contribution to 10%, overfitting gets diluted. We need more trees to reach same place, but path is smoother and less likely to chase noise. This is **shrinkage**, one of most important regularization techniques in gradient boosting.

Practical rule: set learning rate small (0.01–0.05), then increase number of trees until validation performance stops improving. Smaller learning rates almost always generalize better — cost is compute, gain is real accuracy.

### The Overfitting Danger

Here gradient boosting diverges sharply from Random Forest. In Random Forest, adding more trees never hurts — you average independent models, and averages only get more stable with more samples. In gradient boosting, each new tree deliberately chases remaining errors. After enough rounds, model starts memorizing noise in training data. Validation performance plateaus, then degrades.

This is why **early stopping is non-negotiable**. Monitor validation loss each round. When it stops improving for set number of rounds (say 50), stop training. Every serious gradient boosting implementation supports this. Use it. Always. No good scenario for skipping early stopping.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Validation loss against number of trees. Random Forest falls and then stays flat; more trees never hurt. Gradient boosting falls lower, then rises as it chases noise; early stopping stops at the lowest point after 50 rounds without improvement."><title>Validation loss against number of trees. Random Forest falls and then stays flat; more trees never hurt. Gradient boosting falls lower, then rises as it chases noise; early stopping stops at the lowest point after 50 rounds without improvement.</title><desc>More trees never hurt a Random Forest; boosting overfits after its best round, so early stopping cuts it there.</desc>
<defs><marker id="b0504in" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M54,214 H444" marker-end="url(#b0504in)"/>
<path class="ln" d="M54,214 V24" marker-end="url(#b0504in)"/>
<text class="s m" x="50" y="18">validation loss</text>
<path class="lo" d="M54,48.4 L58.8,60.9 L63.5,71.7 L68.2,81 L73,89 L77.8,95.9 L82.5,101.8 L87.2,106.9 L92,111.3 L96.8,115.1 L101.5,118.3 L106.2,121.1 L111,123.5 L115.8,125.6 L120.5,127.4 L125.2,128.9 L130,130.2 L134.8,131.4 L139.5,132.4 L144.2,133.2 L149,133.9 L153.8,134.5 L158.5,135.1 L163.2,135.5 L168,135.9 L172.8,136.3 L177.5,136.6 L182.2,136.8 L187,137.1 L191.8,137.2 L196.5,137.4 L201.2,137.5 L206,137.7 L210.8,137.8 L215.5,137.9 L220.2,137.9 L225,138 L229.8,138.1 L234.5,138.1 L239.2,138.1 L244,138.2 L248.7,138.2 L253.5,138.2 L258.2,138.3 L263,138.3 L267.8,138.3 L272.5,138.3 L277.2,138.3 L282,138.3 L286.8,138.3 L291.5,138.4 L296.2,138.4 L301,138.4 L305.8,138.4 L310.5,138.4 L315.2,138.4 L320,138.4 L324.8,138.4 L329.5,138.4 L334.2,138.4 L339,138.4 L343.8,138.4 L348.5,138.4 L353.2,138.4 L358,138.4 L362.8,138.4 L367.5,138.4 L372.2,138.4 L377,138.4 L381.8,138.4 L386.5,138.4 L391.2,138.4 L396,138.4 L400.8,138.4 L405.5,138.4 L410.2,138.4 L415,138.4 L419.8,138.4 L424.5,138.4 L429.2,138.4 L434,138.4"/>
<path class="la" d="M54,48.4 L58.8,61.2 L63.5,72.7 L68.2,82.9 L73,92.1 L77.8,100.3 L82.5,107.6 L87.2,114.1 L92,120 L96.8,125.2 L101.5,129.8 L106.2,134 L111,137.7 L115.8,141.1 L120.5,144 L125.2,146.7 L130,149.1 L134.8,151.2 L139.5,153.1 L144.2,154.8 L149,156.3 L153.8,157.6 L158.5,158.8 L163.2,159.9 L168,160.9 L172.8,161.8 L177.5,162.5 L182.2,163.2 L187,163.8 L191.8,164.3 L196.5,164.7 L201.2,165 L206,165.2 L210.8,165.2 L215.5,165.2 L220.2,165 L225,164.7 L229.8,164.4 L234.5,163.9 L239.2,163.4 L244,162.8 L248.7,162.1 L253.5,161.3 L258.2,160.5 L263,159.5 L267.8,158.5 L272.5,157.4 L277.2,156.2 L282,155 L286.8,153.6 L291.5,152.2 L296.2,150.8 L301,149.2 L305.8,147.6 L310.5,145.9 L315.2,144.1 L320,142.3 L324.8,140.4 L329.5,138.4 L334.2,136.4 L339,134.3 L343.8,132.1 L348.5,129.9 L353.2,127.6 L358,125.2 L362.8,122.7 L367.5,120.2 L372.2,117.6 L377,114.9 L381.8,112.2 L386.5,109.4 L391.2,106.6 L396,103.6 L400.8,100.6 L405.5,97.6 L410.2,94.4 L415,91.2 L419.8,87.9 L424.5,84.6 L429.2,81.2 L434,77.7"/>
<line class="ln dash" x1="210.6" y1="214" x2="210.6" y2="165.2"/>
<circle class="fa" cx="210.6" cy="165.2" r="4"/>
<text class="s" x="204.6" y="206" text-anchor="end">best round</text>
<text class="s ok" x="434" y="156.4" text-anchor="end">forest: flat</text>
<text class="s ac" x="418.8" y="80.6" text-anchor="end">boosting: overfits</text>
<rect class="bxw" x="210.6" y="34.0" width="45.6" height="180" rx="0"/>
<text class="s wa" x="233.4" y="59.2" text-anchor="middle">wait</text>
<text class="s wa" x="233.4" y="75.2" text-anchor="middle">50</text>
<text class="s m" x="244" y="238" text-anchor="middle">number of trees (rounds)</text>
<text class="s" x="244" y="260" text-anchor="middle">Stop if no gain for 50 rounds, keep the best.</text>
</svg>
<figcaption>More trees never hurt a Random Forest; boosting overfits after its best round, so early stopping cuts it there.</figcaption>
</figure>

## XGBoost: Gradient Boosting, Production-Grade

XGBoost — Extreme Gradient Boosting — came out in 2014 from Tianqi Chen and changed landscape. Not fundamentally different algorithm. Gradient boosting engineered for speed, scale, and regularization — things that matter when moving from Jupyter notebook to production system serving millions of predictions per day.

What makes XGBoost special is not one feature, but many features done right together. Loss function includes L1 and L2 regularization on leaf weights, built directly into objective — tree grows *aware* of its own complexity cost, not as afterthought. It handles missing values natively: during training, it learns which direction (left or right child) to send missing values at each split. No imputation needed. It supports column subsampling — like Random Forest feature subsampling — to decorrelate boosting rounds. And it is fast: histogram-based splitting, GPU support via `tree_method="gpu_hist"`, and distributed training across clusters.

### Key Hyperparameters

| **Parameter** | **Typical range** | **What it does** |
|---|---|---|
| `learning_rate` (eta) | 0.01 – 0.1 | Shrinkage per tree. Lower = better generalization, more trees needed. |
| `n_estimators` | 100 – 10,000 | Number of boosting rounds. Use early stopping, don't guess. |
| `max_depth` | 3 – 8 | Tree depth. Shallower = more regularization. 6 is a solid default. |
| `subsample` | 0.6 – 0.9 | Row subsampling per tree. Injects randomness, reduces overfitting. |
| `colsample_bytree` | 0.6 – 0.9 | Feature subsampling per tree. Decorrelates boosting rounds. |
| `min_child_weight` | 1 – 10 | Minimum sum of instance weight in a child. Higher = more conservative. |
| `reg_alpha` (α) | 0 – 10 | L1 regularization on leaf weights. Encourages sparsity. |
| `reg_lambda` (λ) | 1 – 10 | L2 regularization on leaf weights. XGBoost regularizes by default (λ=1). |

### Early Stopping — The Pattern

```python
import xgboost as xgb

model = xgb.XGBClassifier(
    n_estimators=10000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=50,
    eval_metric="logloss",
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=100,
)

print(f"Best iteration: {model.best_iteration}")
print(f"Best score: {model.best_score:.4f}")
```

Set `n_estimators` absurdly high and let early stopping find right number. That is pattern. Learning rate and early stopping work as team: learning rate controls step size, early stopping controls step count.

## LightGBM: The Speed King

LightGBM, released by Microsoft in 2017, took core gradient boosting ideas and made two architectural choices that changed speed-accuracy trade-off dramatically. On large datasets, it is 5–10× faster than XGBoost while matching or beating accuracy. It became default gradient boosting library for many production teams and Kaggle competitors.

**Leaf-wise tree growth** is first difference, and biggest one. XGBoost grows trees level by level: all nodes at depth 1, then all at depth 2, and so on. Every level is complete before deeper growth. LightGBM grows *leaf-wise*: at each step, it finds single leaf with highest potential loss reduction and splits that one, regardless of depth. Result: deeper, asymmetric trees that converge faster — model spends splits where they matter most instead of wasting splits on nodes that barely improve loss.

```text
# Level-wise (XGBoost):          Leaf-wise (LightGBM):
#       [root]                          [root]
#      /      \                        /      \
#    [A]      [B]                    [A]      [B]
#   /  \     /  \                   /  \
# [C]  [D] [E]  [F]              [C]  [D]
#                                 /  \
#                               [G]  [H]
```

Trade-off: leaf-wise trees overfit more easily on small datasets because they create deeper, more complex structures. Primary control knob is `num_leaves` — leaf-wise tree with `num_leaves=31` is roughly equivalent in complexity to level-wise tree with `max_depth=5` (since 2⁵ = 32).

**GOSS — Gradient-based One-Side Sampling** — is second innovation. Not all training examples are equally informative. Examples where model is badly wrong (large gradients) carry much more information than examples it already predicts well (small gradients). GOSS keeps all large-gradient examples and randomly subsamples small-gradient ones, adjusting weights to keep estimate unbiased. Result: train on fewer examples per round without losing meaningful information. Like relay team of appraisers spending most correction effort on houses they missed most, while only spot-checking houses already close.

**Native categorical feature support** completes picture. Instead of one-hot encoding — which creates sparse, high-dimensional split candidates — LightGBM splits on categorical features directly using optimal partition algorithm. Pass categorical columns. Skip encoding step.

```python
import lightgbm as lgb

cat_features = ["city", "device_type", "browser"]
train_data = lgb.Dataset(X_train, label=y_train,
                         categorical_feature=cat_features)
```

### Key Parameters (Where They Differ from XGBoost)

| **LightGBM param** | **XGBoost equivalent** | **Notes** |
|---|---|---|
| `num_leaves` | `max_depth` | Controls complexity. **This is the primary LightGBM knob.** |
| `min_data_in_leaf` | `min_child_weight` | Minimum samples per leaf. Increase to fight overfitting (default 20). |
| `feature_fraction` | `colsample_bytree` | Same idea, different name. |
| `bagging_fraction` | `subsample` | Same idea. Set `bagging_freq=1` to enable. |
| `lambda_l1`, `lambda_l2` | `reg_alpha`, `reg_lambda` | Same regularization, different names. |

## CatBoost: The Categorical Specialist

CatBoost, released by Yandex in 2017, was built for datasets heavy in categorical features — recommendation systems, ad click prediction, anything with city names, device types, user segments, or other non-numeric attributes that traditional gradient boosting struggles with.

CatBoost's first innovation is **ordered target encoding**. When encoding categorical feature (turning "San Francisco" into number model can use), naive approach replaces each category with average target value for that category. Problem: target leakage. Each example's encoding includes information from its own label — exactly what you are trying to predict. This causes subtle, hard-to-detect overfitting. CatBoost fixes it by encoding each example using target values from *only preceding examples* in random permutation. Encoding for example i never peeks at example i's label. Target leakage is eliminated by construction.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Five rows in a random order with city and target. The encoding of row 4, city SF, uses only earlier SF rows 1 and 3, whose targets are 1 and 0, so 0.5. Naive encoding would use all SF rows including row 4 itself, 0.67, leaking its own label."><title>Five rows in a random order with city and target. The encoding of row 4, city SF, uses only earlier SF rows 1 and 3, whose targets are 1 and 0, so 0.5. Naive encoding would use all SF rows including row 4 itself, 0.67, leaking its own label.</title><desc>Each row is encoded from earlier rows only, so its own label never leaks into its feature.</desc>
<defs><marker id="b0504ka" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="40" y="26" text-anchor="middle">row</text>
<text class="s m" x="110" y="26" text-anchor="middle">city</text>
<text class="s m" x="180" y="26" text-anchor="middle">target</text>
<text class="s m" x="290" y="26" text-anchor="middle">encoding</text>
<rect class="bx" x="16" y="36" width="330" height="30" rx="3"/>
<text class="s" x="40" y="56" text-anchor="middle">1</text>
<text class="s" x="110" y="56" text-anchor="middle">SF</text>
<text class="s" x="180" y="56" text-anchor="middle">1</text>
<text class="s" x="290" y="56" text-anchor="middle">prior</text>
<rect class="bx" x="16" y="72" width="330" height="30" rx="3"/>
<text class="s" x="40" y="92" text-anchor="middle">2</text>
<text class="s" x="110" y="92" text-anchor="middle">NY</text>
<text class="s" x="180" y="92" text-anchor="middle">0</text>
<text class="s" x="290" y="92" text-anchor="middle">prior</text>
<rect class="bx" x="16" y="108" width="330" height="30" rx="3"/>
<text class="s" x="40" y="128" text-anchor="middle">3</text>
<text class="s" x="110" y="128" text-anchor="middle">SF</text>
<text class="s" x="180" y="128" text-anchor="middle">0</text>
<text class="s" x="290" y="128" text-anchor="middle">1.0</text>
<rect class="bxa" x="16" y="144" width="330" height="30" rx="3"/>
<text class="s" x="40" y="164" text-anchor="middle">4</text>
<text class="s" x="110" y="164" text-anchor="middle">SF</text>
<text class="s" x="180" y="164" text-anchor="middle">1</text>
<text class="s ok" x="290" y="164" text-anchor="middle">0.5</text>
<rect class="bx" x="16" y="180" width="330" height="30" rx="3"/>
<text class="s" x="40" y="200" text-anchor="middle">5</text>
<text class="s" x="110" y="200" text-anchor="middle">NY</text>
<text class="s" x="180" y="200" text-anchor="middle">1</text>
<text class="s" x="290" y="200" text-anchor="middle">0.0</text>
<path class="la" d="M346,51 C380,51 380,159 350,159" marker-end="url(#b0504ka)"/>
<path class="la" d="M346,123 C380,123 380,159 350,159" marker-end="url(#b0504ka)"/>
<text class="s ac" x="388" y="96">earlier SF</text>
<text class="s ac" x="388" y="112">rows 1, 3</text>
<text class="s" x="16" y="232">Row 4 gets mean(1, 0) = 0.5 from rows above it.</text>
<text class="s wa" x="16" y="252">Naive: mean of all SF = 0.67, includes its own 1.</text>
<text class="s m" x="16" y="272">Down the column: time order inside one permutation.</text>
<text class="s m" x="16" y="292">CatBoost also mixes in a prior value.</text>
</svg>
<figcaption>Each row is encoded from earlier rows only, so its own label never leaks into its feature.</figcaption>
</figure>

Second innovation is **ordered boosting**. In regular gradient boosting, subtle bias appears: residuals used to train tree m were computed on same data used to train trees 1 through m−1. Model has already seen these examples, so residuals are optimistically small — smaller than on fresh data. CatBoost computes residuals using different data subsets, reducing this "prediction shift." Training costs more, but models generalize better, especially on smaller datasets.

CatBoost also builds **symmetric trees** by default — every split at same depth uses same feature and threshold. Sounds restrictive, but produces trees that are extremely fast for inference (every leaf at same depth, highly cache-friendly) and acts as strong regularizer.

General pattern: if dataset has many high-cardinality categorical features, or you do not have time for extensive hyperparameter tuning, CatBoost defaults are remarkably good. Downside is training speed — CatBoost is slowest of three libraries, especially on large, numerically dominated datasets.

## The Three-Way Comparison

| **Dimension** | **XGBoost** | **LightGBM** | **CatBoost** |
|---|---|---|---|
| **Training speed** | Medium | **Fastest** | Slowest |
| **Tree growth** | Level-wise | Leaf-wise | Symmetric |
| **Categorical handling** | Requires encoding | Native (good) | **Native (best)** |
| **Missing values** | **Learns direction** | **Native** | **Native** |
| **Default quality** | Needs tuning | Needs tuning | **Best out of the box** |
| **Overfitting risk** | Medium | Higher on small data | Lower (ordered boosting) |
| **GPU support** | Yes (`gpu_hist`) | Yes | Yes (`task_type="GPU"`) |
| **Community** | **Largest** | Large | Smaller |
| **Inference speed** | Medium | **Fastest** | Medium |

In practice, all three perform within 1–2% of each other on most problems. Choice usually comes down to: speed and scale → LightGBM. Heavy categorical features → CatBoost. Largest ecosystem and documentation → XGBoost. You will not go wrong with any. If starting from scratch on new project, LightGBM is strong default.

2024 benchmarks on 10 million rows tell speed story clearly: LightGBM finishes in about 20 seconds on CPU, XGBoost takes about 40, CatBoost about 70. On GPU, XGBoost edges ahead. Accuracy differences are smaller than noise in most real-world feature-engineering cycles.

## Stacking: When One Ensemble Isn't Enough

We built ensembles of trees. Stacking asks: what if we build ensemble of *different kinds of ensembles*? Take predictions from Random Forest, LightGBM, XGBoost, maybe logistic regression. Feed those predictions as input features to new model — **meta-learner** — which learns which base model to trust in which situations.

Meta-learner might learn Random Forest is most reliable for high-value houses, LightGBM works better for entry-level homes, and logistic regression provides useful "sanity check" signal. Meta-learner weights and combines these signals to produce final prediction.

Critical detail makes or breaks stacking: base-model predictions must come from **out-of-fold predictions**. Split training data into, say, 5 folds. For each fold, train each base model on other 4 folds and predict held-out fold. This gives base-model predictions for every training example that respective model never saw during training. Skip this step, and meta-learner learns to trust whichever base model overfits most.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Five folds. In each of five rounds a base model trains on four folds and predicts the one held-out fold. Stacking the held-out predictions gives one out-of-fold prediction for every training row, which feeds the meta-learner."><title>Five folds. In each of five rounds a base model trains on four folds and predicts the one held-out fold. Stacking the held-out predictions gives one out-of-fold prediction for every training row, which feeds the meta-learner.</title><desc>Every training row gets a prediction from a model that never saw it; those out-of-fold predictions train the meta-learner.</desc>
<defs><marker id="b0504la" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="210" y="24" text-anchor="middle">folds of the training data</text>
<text class="s" x="70" y="60" text-anchor="end">round 1</text>
<rect class="bxa" x="82" y="40" width="48" height="30" rx="3"/>
<text class="s ac" x="106" y="60" text-anchor="middle">pred</text>
<rect class="bx" x="134" y="40" width="48" height="30" rx="3"/>
<text class="s m" x="158" y="60" text-anchor="middle">train</text>
<rect class="bx" x="186" y="40" width="48" height="30" rx="3"/>
<text class="s m" x="210" y="60" text-anchor="middle">train</text>
<rect class="bx" x="238" y="40" width="48" height="30" rx="3"/>
<text class="s m" x="262" y="60" text-anchor="middle">train</text>
<rect class="bx" x="290" y="40" width="48" height="30" rx="3"/>
<text class="s m" x="314" y="60" text-anchor="middle">train</text>
<text class="s" x="70" y="96" text-anchor="end">round 2</text>
<rect class="bx" x="82" y="76" width="48" height="30" rx="3"/>
<text class="s m" x="106" y="96" text-anchor="middle">train</text>
<rect class="bxa" x="134" y="76" width="48" height="30" rx="3"/>
<text class="s ac" x="158" y="96" text-anchor="middle">pred</text>
<rect class="bx" x="186" y="76" width="48" height="30" rx="3"/>
<text class="s m" x="210" y="96" text-anchor="middle">train</text>
<rect class="bx" x="238" y="76" width="48" height="30" rx="3"/>
<text class="s m" x="262" y="96" text-anchor="middle">train</text>
<rect class="bx" x="290" y="76" width="48" height="30" rx="3"/>
<text class="s m" x="314" y="96" text-anchor="middle">train</text>
<text class="s" x="70" y="132" text-anchor="end">round 3</text>
<rect class="bx" x="82" y="112" width="48" height="30" rx="3"/>
<text class="s m" x="106" y="132" text-anchor="middle">train</text>
<rect class="bx" x="134" y="112" width="48" height="30" rx="3"/>
<text class="s m" x="158" y="132" text-anchor="middle">train</text>
<rect class="bxa" x="186" y="112" width="48" height="30" rx="3"/>
<text class="s ac" x="210" y="132" text-anchor="middle">pred</text>
<rect class="bx" x="238" y="112" width="48" height="30" rx="3"/>
<text class="s m" x="262" y="132" text-anchor="middle">train</text>
<rect class="bx" x="290" y="112" width="48" height="30" rx="3"/>
<text class="s m" x="314" y="132" text-anchor="middle">train</text>
<text class="s" x="70" y="168" text-anchor="end">round 4</text>
<rect class="bx" x="82" y="148" width="48" height="30" rx="3"/>
<text class="s m" x="106" y="168" text-anchor="middle">train</text>
<rect class="bx" x="134" y="148" width="48" height="30" rx="3"/>
<text class="s m" x="158" y="168" text-anchor="middle">train</text>
<rect class="bx" x="186" y="148" width="48" height="30" rx="3"/>
<text class="s m" x="210" y="168" text-anchor="middle">train</text>
<rect class="bxa" x="238" y="148" width="48" height="30" rx="3"/>
<text class="s ac" x="262" y="168" text-anchor="middle">pred</text>
<rect class="bx" x="290" y="148" width="48" height="30" rx="3"/>
<text class="s m" x="314" y="168" text-anchor="middle">train</text>
<text class="s" x="70" y="204" text-anchor="end">round 5</text>
<rect class="bx" x="82" y="184" width="48" height="30" rx="3"/>
<text class="s m" x="106" y="204" text-anchor="middle">train</text>
<rect class="bx" x="134" y="184" width="48" height="30" rx="3"/>
<text class="s m" x="158" y="204" text-anchor="middle">train</text>
<rect class="bx" x="186" y="184" width="48" height="30" rx="3"/>
<text class="s m" x="210" y="204" text-anchor="middle">train</text>
<rect class="bx" x="238" y="184" width="48" height="30" rx="3"/>
<text class="s m" x="262" y="204" text-anchor="middle">train</text>
<rect class="bxa" x="290" y="184" width="48" height="30" rx="3"/>
<text class="s ac" x="314" y="204" text-anchor="middle">pred</text>
<path class="la" d="M346,128 H368" marker-end="url(#b0504la)"/>
<rect class="bxa" x="372" y="96" width="96" height="64" rx="5"/>
<text class="s" x="420" y="124.2" text-anchor="middle">OOF preds</text>
<text class="s m" x="420" y="140.2" text-anchor="middle">one per row</text>
<path class="la" d="M420,160 V200" marker-end="url(#b0504la)"/>
<rect class="bxo" x="370" y="202" width="100" height="40" rx="5"/>
<text class="s" x="420" y="226.2" text-anchor="middle">meta-learner</text>
<text class="s m" x="20" y="262">Repeat for each base model (RF, LightGBM, XGBoost).</text>
<text class="s wa" x="20" y="282">Without this, the meta-learner trusts the overfitter.</text>
</svg>
<figcaption>Every training row gets a prediction from a model that never saw it; those out-of-fold predictions train the meta-learner.</figcaption>
</figure>

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

stack = StackingClassifier(
    estimators=[
        ("rf", RandomForestClassifier(n_estimators=300)),
        ("lgb", LGBMClassifier(n_estimators=500, learning_rate=0.05)),
        ("xgb", XGBClassifier(n_estimators=500, learning_rate=0.05)),
    ],
    final_estimator=LogisticRegression(),
    cv=5,
)
stack.fit(X_train, y_train)
```

Stacking typically squeezes out extra 0.5–1% accuracy on top of best single model. In Kaggle competitions, where 0.001 AUC can separate first place from tenth, that gain matters. In production? Almost never. You triple model complexity, inference latency, and maintenance burden for marginal gain that often disappears under distribution shift. Know stacking exists. Understand how it works. Save it for competitions.

## Ensembles in Production

Ensembles in notebook and ensembles in production are different beasts. Few things that bit me and will probably bite you:

**Model size.** LightGBM model with 5,000 trees and 255 leaves each can serialize to 100+ MB. If deploying to mobile devices or needing fast cold starts in serverless functions, this matters. Fix: reduce `n_estimators` and increase `learning_rate` proportionally. You trade tiny bit of accuracy for much smaller model. Alternative: export to ONNX for optimized runtimes that compress tree representation.

**Prediction latency.** Each prediction must traverse every tree and aggregate results. That is N sequential memory lookups, and trees are not SIMD-friendly. For real-time serving at thousands of queries per second, LightGBM has fastest prediction path of three. CatBoost's symmetric trees also predict fast because every path has same depth — cache-friendly.

**Feature engineering still matters.** GBMs can learn feature interactions — tree splits capture them naturally. Tree that splits on square footage and then bedrooms has learned interaction between two features. But explicit feature engineering still helps. Feature like `price_per_sqft = price / sqft` is one split for model to discover, but zero effort for you to create. Hand-crafted features reduce number of trees needed and improve generalization. Practitioners who win Kaggle competitions consistently report feature engineering outweighs model tuning by wide margin.

**Why tree ensembles still beat neural networks on tabular data.** Deep learning has not taken over tabular ML the way it took over vision and NLP. Tree ensembles have natural inductive biases for tabular data — axis-aligned splits match logical structure of features like "age > 50 AND income < 30k." They handle categorical features and missing values natively. They are sample-efficient (most tabular datasets have thousands to tens of thousands of rows, not millions). Tabular deep learning architectures like TabNet and FT-Transformer exist, but across benchmark after benchmark, well-tuned GBM matches or beats them. High-level explanation points to inductive bias, but exact reason tree ensembles keep this stubborn advantage is still not completely certain.

## The Pattern Everyone Uses

This is template. Competitive ML practitioners reach for it on nearly every tabular problem. It gives per-fold scores (check stability), out-of-fold predictions (for stacking or calibration), automatic early stopping (avoid overfitting), and reliable test-performance estimate.

```python
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

params = {
    "objective": "binary",
    "metric": "auc",
    "verbosity": -1,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "min_data_in_leaf": 20,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
}

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X_train))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
    X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx]

    train_set = lgb.Dataset(X_tr, label=y_tr)
    val_set = lgb.Dataset(X_va, label=y_va)

    model = lgb.train(
        params,
        train_set,
        num_boost_round=10000,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(200)],
    )

    oof_preds[val_idx] = model.predict(X_va)
    print(f"Fold {fold}: AUC = {roc_auc_score(y_va, oof_preds[val_idx]):.4f}"
          f" | Best iter: {model.best_iteration}")

print(f"\nOverall OOF AUC: {roc_auc_score(y_train, oof_preds):.4f}")
```

Parameters above are sensible defaults. Learning rate is small enough for good generalization. `num_leaves=31` gives moderate tree complexity. Feature and row subsampling add diversity. L1 and L2 regularization keep leaf weights in check. Early stopping does heavy lifting on tree count. Start here. Tune from here.

## Recall
1. Var(average) = ρ·σ² + (1−ρ)·σ²/B. What does averaging achieve when ρ = 1, and when ρ = 0?
2. Why does a bootstrap sample contain about 63.2% of the unique original examples?
3. Why does Random Forest consider only a random subset of features at each split?
4. Why is early stopping essential for gradient boosting but not for Random Forest?
5. How does LightGBM grow trees differently from XGBoost, and what is its main complexity knob?
6. Why must stacking use out-of-fold predictions?

<details><summary>Answers</summary>

1. With ρ = 1 (all models make the same errors) averaging does nothing. With ρ = 0 variance shrinks by a factor of B.
2. The chance an example is skipped in all N draws is (1 − 1/N)^N, which approaches 1/e ≈ 0.368. So about 1 − 1/e ≈ 0.632 gets in.
3. To decorrelate the trees. Without it, one strong feature (like square footage) makes every tree similar, and correlated predictions do not cancel errors well.
4. In Random Forest, adding trees only averages more independent models. In gradient boosting, each new tree chases remaining errors, so after enough rounds it memorizes noise and validation performance degrades.
5. XGBoost grows level-wise (complete each depth). LightGBM grows leaf-wise (split the single leaf with the highest loss reduction). The main knob is `num_leaves`.
6. Otherwise the meta-learner sees predictions on data the base models trained on, and it learns to trust whichever base model overfits most.

</details>

## Related on BackpropBytes
- [169 — Our Running Example — Predicting House Prices](../topics/169-our-running-example-predicting-house-prices.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [155 — Categorical, string columns, memory profiling](../topics/155-categorical-string-columns-memory-profiling.html)
- [153 — Missing Data — The Kind That Looks Like Data](../topics/153-missing-data-the-kind-that-looks-like-data.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
