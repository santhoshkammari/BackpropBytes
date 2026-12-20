# Fairness

Fairness in machine learning is the study of when an automated decision treats people
justly, how to say that precisely, and what has to be traded to get it. A model is not
fair or unfair in the abstract: fairness is a property of a **decision procedure in a
context**, judged against a notion of justice. That is why the field has many definitions
that cannot all hold at once.

Three quantities are used throughout:

- `A` - a protected or sensitive attribute (sex, race, age, disability, ...).
- `Y` - the true outcome we care about (repaid loan, recidivism, disease).
- `R` (or `Yhat`) - the model's prediction, score or decision.

Everything below is about the joint distribution of `(A, Y, R)`, and about who gets to
choose which part of it should be equal.

## 1. Fairness protection

"Protection" works at two levels: the law that constrains decisions, and the engineering
that keeps a system inside those constraints over its lifetime.

### Legal protection

Two ideas run through anti-discrimination law:

- **Disparate treatment** - a decision uses the protected attribute (or a proxy for it)
  and treats people differently because of it. Intent matters.
- **Disparate impact** - a neutral rule has a disproportionately adverse effect on a
  protected group. Intent does not matter; the effect and its justification do.

Anchors that matter for ML:

- **Title VII, Civil Rights Act (1964)** - employment discrimination by race, color,
  religion, sex, national origin.
- **Griggs v. Duke Power Co., 401 U.S. 424 (1971)** - the Court held that a high-school
  diploma requirement and IQ tests were illegal because they excluded Black applicants
  at a much higher rate and were not shown to be related to job performance. This is the
  origin of disparate impact and of the "business necessity" defence.
- **Equal Credit Opportunity Act (ECOA), 15 U.S.C. §1691 (1974)** and its **Regulation B,
  12 CFR Part 1002** - creditors may not discriminate on race, color, religion, national
  origin, sex, marital status, age, or receipt of public assistance. Credit-scoring models
  live under this law.
- **EEOC Uniform Guidelines on Employee Selection Procedures, 29 CFR Part 1607 (1978)** -
  codified the **four-fifths (80%) rule**: a selection rate for a group below 80% of the
  highest group's rate is evidence of adverse impact.

In the EU, the **GDPR** restricts processing of special categories (Art. 9), and **Art. 22**
restricts solely automated decisions with legal or similarly significant effects. The
**EU AI Act (Regulation (EU) 2024/1689)** adds a risk-based regime: some practices are
prohibited, and high-risk systems must examine and mitigate bias in their data
(Article 10), keep humans in the loop (Article 14), and meet accuracy and robustness
requirements (Article 15). Article 4a (as amended) creates a route for processing
special-category data when bias detection and correction strictly require it.

Two lessons for ML teams:

1. The legal test is often **effects-based**, so a model that never sees `A` can still
   be illegal. Removing the attribute does not remove its proxies (zip code, name,
   language, device, ...).
2. The "business necessity" defence means the question is not only *is the gap large?*
   but *is this feature and this accuracy actually needed for the job?*

### Engineering protection

Keeping a system fair after deployment is an ongoing process, not a metric at training
time:

- **Documentation**: datasheets for datasets, model cards for models - intended use,
  training data, evaluation slices, known limits.
- **Audits**: internal or third-party, ideally with access to the model, the data and
  the decision context.
- **Impact assessments**: a DPIA for personal data under GDPR, a fundamental-rights
  impact assessment for high-risk AI in the EU.
- **Human oversight and contestability**: a person can review, and a person can appeal.
- **Monitoring**: group metrics on live traffic, drift detection, complaint analysis.
- **Robustness**: fairness should not vanish under distribution shift or a small
  adversarial change to inputs (fairness can be "poisoned" during training or evaded at
  inference).

The rest of this note is about the technical notions those processes check.

## 2. Anti-discrimination law and philosophical foundations

The technical definitions encode older arguments about equality.

**Aristotle** gave the minimal principle: treat like cases alike, and unlike cases
proportionally to their difference. It is empty until you say which differences count.

**Formal equality** asks for the same rule for everyone. **Substantive equality** asks
whether the rule produces a just distribution, given unequal starting points. The
US debate between **anti-classification** (do not use the protected trait) and
**anti-subordination** (do not reproduce group hierarchy) is the legal version of that split.

Modern political philosophy supplies different answers to "equality of what?":

- **Rawls** (*A Theory of Justice*, 1971): choose principles behind a veil of ignorance.
  Two principles: equal basic liberties, and inequalities allowed only if positions are
  open to all and the inequality benefits the least advantaged (the difference principle).
- **Sen** ("Equality of What?", 1979; *Development as Freedom*, 1999): compare people on
  capabilities - what they are actually able to do - not on resources or utility.
- **Crenshaw** ("Demarginalizing the Intersection of Race and Sex", 1989): discrimination
  is experienced at the intersection of identities. Single-axis analysis (race-only or
  sex-only) hides Black women's experience. This is the theoretical root of
  intersectional fairness metrics.
- **Young** (*Justice and the Politics of Difference*, 1990) and **Anderson**
  ("What is the Point of Equality?", 1999): oppression and relational equality, not only
  the distribution of goods.

For ML this means:

- A metric is a **normative choice**, not a discovery. Demographic parity and equalized
  odds correspond to different theories of what should be equal.
- **Intersectionality** is a practical warning: a model can pass a race check and a sex
  check and still fail Black women, because the worst errors live in the intersection.
- **Structural bias** enters through labels, features and the decision itself, so
  technical fixes cannot settle what the right decision is.

## 3. Fairness criteria conflicts

Most group criteria fall into three families (the taxonomy of Friedler, Scheidegger and
Venkatasubramanian, 2016):

| Family | Condition | Names |
|---|---|---|
| **Independence** | `R ⟂ A` | demographic parity, statistical parity |
| **Separation** | `R ⟂ A \| Y` | equalized odds, equal opportunity |
| **Sufficiency** | `Y ⟂ A \| R` | calibration, predictive parity |

Independence ignores `Y`; separation conditions on `Y`; sufficiency conditions on `R`.
They can disagree, and with unequal base rates they must.

### The impossibility results

- **Kleinberg, Mullainathan and Raghavan (2016)** - if the score is *calibrated* (same
  score means same probability of `Y` in every group) and *balanced* for the positive and
  negative classes (equal average score among true positives and among true negatives),
  then the base rates must be equal (or the score must be perfect/constant).
- **Chouldechova (2017)** - predictive parity (equal PPV) plus equal false positive
  and false negative rates can only all hold if prevalence is equal, or the classifier is
  perfect.

The intuition is simple. Suppose group A has a higher base rate of `Y = 1`. A score can
be equally accurate in both groups (same TPR and FPR) yet, among those it flags, the
low-prevalence group will contain more false positives - so its PPV is lower. Conversely,
a calibrated score that gives both groups the same PPV cannot have both the same FPR and
the same FNR.

So "the model is biased" is not a well-defined complaint. The useful questions are:

1. Which decision is being made, and which error is worse (denying a loan vs denying bail)?
2. Which parity does that error structure imply?
3. Which groups and intersections are measured?
4. What is the base rate, and is it itself a product of past injustice?

A further trap: optimizing one coarse metric can hide harm in subgroups. **Subgroup
fairness** (Kearns et al., 2018) treats every intersection of protected attributes as a
group, which is harder but closer to Crenshaw's point.

## 4. Demographic parity

**Definition.** `P(R = 1 | A = 0) = P(R = 1 | A = 1)`, equivalently `R ⟂ A`. The positive
rate is equal across groups. For a score, the most common summary is the
**disparate impact ratio**:

```
DI = P(R = 1 | A = minority) / P(R = 1 | A = majority)
```

and the four-fifths rule flags `DI < 0.8`.

**When it makes sense.**
- The outcome is a scarce opportunity (interview offers, outreach) and `Y` is not
  observed, or is itself produced by a biased process.
- You want a simple, auditable, legally recognizable check.
- Representation matters in itself (who appears in the top results, who is selected).

**Problems.**
- It ignores qualification and need. If base rates differ, forcing equal selection
  rates necessarily misallocates in one direction.
- It can be satisfied by a random or constant classifier, so it must be paired with an
  accuracy or utility requirement.
- A model that does not see `A` can still satisfy or violate it through proxies.
  "Fairness through unawareness" is not a strategy.
- It says nothing about *which* individuals are selected.

**Variants.** **Conditional statistical parity** conditions on legitimate features `L`:
`R ⟂ A | L` (e.g., equal acceptance among equally qualified candidates). The hard part is
deciding which features are legitimate, and proxies creep back in.

**Optimization view.** For a scored model, demographic parity is a constraint on the
marginal acceptance rate per group. The best classifier under the constraint uses a
group-specific threshold: accept group `a` when `p_a(x)` exceeds `t_a`, with `t_a` chosen so
the rates match. That is why DP often costs accuracy: it moves thresholds for reasons
unrelated to the individual's evidence.

## 5. Equalized odds

**Definition.** `R ⟂ A | Y`, i.e.

```
P(R = 1 | A = 0, Y = y) = P(R = 1 | A = 1, Y = y)   for y in {0, 1}
```

That is equal **true positive rate** and equal **false positive rate**. **Equal
opportunity** is the weaker version for `y = 1` only: equal TPR among people who actually
qualify.

**Hardt, Price and Srebro (2016)** showed the practical route. Any predictor is a
randomization over the four cells of `(R, Y)` per group; you can post-process a score by
choosing group-specific thresholds or randomizing at the threshold, and find the optimal
trade-off with a linear program. The result is a randomized classifier.

**When it makes sense.**
- Errors matter, and a false positive is worse (or better) than a false negative.
- `Y` is measured reliably enough to trust.
- The legal context is about equal error rates across groups.

**Problems.**
- It needs `Y`. In criminal justice, `Y` is often "was arrested again", not "did wrong
  again", and arrests are themselves biased. Equalizing on a biased label can entrench
  bias.
- It conflicts with calibration when base rates differ (Section 3).
- A constant predictor satisfies it trivially (always positive gives TPR = FPR = 1 in both
  groups), so accuracy constraints are mandatory.
- It only covers the groups you list; intersections may still be unequal.
- The optimal solution may randomize, which is hard to explain to a loan applicant.

**Equalized odds vs equal opportunity.** Equal opportunity is easier to defend when
the benefit is access (you want equal chances for the qualified) and a false positive is
not the main harm. Equalized odds is easier to defend when both errors carry harm.

## 6. Individual fairness

**Dwork, Hardt, Pitassi, Reingold and Zemel (2012)** start from a different intuition:
similar people should get similar decisions.

- Choose a task-specific metric `d(x, x')` on individuals.
- A map `f` is fair if it is **Lipschitz**:

```
D(f(x), f(x')) ≤ L · d(x, x')
```

for a suitable distance `D` on outputs.

This is **fairness through awareness**: use the protected attribute (and everything else)
to know who is similar, rather than pretending not to see it.

**Strengths.**
- It can catch discrimination that does not line up with a protected group - a rule that
  penalizes one neighborhood, one language, or one family structure.
- Groups are not the unit of analysis; harm to an individual is.
- It makes the normative assumptions explicit: the metric is where your theory of
  similarity lives.

**Weaknesses.**
- The metric is the whole problem. Who decides that two people are similar? Metric
  learning from human judgments inherits those judgments' bias.
- A constant classifier is perfectly fair. You need a utility constraint.
- Pairwise comparisons do not scale to millions of people.
- It is hard to audit or certify: you cannot enumerate all pairs.

**Related individual notions.** **Counterfactual fairness** (Kusner et al., 2017) asks
whether the decision would be the same if only the protected attribute were
counterfactually changed, holding the causal mechanism fixed. It needs a causal graph,
which is itself an assumption. Both ideas agree on the key point: group parity is not
the same as justice to an individual.

## 7. Pre-processing mitigation

Change the data before training, so that a model trained on it is fairer. Model-agnostic:
the fix is reusable across algorithms.

- **Reweighing** (Kamiran and Calders, 2012): give each `(A, Y)` cell a weight inversely
  proportional to how over-represented it is. A classifier that minimizes weighted loss
  then has better parity without changing features.
- **Massaging / label flipping** (Kamiran and Calders): flip a few labels near the
  decision boundary to reduce the gap. **Sampling** (oversample/undersample) is the same
  idea on rows.
- **Fair representations** (Zemel et al., 2013): learn a latent code `Z` that
  reconstructs `X`, predicts `Y`, and is independent of `A`. The model trains on `Z`.
- **Disparate-impact repair** (Feldman et al., 2015): find the features that can be
  changed and apply a rank-preserving transformation so the decision score is no longer
  correlated with `A`, with minimal distortion. The paper also gives a way to *certify*
  disparate impact before repairing it.
- **Modified Naive Bayes** (Calders and Verwer, 2010): adjust the model's priors so that
  it cannot use the sensitive attribute to shift decisions.

**Strengths.** Model-agnostic; one cleaned dataset can serve many models; the data audit
that comes with it is valuable on its own; it can be applied when you cannot change the
training code.

**Weaknesses.**
- It usually targets demographic parity, with the problems listed above.
- It can destroy real signal and lower accuracy for everyone.
- It needs `A` at training time, which may be illegal or unavailable.
- It gives no guarantee for an arbitrary downstream model or use.
- Transformed data can be unrealistic, and "laundering" the data can hide rather than
  fix an unjust label.

## 8. In-processing fairness

Put the fairness constraint inside training: minimize loss subject to a parity
constraint (or add a penalty).

- **Prejudice remover** (Kamishima et al., 2012): add a regularizer that penalizes mutual
  information between `R` and `A`, on top of the usual loss.
- **Decision-boundary covariance** (Zafar et al., 2017): constrain the covariance between
  the signed distance to the boundary and `A`. The constraint is convex-ish and easy to
  add to logistic regression / SVMs. Variants target equal FPR/FNR ("disparate
  mistreatment").
- **Reductions** (Agarwal et al., 2018): reduce constrained classification to a sequence
  of weighted cost-sensitive classification problems, solved with an exponentiated
  gradient update. The output is a distribution over base predictors (a randomized
  classifier). It supports demographic parity, equalized odds, and accuracy constraints,
  with provable convergence and generalization bounds. This is the algorithm behind
  Fairlearn's `ExponentiatedGradient`.
- **Proxy constraints** (Cotter et al., 2019): many fairness metrics are non-differentiable
  (counts, rates). Optimize a differentiable proxy with a Lagrangian, keeping the real
  constraint as a check.
- **Adversarial debiasing** (Zhang et al., 2018): a predictor and an adversary that tries
  to guess `A` from `R`; train them against each other.

**Strengths.** Usually the best accuracy-fairness trade-off, because the model can use
all features while the constraint shapes the boundary. End-to-end and tunable.

**Weaknesses.**
- Model-specific and often unstable; the constraint may hold on train but drift on test.
- Needs `A` during training.
- Lagrangian methods need tuning, and the final operating point can be hard to explain.
- A randomized classifier is hard to deploy in a regulated decision.
- The constraint is only as good as the metric chosen.

**Post-processing** is the third family: leave the model alone and adjust its outputs
(Hardt et al.'s equalized-odds LP, group-specific thresholds, reject options). It is the
easiest to bolt on and the easiest to audit, but it can only work with the information
the score already carries.

## 9. Measuring and governing

A minimal evaluation sheet:

| Question | Metric |
|---|---|
| Equal selection rates? | demographic parity difference, disparate impact ratio |
| Equal errors for qualified people? | equal opportunity difference (TPR gap) |
| Equal errors overall? | equalized odds difference (max of TPR, FPR gaps) |
| Scores mean the same thing? | calibration error by group, PPV/NPV by group |
| Who is missed? | the same metrics on intersections (race x sex, age x disability) |

Practical cautions:

- Small groups give noisy estimates. Report confidence intervals, not point estimates.
- Testing dozens of slices invites false positives; correct for multiple comparisons or
  pre-register the slices.
- A metric can be gamed. If acceptance rate is the target, the model may select the
  easiest-to-approve people in each group. Pair parity metrics with outcome metrics and
  human review.
- The base rate may be the deepest problem. If `Y` is arrest, diagnosis or income, the
  label already encodes history. Fairness work on a biased label is at best damage
  control.

## 10. Case studies

**COMPAS (ProPublica, 2016).** A commercial recidivism risk score. ProPublica found that
Black defendants who did not reoffend were about twice as likely to be flagged high risk
as white defendants who did not reoffend (false positive rates around 45% vs 23%). The
vendor replied that the score was calibrated: among people with the same score, the
reoffense rate was similar. Both can be true at once. That is Section 3 in a courtroom:
equal FPR and equal PPV cannot both hold when base rates differ. The dispute is partly
about which error is unjust, and partly about using arrest as the label.

**Health-care algorithm (Obermeyer et al., Science, 2019).** A widely used algorithm
predicted health-care *cost* as a proxy for *need*. At the same risk score, Black patients
were considerably sicker than white patients - because less money had been spent on them
historically. Fixing the proxy (predicting need from health, not cost) would sharply
increase the share of Black patients receiving extra care. Fairness lesson: the label is a
design choice, and a "race-blind" model can be biased through its target.

**Gender Shades (Buolamwini and Gebru, 2018).** Three commercial gender classifiers
performed far worse on darker-skinned women, with error rates up to 34.7%, than on
lighter-skinned men, whose error was at most 0.8%. The benchmark datasets were 79.6%
(IJB-A) and 86.2% (Adience) lighter-skinned. This is an intersectional failure: separate
race and sex checks would have hidden it, and it comes from the data (who is in the
dataset) as much as the model.

## 11. A practical checklist

1. Write down the decision, the decision maker, and who bears each error.
2. Pick the parity notion from that, not from the library default.
3. Measure base rates and label quality first. If the label is a proxy, say so.
4. Report several metrics, overall and by intersection, with uncertainty.
5. Prefer the least invasive mitigation that meets the requirement (post-processing <
   in-processing < relabeling), and document the accuracy cost.
6. Keep a human appeal path and monitor after deployment.
7. Remember that a technical metric can certify a process but not justify a policy.

## References

- Barocas, S., Hardt, M., Narayanan, A. *Fairness and Machine Learning: Limitations and Opportunities*. https://fairmlbook.org
- Hardt, M., Price, E., Srebro, N. (2016). Equality of Opportunity in Supervised Learning. NeurIPS. arXiv:1610.02413
- Kleinberg, J., Mullainathan, S., Raghavan, M. (2016). Inherent Trade-Offs in the Fair Determination of Risk Scores. arXiv:1609.05807
- Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. arXiv:1703.00056
- Dwork, C., Hardt, M., Pitassi, T., Reingold, O., Zemel, R. (2012). Fairness Through Awareness. ITCS. arXiv:1104.3913
- Feldman, M., Friedler, S., Moeller, J., Scheidegger, C., Venkatasubramanian, S. (2015). Certifying and Removing Disparate Impact. KDD. arXiv:1412.3756
- Friedler, S., Scheidegger, C., Venkatasubramanian, S. (2016). On the (im)possibility of fairness. arXiv:1609.07236
- Agarwal, A., Beygelzimer, A., Dudik, M., Langford, J., Wallach, H. (2018). A Reductions Approach to Fair Classification. ICML. arXiv:1803.02453
- Pleiss, G., Raghavan, M., Wu, F., Kleinberg, J., Weinberger, K. (2017). On Fairness and Calibration. NeurIPS. arXiv:1709.02012
- Zafar, M. B., Valera, I., Rodriguez, M. G., Gummadi, K. P. (2017). Fairness Constraints: Mechanisms for Fair Classification. AISTATS. arXiv:1610.08452
- Zemel, R., Wu, Y., Swersky, K., Pitassi, T., Dwork, C. (2013). Learning Fair Representations. ICML, PMLR 28(3):325-333. https://proceedings.mlr.press/v28/zemel13.html
- Buolamwini, J., Gebru, T. (2018). Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification. FAT*, PMLR 81:77-91. https://proceedings.mlr.press/v81/buolamwini18a.html
- Griggs v. Duke Power Co., 401 U.S. 424 (1971).
- Equal Credit Opportunity Act, 15 U.S.C. §1691; Regulation B, 12 CFR Part 1002.
- EEOC Uniform Guidelines on Employee Selection Procedures, 29 CFR Part 1607 (1978).
- GDPR, Art. 9 (special categories) and Art. 22 (automated decisions). https://gdpr-info.eu/art-9-gdpr/
- EU AI Act, Regulation (EU) 2024/1689, in particular Art. 10 (data governance), Art. 14 (human oversight), Art. 15 (accuracy and robustness). https://artificialintelligenceact.eu/article/10/
