# 112 — Experimental design & A/B testing

**Part:** Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

An experiment is a comparison you control: change one thing, hold everything else as fixed as you can, and measure what moves. An A/B test is that idea applied to a product. Live users are split at random into a control group (the current experience) and one or more treatment groups (the change), and metrics are compared. The design decides what you are allowed to conclude; no analysis can rescue a broken design. Randomization is the load-bearing wall: it makes the treatment independent of everything else about a user, measured or not, so a difference in outcomes has a causal explanation rather than a selection-bias one.

This note covers the eight ideas in the syllabus: randomized controlled experiments, experiments with real users, control/treatment/randomization units, user-level randomization, confounders and blocking, factorial and fractional designs, A/A tests and sanity checks, and sample ratio mismatch. It keeps the practical rules that separate a trustworthy result from a plausible-looking one: power, duration, peeking, novelty, and interference.

## 1. Randomized controlled experiments

The modern language for causality is potential outcomes (Neyman 1923; Rubin 1974). Each unit i has two potential outcomes: Y_i(1) if treated and Y_i(0) if not. The individual causal effect is Y_i(1) − Y_i(0), and the average treatment effect (ATE) is its expectation over units.

The fundamental problem of causal inference is that we observe only one of the two per unit. A user cannot be in both variants at once. Randomization solves that problem. If assignment Z_i is independent of (Y_i(0), Y_i(1)), then

E[mean(Y | Z = 1) − mean(Y | Z = 0)] = E[Y(1)] − E[Y(0)] = ATE.

No modeling assumptions are needed: the difference in means is unbiased. Its variance is σ²(1/n_T + 1/n_C), which is where the sample-size formula in section 8 comes from.

The alternatives are weaker for a reason:

- **Before/after.** Time changes everything: seasonality, releases, competitors, the user mix.
- **Users who got the feature vs users who did not.** Adopters are different people, and the difference you measure includes that difference (selection bias).
- **First users get treatment, later users get control.** Time and user type are entangled with the treatment.

Fisher's principles for a good experiment are comparison (a control), randomization, replication, blocking (local control), and multifactorial designs (Fisher 1925/1935; Design of Experiments). Medicine learned the same lesson: James Lind's 1747 scurvy comparison is a famous early controlled trial, and the 1948 streptomycin trial is usually cited as the first modern randomized controlled trial.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Four users, each with two potential outcomes Y(0) and Y(1). Only one outcome per user is observed: treated users show Y(1), control users show Y(0), and the other cell is the counterfactual, drawn dashed. Every user has an individual effect of 2, so the average treatment effect is 2.">
<text class="h" x="20" y="22">Potential outcomes</text>
<text class="s m" x="20" y="42">each user has both outcomes; randomization picks one to observe</text>
<text class="s mono m" x="60" y="68" text-anchor="middle">user</text>
<text class="s mono m" x="135" y="68" text-anchor="middle">Y(0)</text>
<text class="s mono m" x="215" y="68" text-anchor="middle">Y(1)</text>
<text class="s mono m" x="305" y="68" text-anchor="middle">observed</text>
<text class="s mono" x="60" y="99" text-anchor="middle">u1</text>
<rect class="bx dash" x="105" y="82" width="60" height="24"/>
<text class="s mono m" x="135" y="99" text-anchor="middle">5</text>
<rect class="bxa" x="185" y="82" width="60" height="24"/>
<text class="s mono" x="215" y="99" text-anchor="middle">7</text>
<rect class="bxo" x="275" y="82" width="60" height="24"/>
<text class="s mono" x="305" y="99" text-anchor="middle">7</text>
<text class="s mono" x="60" y="127" text-anchor="middle">u2</text>
<rect class="bxa" x="105" y="110" width="60" height="24"/>
<text class="s mono" x="135" y="127" text-anchor="middle">4</text>
<rect class="bx dash" x="185" y="110" width="60" height="24"/>
<text class="s mono m" x="215" y="127" text-anchor="middle">6</text>
<rect class="bxo" x="275" y="110" width="60" height="24"/>
<text class="s mono" x="305" y="127" text-anchor="middle">4</text>
<text class="s mono" x="60" y="155" text-anchor="middle">u3</text>
<rect class="bx dash" x="105" y="138" width="60" height="24"/>
<text class="s mono m" x="135" y="155" text-anchor="middle">6</text>
<rect class="bxa" x="185" y="138" width="60" height="24"/>
<text class="s mono" x="215" y="155" text-anchor="middle">8</text>
<rect class="bxo" x="275" y="138" width="60" height="24"/>
<text class="s mono" x="305" y="155" text-anchor="middle">8</text>
<text class="s mono" x="60" y="183" text-anchor="middle">u4</text>
<rect class="bxa" x="105" y="166" width="60" height="24"/>
<text class="s mono" x="135" y="183" text-anchor="middle">3</text>
<rect class="bx dash" x="185" y="166" width="60" height="24"/>
<text class="s mono m" x="215" y="183" text-anchor="middle">5</text>
<rect class="bxo" x="275" y="166" width="60" height="24"/>
<text class="s mono" x="305" y="183" text-anchor="middle">3</text>
<text class="s mono ok" x="20" y="218">ATE = (2 + 2 + 2 + 2) / 4 = 2</text>
<text class="s m" x="20" y="240">filled = observed · dashed = counterfactual (never seen)</text>
</svg>
<figcaption>Each user contributes one observed cell; the other is the counterfactual. The ATE averages the per-user differences, not the difference of the two observed columns.</figcaption>
</figure>

## 2. Experiments and real users

An online controlled experiment (OCE), or A/B test, is a randomized trial where the units are users (or cookies, sessions, page views) and the outcomes are product behavior: clicks, sessions, revenue, latency, retention. The "lab" is the live product, and the subjects are real people who never agreed to be in a study and cannot be asked to sit still.

Two metric concepts make the practice manageable:

- **OEC (Overall Evaluation Criterion):** the single primary metric that captures what you are trying to improve. A good OEC is indicative of long-term value, sensitive to changes, hard to game, cheap to compute, and robust to segment shifts.
- **Guardrail metrics:** things that must not get worse while you chase the OEC: latency, crashes, revenue, engagement, safety, fairness. A win that breaks a guardrail is not a win.

Scale is what makes this an engineering discipline. Bing around 2013 had about 100M monthly users and 3.2B queries a month, with over 200 experiments running at once. 90% of eligible users were in more than 15 concurrent experiments and 10% were in a holdout. With 15 concurrent experimentation areas, a user could be in one of 515 ≈ 30 billion variant combinations. One two-week experiment at 20% of traffic processed 4TB of logs. A 1% improvement in revenue was worth over $10M a year in the US. Yet only one third of ideas tested at Microsoft improved the metric they were designed to improve, and at Bing the success rate was about 10–20% (Kohavi et al. 2013).

That last number is the emotional core of experimentation: we are bad at predicting which ideas work. The point of the platform is to find out cheaply and quickly, and to kill ideas that look good but are not.

The base-rate trap is worth stating explicitly. A significant result means P(data | no effect) is small; it does not mean P(no effect | data) is small. With α = 0.05 and 80% power, P(true effect | significant) = 0.8π / (0.8π + 0.05(1 − π)). For π = 1/3 (the Microsoft average) that is 89%; for π = 1/500 (a wild idea) it is 3.1% (Kohavi et al. 2014). The same p-value means very different things depending on how plausible the idea was.

## 3. Control, treatment, and randomization units

- **Control (A):** the current experience, or a placebo.
- **Treatment (B, C, …):** the change. A **holdback** keeps a slice on the old experience for a long period.
- **Randomization unit:** the thing that gets assigned: user, cookie, device, account, session, page view, query, market, or time.
- **Analysis unit:** the thing whose metric you average: often the user, even when the raw metric is per session or per page view.

The unit matters for two reasons:

- **Consistency.** A user should see one variant for the whole experiment, or their experience is a blend and their behavior is not attributable to either variant.
- **Dependence.** Observations from the same user are correlated. If you randomize by user but analyze page views as if they were independent, you have far more "observations" than independent units; the standard error is underestimated and false positives explode. Aggregate each user to one number, or use the delta method / bootstrap for ratio metrics (Deng et al. 2018).

Most web experiments randomize by user (or cookie when there is no login). The A/B-testing encyclopedia article puts it plainly: the visitor is the common randomization unit because you want a consistent experience and most metrics are user-level; on unauthenticated sites the real unit is a cookie, so one person on two devices, or after clearing cookies, counts as two "users" (Kohavi et al. 2023). Assignment is typically a hash of user ID and experiment salt into buckets, which gives deterministic, repeatable, independently uniform splits (Tang et al. 2010).

Two refinements:

- **Triggering and dilution.** If only checkout visitors can be affected, analyze the triggered segment and then translate the effect back to all users. For a simple mean, the overall effect is roughly the triggered effect times the trigger rate; for ratio metrics it is not that simple, and the correct dilution formula matters (Deng & Hu 2015).
- **Ratio metrics.** Clicks per page view, revenue per session, and similar metrics need the delta method or bootstrap when the denominator is not the randomization unit.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Four users, two in treatment and two in control, each contributing six page views. All page views of one user share the same variant; the dashed outline groups one user. The effective sample size is four users, not twenty-four page views.">
<text class="h" x="20" y="22">Randomization unit vs analysis unit</text>
<text class="s m" x="20" y="42">one square = one page view; a whole row = one user</text>
<text class="s mono m" x="52" y="79" text-anchor="end">u1</text>
<rect class="bxa" x="68" y="62" width="26" height="26"/>
<rect class="bxa" x="98" y="62" width="26" height="26"/>
<rect class="bxa" x="128" y="62" width="26" height="26"/>
<rect class="bxa" x="158" y="62" width="26" height="26"/>
<rect class="bxa" x="188" y="62" width="26" height="26"/>
<rect class="bxa" x="218" y="62" width="26" height="26"/>
<text class="s mono m" x="52" y="111" text-anchor="end">u2</text>
<rect class="bxa" x="68" y="94" width="26" height="26"/>
<rect class="bxa" x="98" y="94" width="26" height="26"/>
<rect class="bxa" x="128" y="94" width="26" height="26"/>
<rect class="bxa" x="158" y="94" width="26" height="26"/>
<rect class="bxa" x="188" y="94" width="26" height="26"/>
<rect class="bxa" x="218" y="94" width="26" height="26"/>
<text class="s mono m" x="52" y="143" text-anchor="end">u3</text>
<rect class="bx" x="68" y="126" width="26" height="26"/>
<rect class="bx" x="98" y="126" width="26" height="26"/>
<rect class="bx" x="128" y="126" width="26" height="26"/>
<rect class="bx" x="158" y="126" width="26" height="26"/>
<rect class="bx" x="188" y="126" width="26" height="26"/>
<rect class="bx" x="218" y="126" width="26" height="26"/>
<text class="s mono m" x="52" y="175" text-anchor="end">u4</text>
<rect class="bx" x="68" y="158" width="26" height="26"/>
<rect class="bx" x="98" y="158" width="26" height="26"/>
<rect class="bx" x="128" y="158" width="26" height="26"/>
<rect class="bx" x="158" y="158" width="26" height="26"/>
<rect class="bx" x="188" y="158" width="26" height="26"/>
<rect class="bx" x="218" y="158" width="26" height="26"/>
<rect class="ln dash" x="64" y="58" width="184" height="34"/>
<text class="s m" x="266" y="72">one user</text>
<text class="s m" x="266" y="90">= 6 page views</text>
<text class="s ok" x="20" y="210">randomize: user → 4 independent units</text>
<text class="s wa" x="20" y="232">analyze: page view → 24 rows, still only 4 units</text>
</svg>
<figcaption>Page views inside one user move together. Counting them as independent observations makes the sample look six times bigger than it is.</figcaption>
</figure>

## 4. Confounders and blocking

A confounder is a variable that (1) predicts the outcome, (2) is associated with the treatment, and (3) is not on the causal path. The classic example: ice-cream sales correlate with burglaries because summer weather drives both. Without randomization you would "learn" something silly.

Randomization breaks the link between treatment and every confounder, known or unknown, in expectation. It does not guarantee balance in one finite sample: with small n, a key covariate can be badly imbalanced and the estimate biased. That is why every experiment starts with a balance table (A/A checks, covariate distributions) and why imbalance is a reason to re-randomize or stratify.

**Blocking** (stratified or paired randomization) means splitting within homogeneous groups: randomize 50/50 inside each country, device class, day, or user cohort, then combine the within-block estimates. It removes the between-block variance from the comparison. Fisher called it local control; blocking reduces known but irrelevant variation and increases precision (Design of Experiments). Blocking by weekend/weekday, for example, helps when weekend users behave differently (Kohavi et al. 2023).

**Simpson's paradox** is the failure mode that blocking and concurrent assignment prevent: a treatment can win in every day or segment and lose overall because traffic mix changed. Keep the traffic percentage fixed, run both variants concurrently, and analyze by day before pooling.

**Covariate adjustment** is the modern descendant of blocking. Regression adjustment or CUPED (Controlled-experiment Using Pre-Experiment Data) uses the same user's pre-period behavior as a covariate:

Y_adj = Y − θ(X − E[X]), with θ = Cov(Y, X) / Var(X).

Because X is measured before treatment, this removes a large chunk of variance without bias. At Bing, CUPED cut variance by about 50%, which is the same power with half the users or half the duration (Deng et al. 2013).

## 5. Factorial and fractional designs

One-factor-at-a-time (OFAT) testing is the default instinct: change one thing, measure, repeat. Factorial designs change several factors at once and cross all levels. With two factors at two levels you get a 2×2: four cells, each a combination. You estimate:

- main effect of A = average over B levels of (A+ − A−)
- main effect of B = average over A levels of (B+ − B−)
- interaction AB = (A+B+ − A+B−) − (A−B+ − A−B−).

The interaction is often the point: maybe the new button only helps with the new headline. Factorial designs also use all observations to estimate each main effect ("hidden replication"), so they are more efficient than OFAT when interactions exist.

The cost is combinatorial: k binary factors need 2^k cells, so ten factors is 1,024 cells. A **fractional factorial** runs a carefully chosen fraction 2^(k−p), giving up the ability to separate some effects. The price is **aliasing** (effects confounded with each other). **Resolution** describes what is safe:

- III: main effects are aliased with two-factor interactions (screening only).
- IV: main effects are clear; two-factor interactions alias with each other.
- V: main effects and two-factor interactions are clear; two-factor interactions alias with three-factor interactions.

Resolution III is for cheap screening of many factors; V is for when interactions matter (Fractional factorial design).

In online experiments the same trade-off appears as **overlapping experiments**. Google's infrastructure partitions parameters into layers and traffic into domains; experiments in different layers are diverted orthogonally, so a request can be in several experiments at once, one per layer, as long as parameters in different layers do not interact (Tang et al. 2010). That is a factorial design in production clothing: layers are factors, and the intersection of two experiments is where an interaction would show up. Kohavi et al. (2009) are skeptical of over-engineering: interactions are less frequent than people assume, and in the online world it is usually better to run many simple experiments and iterate than to build one giant multi-variable test.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A two by two factorial grid: headline A or B crossed with a red or green button, giving four cells. Main effects average over the other factor; the interaction compares the button effect under headline A with the button effect under headline B.">
<text class="h" x="20" y="22">2 × 2 factorial</text>
<text class="s m" x="20" y="42">two factors, two levels each: four cells</text>
<text class="s mono m" x="195" y="66" text-anchor="middle">red button</text>
<text class="s mono m" x="345" y="66" text-anchor="middle">green button</text>
<text class="s mono m" x="112" y="108" text-anchor="end">headline A</text>
<text class="s mono m" x="112" y="178" text-anchor="end">headline B</text>
<rect class="bx" x="120" y="82" width="150" height="44"/>
<text class="s" x="195" y="108" text-anchor="middle">A · red</text>
<rect class="bx" x="270" y="82" width="150" height="44"/>
<text class="s" x="345" y="108" text-anchor="middle">A · green</text>
<rect class="bx" x="120" y="152" width="150" height="44"/>
<text class="s" x="195" y="178" text-anchor="middle">B · red</text>
<rect class="bx" x="270" y="152" width="150" height="44"/>
<text class="s" x="345" y="178" text-anchor="middle">B · green</text>
<text class="s mono" x="20" y="228">main A = avg(A row) − avg(B row)</text>
<text class="s mono" x="20" y="246">main B = avg(green col) − avg(red col)</text>
<text class="s mono" x="20" y="264">interaction = (B·green − B·red) − (A·green − A·red)</text>
</svg>
<figcaption>A full factorial estimates both main effects and the interaction from the same four cells; the interaction is a difference of differences.</figcaption>
</figure>

## 6. A/A tests and sanity checks

An A/A test gives both groups the same experience. It should find nothing. What it really tests is the machinery:

- Does the split produce the designed ratio?
- Is the metric computed identically on both sides?
- Are the data complete and joined correctly?
- Do the p-values behave like p-values?

At α = 0.05, about 5% of A/A comparisons should be "significant". Much more than 5% is a red flag: the test, the variance estimate, or the data is broken. Much less is also suspicious (variance overestimated, or the metric is degenerate). Continuous A/A tests run in parallel with real experiments (Kohavi et al. 2009).

Other sanity checks worth automating:

- Each user appears in exactly one variant (contamination check).
- Sample ratio matches the plan (next section).
- Funnel counts are monotone and match the system of record.
- Metrics that should be invariant under the change are invariant.
- Guardrails are not moving.
- The effect over time is stable, not a step or a spike.

Twyman's law belongs here: "Any figure that looks interesting or different is usually wrong." A surprising 20% win deserves a bug hunt, not a celebration (Kohavi et al. 2014).

## 7. Sample ratio mismatch

SRM is the most useful single health check in an experiment. You designed a 50/50 split; you observe 821,588 vs 815,482 users (50.2/49.8). That looks close, but the probability of a gap that large under a fair coin is less than 1 in 500k. The chi-square goodness-of-fit test

χ² = Σ (O_i − E_i)² / E_i

flags it.

Why it matters: SRM means the assignment, the execution, the logging, or the analysis is not doing what you think. The variants are no longer comparable, and any metric difference is suspect. Fabijan et al. (2019) collected 25 distinct root causes from practitioners at Microsoft, Booking.com, LinkedIn and others, grouped by stage:

- **Assignment:** a redirect on only one variant, a bad filter.
- **Execution:** a feature that changes who can load the page, bots.
- **Log processing:** lost or duplicated events, cookie churn.
- **Analysis:** post-treatment filtering, triggered-analysis mistakes.
- **Interference:** one variant steals traffic from the other.

They describe SRM as a fever: a symptom of many illnesses, not the disease. About 10% of triggered analyses at LinkedIn had an SRM. Their rules of thumb: look at scorecards, then segments, then time; compare with A/A; count how often it happens across experiments. And never ignore it: an A/A test with an SRM is not an A/A test.

Two important nuances:

- **SRM can be good news.** If the treatment loads faster or engages users more, more of their events may be logged. Section 4.6 of the SRM paper gives exactly that example. You still investigate, but the cause may be a real treatment effect on data capture.
- **A plain chi-square is too sensitive at millions of samples.** eBay's platform found that a 0.1% deviation with millions of samples is common and should not alarm, so they test |p − p0| against a tolerance δ = min(1%, 5%·min(p0, 1−p0)) with a sequential test to control repeated looks (Nie et al. 2022).

The practical rule: check SRM before reading any result. If it fires, do not "look anyway"; find the cause, fix it, or throw the experiment out.

## 8. Power, duration, peeking, and novelty

A trustworthy experiment is fixed before it starts.

**Sample size.** For a two-arm test with 95% confidence and 80% power, the per-arm sample size is

n = 16 σ² / Δ²,

where σ² is the metric variance and Δ the minimum detectable effect. The 16 is (1.96 + 0.84)² × 2 ≈ 15.7. Use 21 for 90% power (Kohavi et al. 2009). Two consequences: halving the effect you want to detect quadruples the users; and a skewed metric such as revenue has a huge σ², so revenue experiments need far more users than conversion experiments.

**Traffic split.** 50/50 minimizes run time. For a treatment share p, the run-time multiplier versus 50/50 is about 1/(4p(1−p)). At 99/1 that is 25×. Ramp up slowly for safety, then go 50/50 for the real read.

**Duration.** Run at least one to two weeks, in multiples of a week. Day-of-week effects are real: weekend users differ from weekday users (Kohavi et al. 2009).

**Peeking.** Fixed-horizon p-values assume one look. If you check the dashboard every hour and stop when p < 0.05, the Type I error rate is no longer 5%. Johari et al. (2015) show that even with 10,000 samples, Type I error can easily increase fivefold. The fixes: pre-register the duration and do not peek; use group sequential tests that spend α over planned looks; or use always-valid p-values / confidence sequences that stay valid under continuous monitoring (Johari et al. 2015).

**Novelty and primacy.** Users react to change itself. A new button gets clicked because it is new (novelty), or a moved menu is missed because it is old (primacy). The naive read of the first days is misleading: for a null effect, the first day has a 67% chance of falling outside the final 95% confidence interval, and the second day 55% (Kohavi et al. 2012). Most suspected novelty effects turn out to be early noise, not a real learning curve. Practical responses: run longer, analyze new users separately, or analyze only the last week (Microsoft's practice when novelty is suspected; Twitter analyzed the last two weeks of a four-week run) (Gupta et al. 2019).

**Long-term effects.** Some changes only pay off (or hurt) after users learn. Short-term experiments can be badly wrong: Dmitriev et al. (2016) describe a ranking bug that made search results worse; users searched more to finish the task, so revenue went up 30% short-term. Holdbacks and long-term metrics exist because of cases like that.

**Multiple metrics.** One OEC, a few guardrails, and a correction (Bonferroni/Holm/FDR) if you test many metrics. Otherwise the "winner" is whichever metric crossed 0.05.

**Bayesian A/B.** Instead of a p-value, report P(B > A) or expected loss under a prior. It is interpretable and can be updated as data arrives, but it is not a free fix for peeking: the answer depends on the prior and the stopping rule. Use it when the decision is "ship or not" and the prior is defensible.

**Bandits vs fixed-horizon tests.** A bandit shifts traffic toward the winner while the experiment runs (good for regret, bad for clean inference). A fixed-horizon test gives an unbiased comparison of the arms. Use a bandit to optimize, a fixed test to learn.

## 9. SUTVA and interference

The standard estimate assumes SUTVA: no interference between units, and one version of each treatment. In a social network, my treatment changes your behavior (spillover). In a marketplace, treatment buyers take inventory or ad budget from control buyers. Then the control group is not a clean counterfactual.

Three common designs:

- **Cluster randomization.** Randomize groups (schools, villages, markets, or graph clusters) instead of individuals. Ugander et al. (2013) formalize graph cluster randomization for networks: partition the network, randomize clusters, and define "network exposure" conditions (who is treated, how many neighbors are). It is unbiased under the exposure model but has higher variance because the effective n is the number of clusters.
- **Switchback.** One unit (a city, a marketplace) alternates between treatment and control over time periods, with washout periods to let carryover die. Bojinov et al. (2020) derive optimal designs as a function of the assumed carryover order. It is the standard for ride-hailing and marketplaces where user-level splitting is impossible.
- **Market-level experiments with synthetic controls.** Randomize whole markets and construct a counterfactual from unaffected markets (Uber's approach, described in the Summit paper).

The Summit paper (Gupta et al. 2019) gives a concrete marketplace warning: if ad budgets are fixed and treatment increases ad load, treatment revenue goes up by stealing budget from control, and the gain disappears at launch. Splitting budgets in proportion to traffic prevents the artifact but does not answer whether total revenue rises.

## 10. What I would actually do

1. Write the question, the OEC, and the guardrails before building anything.
2. Pick the randomization unit you can keep consistent (user, cookie, cluster, time) and analyze at that level or above.
3. Compute power and duration up front; run whole weeks; do not peek without a sequential method.
4. Check the split (SRM), the A/A behavior, and the funnel before looking at the effect.
5. Look at the effect over time and by segment; treat surprises as bugs first (Twyman).
6. Think about interference: network, marketplace, budget, learning.
7. Report the effect with a confidence interval and the decision it supports, not just "significant".

## Sources

- Kohavi, Longbotham, Sommerfield, Henne (2009). *Controlled experiments on the web: survey and practical guide.* Data Mining and Knowledge Discovery 18:140–181. https://doi.org/10.1007/s10618-008-0114-1
- Kohavi, Deng, Frasca, Walker, Xu, Pohlmann (2013). *Online Controlled Experiments at Large Scale.* KDD 2013. http://bit.ly/ExPScale
- Kohavi, Longbotham, Xu (2014). *Seven Rules of Thumb for Web Site Experimenters.* KDD 2014. http://bit.ly/expRulesOfThumb
- Kohavi, Deng, Frasca, Longbotham, Walker, Xu (2012). *Trustworthy Online Controlled Experiments: Five Puzzling Outcomes Explained.* KDD 2012. http://bit.ly/expPuzzling
- Fabijan, Gupchup, Gupta, Omhover, Qin, Vermeer, Dmitriev (2019). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners.* KDD 2019. https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf
- Deng, Xu, Kohavi, Walker (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED).* WSDM 2013. https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf
- Deng, Hu (2015). *Diluted Treatment Effect Estimation for Trigger Analysis in Online Controlled Experiments.* WSDM 2015. https://exp-platform.com/Documents/wsdm2015-dilution.pdf
- Deng, Knoblich, Lu (2018). *Applying the Delta Method in Metric Analytics: A Practical Guide with Novel Ideas.* KDD 2018. https://arxiv.org/abs/1803.06336
- Gupta, Kohavi, Tang, Xu, et al. (2019). *Top Challenges from the first Practical Online Controlled Experiments Summit.* SIGKDD Explorations 21(1). https://exp-platform.com/Documents/2019-FirstPracticalOnlineControlledExperimentsSummit_SIGKDDExplorations.pdf
- Johari, Koomen, Pekelis, Walsh (2015). *Always Valid Inference: Bringing Sequential Analysis to A/B Testing.* https://arxiv.org/abs/1512.04922
- Bojinov, Simchi-Levi, Zhao (2020). *Design and Analysis of Switchback Experiments.* https://arxiv.org/abs/2009.00148
- Ugander, Karrer, Backstrom, Kleinberg (2013). *Graph Cluster Randomization: Network Exposure to Multiple Universes.* KDD 2013. https://arxiv.org/abs/1305.6979
- Tang, Agarwal, O'Brien, Meyer (2010). *Overlapping Experiment Infrastructure: More, Better, Faster Experimentation.* KDD 2010.
- Dmitriev, Frasca, Gupta, Kohavi, Vaz (2016). *Pitfalls of Long-Term Online Controlled Experiments.* IEEE BigData 2016. https://exp-platform.com/Documents/2016-12IEEEBigDataPitfallsofLongTermOnlineControlledExperiments.pdf
- Nie, Zhang, Xu, Yuan (2022). *Ensure A/B Test Quality at Scale with Automated Randomization Validation and Sample Ratio Mismatch Detection.* CIKM 2022. https://arxiv.org/abs/2208.07766
- Kohavi, Tang, Xu (2023). *A/B Testing.* Encyclopedia of Machine Learning and Data Science.
- Fisher (1935). *The Design of Experiments.*
- Neyman (1923); Rubin (1974). Potential outcomes framework.
- Wikipedia (accessed 2026-12-21): *Design of experiments*, *Randomized controlled trial*, *Factorial experiment*, *Fractional factorial design*, *Blocking (statistics)*, *Confounding*, *Rubin causal model*.
