# Nice to Know

*GLMs · Survival · Calibration · Multi-label · Ordinal · Online*

## Idea
Some targets do not fit plain regression or classification: counts, time-to-event with censoring, tails, uncertain coefficients, probabilities you must trust, many labels at once, ordered classes, and data that never stops. Each has a known tool.

## Picture
```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Lending platform problem; Count of missed payments: GLM, Poisson, log link; Time to default, censored: Kaplan-Meier, Cox; Tail risk of loss: quantile regression, ...
  A["Lending platform problem"] --> B["Count of missed payments: GLM, Poisson, log link"]
  A --> C["Time to default, censored: Kaplan-Meier, Cox"]
  A --> D["Tail risk of loss: quantile regression, pinball loss"]
  A --> E["Uncertain coefficients: Bayesian linear regression"]
  A --> F["Trustworthy probabilities: Platt or isotonic calibration"]
  A --> G["Many risk flags: multi-label, sigmoid plus BCE"]
  A --> H["Ratings A to E: ordinal, proportional odds"]
  A --> I["Data keeps arriving: online learning, partial_fit"]
```

Spent long time thinking supervised learning meant "classification or regression, pick one." Linear regression for continuous targets, logistic regression for binary ones, maybe random forest if feeling adventurous. For while, enough.

Then hit dataset of insurance claims where target was count of incidents per year. Tried linear regression. It predicted negative claims for some customers. Not thing. Tried classification. It threw away information about *how many* claims. Stuck between two tools I knew. Stayed stuck until someone said "generalized linear model" and whole mental framework cracked open.

This section covers supervised learning topics in that gap — techniques that solve specific, real problems plain classification and regression handle badly. None exotic. Each exists because practitioners kept hitting same walls and stopped pretending walls weren't there.

We'll walk through each one using running example: building lending platform that needs to make decisions about loan applications. Single domain like lending hits almost every one of these "nice to know" topics. Not coincidence — real systems rarely fit neatly into textbook categories.

### Generalized Linear Models — When Your Target Misbehaves

Our lending platform needs to predict how many times borrower will miss payment over next year. Target is count: 0, 1, 2, 3, and so on. Counts can't be negative. Often skewed — most people miss zero or one payment, few miss many. Linear regression knows none of this. It models target as real number on bell curve and will happily predict −0.7 missed payments for good borrower. Nonsense.

A **Generalized Linear Model** fixes this in two ways. First, it lets you specify distribution target actually follows. For counts, usually **Poisson distribution** — bell-like shape pinned to non-negative integers. For strictly positive continuous values like dollar amounts, use **Gamma distribution**. For binary outcomes, **Binomial distribution** — pair that with logit link and you get logistic regression. Logistic regression was GLM all along. That surprised me first time.

Second piece: **link function**. Mathematical bridge between linear combination of features (any real number) and mean of target distribution (may need to be positive, or between 0 and 1). For Poisson regression, link function is natural log. Model computes linear combination of features, then exponentiates it to produce prediction that's always positive. For logistic regression, link is logit function, which maps real line to 0-1 interval. Link function does hard work: respect target constraints while model stays linear inside.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Predicted missed payments against the linear predictor eta. A straight line, plain linear regression, goes below zero, for example minus 0.7. The Poisson GLM uses e to the eta, which stays above zero for every eta."><title>Predicted missed payments against the linear predictor eta. A straight line, plain linear regression, goes below zero, for example minus 0.7. The Poisson GLM uses e to the eta, which stays above zero for every eta.</title><desc>The log link means μ = e^η, so the predicted count is above zero for any η; a plain line can go negative.</desc>
<defs><marker id="b0507an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60.0,168.2 H450.0" marker-end="url(#b0507an)"/>
<path class="ln" d="M288.0,220.0 V20.0" marker-end="url(#b0507an)"/>
<rect class="bxw" x="60.0" y="168.2" width="380" height="51.8" rx="0"/>
<text class="s wa" x="294" y="212">below 0: impossible</text>
<path class="ln dash" d="M120.8,220 L440,74.9"/>
<path class="la" d="M60,166.5 L63.3,166.4 L66.7,166.3 L70,166.2 L73.3,166.1 L76.7,166 L80,165.9 L83.3,165.8 L86.7,165.7 L90,165.6 L93.3,165.5 L96.7,165.4 L100,165.3 L103.3,165.1 L106.7,165 L110,164.9 L113.3,164.7 L116.7,164.6 L120,164.4 L123.3,164.2 L126.7,164 L130,163.9 L133.3,163.7 L136.7,163.5 L140,163.3 L143.3,163 L146.7,162.8 L150,162.6 L153.3,162.3 L156.7,162 L160,161.8 L163.3,161.5 L166.7,161.2 L170,160.9 L173.3,160.5 L176.7,160.2 L180,159.8 L183.3,159.5 L186.7,159.1 L190,158.7 L193.3,158.2 L196.7,157.8 L200,157.3 L203.3,156.8 L206.7,156.3 L210,155.8 L213.3,155.2 L216.7,154.7 L220,154.1 L223.3,153.4 L226.7,152.8 L230,152.1 L233.3,151.4 L236.7,150.6 L240,149.8 L243.3,149 L246.7,148.1 L250,147.2 L253.3,146.3 L256.7,145.3 L260,144.3 L263.3,143.2 L266.7,142.1 L270,140.9 L273.3,139.7 L276.7,138.4 L280,137.1 L283.4,135.7 L286.7,134.2 L290,132.7 L293.4,131.1 L296.7,129.5 L300,127.7 L303.4,125.9 L306.7,124 L310,122 L313.4,120 L316.7,117.8 L320,115.5 L323.4,113.2 L326.7,110.7 L330,108.1 L333.4,105.4 L336.7,102.6 L340,99.7 L343.4,96.6 L346.7,93.4 L350,90.1 L353.4,86.6 L356.7,82.9 L360,79.1 L363.4,75.1 L366.7,70.9 L370,66.5 L373.4,62 L376.7,57.2 L380,52.2 L383.4,47 L386.7,41.6 L390,35.9 L393.4,30"/>
<circle class="fw" cx="181.6" cy="192.4" r="4"/>
<text class="s wa" x="189.6" y="196.4">−0.7</text>
<text class="s m" x="379.2" y="118.5">straight line</text>
<text class="s ac" x="360.2" y="54.2" text-anchor="end">μ = e^η</text>
<text class="s ac" x="67.6" y="137.1">e^η: always above 0</text>
<text class="s m" x="440" y="160.2" text-anchor="end">η = Xβ</text>
<text class="s m" x="294" y="28">missed payments</text>
<text class="s m" x="54" y="172.2" text-anchor="end">0</text>
<text class="s" x="240" y="262" text-anchor="middle">Poisson GLM: log(μ) = η, so μ = e^η</text>
</svg>
<figcaption>The log link means μ = e^η, so the predicted count is above zero for any η; a plain line can go negative.</figcaption>
</figure>

Think of GLMs as linear regression with different lenses. Core engine — linear combination of features — stays same. Lens (link function) and film (distribution) change to match what you're modeling. Insurance claim counts? Poisson with log link. Claim dollar amounts? Gamma with log link. Whether someone defaults at all? Binomial with logit link. "Generalized" means same machine with different settings.

Limitation: GLMs still assume linear relationship between features and linked target. If true relationship is wildly nonlinear, GLM won't capture it. Then reach for tree-based models or neural networks — though even those sometimes benefit from GLM-like output layer that respects target distribution.

### Survival Analysis — Modeling Time When the Clock Hasn't Stopped

Back to lending platform. We don't only want to know *whether* borrower will default. We want to know *when*. "This borrower has 15% chance of defaulting within 6 months, but 40% chance within 3 years" is far more useful than flat "high risk" label.

Problem: data has hole. Some borrowers are still making payments — they haven't defaulted *yet*, but we can't say they never will. Throw out these observations, you bias model toward people whose loans already ended, skewing everything. Label them as "no default," that is lie — we don't know that. This is called **censoring**. Central problem survival analysis solves.

**Right-censoring** is most common type: event (default, death, churn) hasn't happened by time we stop watching. Imagine photographing race while still running. You know some runners haven't finished yet — can't mark them as "did not finish." Survival analysis keeps these partial observations in dataset and extracts information from them. Fact that borrower has survived 18 months without defaulting *is* information, even though final outcome is unknown.

**Kaplan-Meier estimator** is simplest survival tool. It produces step-function curve showing what fraction of population has "survived" (not experienced event) at each point in time. No features, no modeling — survival equivalent of computing mean. Useful for visualization and group comparison, but can't tell you *why* some people default faster.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Six borrowers followed in months. Borrowers 1, 3 and 4 default at months 3, 8 and 10. Borrowers 2, 5 and 6 are still paying when we stop watching at months 5, 12 and 14: censored. Below, the Kaplan-Meier curve steps down only at defaults: from 1 to 0.833 at month 3, 0.625 at month 8, 0.417 at month 10. Censored borrowers leave the at-risk group without a step."><title>Six borrowers followed in months. Borrowers 1, 3 and 4 default at months 3, 8 and 10. Borrowers 2, 5 and 6 are still paying when we stop watching at months 5, 12 and 14: censored. Below, the Kaplan-Meier curve steps down only at defaults: from 1 to 0.833 at month 3, 0.625 at month 8, 0.417 at month 10. Censored borrowers leave the at-risk group without a step.</title><desc>Censored borrowers count while we watch them and then leave the risk set; the Kaplan-Meier curve drops only at real defaults.</desc>
<defs><marker id="b0507bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">borrower</text>
<text class="s" x="54" y="43" text-anchor="end">1</text>
<line class="la" x1="70" y1="38" x2="148" y2="38"/>
<path class="lw" d="M142,32 L154,44 M142,44 L154,32"/>
<text class="s" x="54" y="69" text-anchor="end">2</text>
<line class="ln" x1="70" y1="64" x2="200" y2="64"/>
<circle class="ln" cx="200" cy="64" r="5"/>
<text class="s" x="54" y="95" text-anchor="end">3</text>
<line class="la" x1="70" y1="90" x2="278" y2="90"/>
<path class="lw" d="M272,84 L284,96 M272,96 L284,84"/>
<text class="s" x="54" y="121" text-anchor="end">4</text>
<line class="la" x1="70" y1="116" x2="330" y2="116"/>
<path class="lw" d="M324,110 L336,122 M324,122 L336,110"/>
<text class="s" x="54" y="147" text-anchor="end">5</text>
<line class="ln" x1="70" y1="142" x2="382" y2="142"/>
<circle class="ln" cx="382" cy="142" r="5"/>
<text class="s" x="54" y="173" text-anchor="end">6</text>
<line class="ln" x1="70" y1="168" x2="434" y2="168"/>
<circle class="ln" cx="434" cy="168" r="5"/>
<text class="s" x="460" y="202" text-anchor="end"></text>
<path class="lw" d="M330,196 L340,206 M330,206 L340,196"/>
<text class="s" x="346" y="206">default</text>
<circle class="ln" cx="335" cy="226" r="5"/>
<text class="s" x="346" y="231">censored</text>
<text class="s m" x="20" y="214">censored = still paying</text>
<text class="s m" x="20" y="230">when we stop watching</text>
<path class="ln" d="M70,370.0 H468" marker-end="url(#b0507bn)"/>
<path class="ln" d="M70,370.0 V250.0" marker-end="url(#b0507bn)"/>
<path class="la" d="M70,260 L148,260 L148,278.3 L278,278.3 L278,301.2 L330,301.2 L330,324.2 L434,324.2"/>
<line class="ln" x1="200" y1="272.3" x2="200" y2="284.3"/>
<line class="ln" x1="382" y1="318.2" x2="382" y2="330.2"/>
<line class="ln" x1="434" y1="318.2" x2="434" y2="330.2"/>
<text class="s ac" x="154" y="294.3">0.833</text>
<text class="s ac" x="284" y="317.2">0.625</text>
<text class="s ac" x="336" y="340.2">0.417</text>
<text class="s m" x="64" y="264" text-anchor="end">1</text>
<text class="s m" x="64" y="374" text-anchor="end">0</text>
<text class="s m" x="163.6" y="264">share not yet defaulted</text>
<text class="s m" x="70" y="390" text-anchor="middle">0</text>
<text class="s m" x="200" y="390" text-anchor="middle">5</text>
<text class="s m" x="330" y="390" text-anchor="middle">10</text>
<text class="s m" x="460" y="390" text-anchor="middle">15</text>
<text class="s m" x="460" y="410" text-anchor="end">months</text>
</svg>
<figcaption>Censored borrowers count while we watch them and then leave the risk set; the Kaplan-Meier curve drops only at real defaults.</figcaption>
</figure>

For that, use **Cox proportional hazards model**. It models **hazard rate** — instantaneous risk of event at time *t*, given survival up to that point. Clever part: it separates baseline hazard (how overall risk changes over time) from feature effects (how being higher-income borrower shifts that risk). Model assumes no particular shape for baseline hazard. It only says features multiply hazard by constant factor. Higher income might cut hazard in half. Previous bankruptcy might triple it. These are **hazard ratios**. Directly interpretable.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Hazard over time. The baseline hazard has some shape. A higher-income borrower has the same shape times 0.5. A borrower with a previous bankruptcy has the same shape times 3. The curves never cross."><title>Hazard over time. The baseline hazard has some shape. A higher-income borrower has the same shape times 0.5. A borrower with a previous bankruptcy has the same shape times 3. The curves never cross.</title><desc>Cox keeps one baseline shape over time; features only multiply it by a constant hazard ratio.</desc>
<defs><marker id="b0507dn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M54,214 H444" marker-end="url(#b0507dn)"/>
<path class="ln" d="M54,214 V24" marker-end="url(#b0507dn)"/>
<text class="s m" x="50" y="18">hazard h(t)</text>
<path class="lw" d="M54,144.3 L58.8,140 L63.5,135.5 L68.2,130.7 L73,125.6 L77.8,120.3 L82.5,114.8 L87.2,109.2 L92,103.3 L96.8,97.4 L101.5,91.4 L106.2,85.4 L111,79.4 L115.8,73.6 L120.5,67.9 L125.2,62.4 L130,57.3 L134.8,52.5 L139.5,48.1 L144.2,44.1 L149,40.6 L153.8,37.7 L158.5,35.4 L163.2,33.7 L168,32.6 L172.8,32.1 L177.5,32.2 L182.2,32.9 L187,34.2 L191.8,36 L196.5,38.3 L201.2,41.1 L206,44.3 L210.8,47.9 L215.5,51.7 L220.2,55.8 L225,60 L229.8,64.3 L234.5,68.7 L239.2,73.1 L244,77.4 L248.7,81.6 L253.5,85.7 L258.2,89.6 L263,93.2 L267.8,96.7 L272.5,99.9 L277.2,102.8 L282,105.4 L286.8,107.8 L291.5,109.9 L296.2,111.7 L301,113.3 L305.8,114.6 L310.5,115.7 L315.2,116.5 L320,117.2 L324.8,117.7 L329.5,118 L334.2,118.1 L339,118.1 L343.8,118 L348.5,117.8 L353.2,117.5 L358,117.1 L362.8,116.7 L367.5,116.1 L372.2,115.6 L377,115 L381.8,114.3 L386.5,113.6 L391.2,112.9 L396,112.2 L400.8,111.4 L405.5,110.7 L410.2,109.9 L415,109.1 L419.8,108.4 L424.5,107.6 L429.2,106.8 L434,106"/>
<line class="lw" x1="266.8" y1="35.4" x2="289.6" y2="35.4"/>
<text class="s wa" x="297.2" y="39.4">bankruptcy: × 3</text>
<path class="ln" d="M54,190.8 L58.8,189.3 L63.5,187.8 L68.2,186.2 L73,184.5 L77.8,182.8 L82.5,180.9 L87.2,179.1 L92,177.1 L96.8,175.1 L101.5,173.1 L106.2,171.1 L111,169.1 L115.8,167.2 L120.5,165.3 L125.2,163.5 L130,161.8 L134.8,160.2 L139.5,158.7 L144.2,157.4 L149,156.2 L153.8,155.2 L158.5,154.5 L163.2,153.9 L168,153.5 L172.8,153.4 L177.5,153.4 L182.2,153.6 L187,154.1 L191.8,154.7 L196.5,155.4 L201.2,156.4 L206,157.4 L210.8,158.6 L215.5,159.9 L220.2,161.3 L225,162.7 L229.8,164.1 L234.5,165.6 L239.2,167 L244,168.5 L248.7,169.9 L253.5,171.2 L258.2,172.5 L263,173.7 L267.8,174.9 L272.5,176 L277.2,176.9 L282,177.8 L286.8,178.6 L291.5,179.3 L296.2,179.9 L301,180.4 L305.8,180.9 L310.5,181.2 L315.2,181.5 L320,181.7 L324.8,181.9 L329.5,182 L334.2,182 L339,182 L343.8,182 L348.5,181.9 L353.2,181.8 L358,181.7 L362.8,181.6 L367.5,181.4 L372.2,181.2 L377,181 L381.8,180.8 L386.5,180.5 L391.2,180.3 L396,180.1 L400.8,179.8 L405.5,179.6 L410.2,179.3 L415,179 L419.8,178.8 L424.5,178.5 L429.2,178.3 L434,178"/>
<line class="ln" x1="266.8" y1="53.4" x2="289.6" y2="53.4"/>
<text class="s" x="297.2" y="57.4">baseline h₀(t)</text>
<path class="lo" d="M54,202.4 L58.8,201.7 L63.5,200.9 L68.2,200.1 L73,199.3 L77.8,198.4 L82.5,197.5 L87.2,196.5 L92,195.6 L96.8,194.6 L101.5,193.6 L106.2,192.6 L111,191.6 L115.8,190.6 L120.5,189.6 L125.2,188.7 L130,187.9 L134.8,187.1 L139.5,186.3 L144.2,185.7 L149,185.1 L153.8,184.6 L158.5,184.2 L163.2,183.9 L168,183.8 L172.8,183.7 L177.5,183.7 L182.2,183.8 L187,184 L191.8,184.3 L196.5,184.7 L201.2,185.2 L206,185.7 L210.8,186.3 L215.5,186.9 L220.2,187.6 L225,188.3 L229.8,189.1 L234.5,189.8 L239.2,190.5 L244,191.2 L248.7,191.9 L253.5,192.6 L258.2,193.3 L263,193.9 L267.8,194.4 L272.5,195 L277.2,195.5 L282,195.9 L286.8,196.3 L291.5,196.6 L296.2,196.9 L301,197.2 L305.8,197.4 L310.5,197.6 L315.2,197.8 L320,197.9 L324.8,197.9 L329.5,198 L334.2,198 L339,198 L343.8,198 L348.5,198 L353.2,197.9 L358,197.9 L362.8,197.8 L367.5,197.7 L372.2,197.6 L377,197.5 L381.8,197.4 L386.5,197.3 L391.2,197.2 L396,197 L400.8,196.9 L405.5,196.8 L410.2,196.7 L415,196.5 L419.8,196.4 L424.5,196.3 L429.2,196.1 L434,196"/>
<line class="lo" x1="266.8" y1="71.4" x2="289.6" y2="71.4"/>
<text class="s ok" x="297.2" y="75.4">higher income: × 0.5</text>
<text class="s m" x="244" y="236" text-anchor="middle">time since loan start</text>
<text class="s" x="244" y="258" text-anchor="middle">hazard ratio = the multiplier</text>
</svg>
<figcaption>Cox keeps one baseline shape over time; features only multiply it by a constant hazard ratio.</figcaption>
</figure>

Machine learning extended survival analysis with random survival forests and deep learning variants like DeepSurv, which handle nonlinear feature effects Cox can't capture. Python's `lifelines` library makes classical survival analysis accessible.

Interview gotcha: you cannot drop censored observations. You also cannot treat them as "no event." Both approaches add systematic bias. If censoring is **informative** — meaning people drop out of dataset *because* they are about to default (say, they refinance elsewhere when struggling) — even standard survival methods break down. Deeper problem. Saying that honestly in interview beats pretending problem doesn't exist.

### Quantile Regression — When the Average Is a Lie

Our lending platform built model predicting expected loss on each loan. Average expected loss across portfolio is $2,000. Sounds manageable. But what does distribution look like? If 95th percentile of loss is $50,000, risk profile is completely different from $4,000. Average told us almost nothing about tail risk that could sink business.

Standard regression optimizes for mean. **Quantile regression** optimizes for any quantile you want — median (50th percentile), 90th percentile, 5th percentile. It does this by swapping squared-error loss for asymmetric **pinball loss** (or check loss). For median, pinball loss penalizes over-predictions and under-predictions equally, but by absolute value rather than square. For 90th percentile, under-predictions get penalized 9 times more than over-predictions, forcing predictions up toward high end of distribution.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Pinball loss against the error y minus prediction. For the median, tau 0.5, both sides have slope 0.5. For the 90th percentile, tau 0.9, under-predictions cost slope 0.9 and over-predictions slope 0.1: 9 times less."><title>Pinball loss against the error y minus prediction. For the median, tau 0.5, both sides have slope 0.5. For the 90th percentile, tau 0.9, under-predictions cost slope 0.9 and over-predictions slope 0.1: 9 times less.</title><desc>At τ = 0.9, guessing too low costs 9× more than guessing too high, which pushes the line up to the 90th percentile.</desc>
<defs><marker id="b0507en" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M50.0,214.0 H440.0" marker-end="url(#b0507en)"/>
<path class="ln" d="M240.0,214.0 V24.0" marker-end="url(#b0507en)"/>
<path class="ln dash" d="M50,119.3 L240,214 L430,119.3"/>
<path class="la" d="M50,195.1 L240,214 L430,43.5"/>
<text class="s ac" x="249.5" y="52.9">τ = 0.9: slope 0.9</text>
<text class="s ac" x="54.8" y="187.1">slope 0.1</text>
<text class="s m" x="54.8" y="111.3">τ = 0.5: slope 0.5</text>
<text class="s m" x="246" y="32">loss</text>
<text class="s" x="335" y="234" text-anchor="middle">too low (y &gt; ŷ)</text>
<text class="s" x="145" y="234" text-anchor="middle">too high (y &lt; ŷ)</text>
<text class="s m" x="240" y="256" text-anchor="middle">error u = y − ŷ</text>
<text class="s m" x="240" y="274" text-anchor="middle">Squared loss is replaced by these two straight arms.</text>
</svg>
<figcaption>At τ = 0.9, guessing too low costs 9× more than guessing too high, which pushes the line up to the 90th percentile.</figcaption>
</figure>

Useful intuition: ordinary regression draws single line through middle of data. Quantile regression draws multiple lines at different heights — one through middle, one near top, one near bottom. Together, they sketch *shape* of conditional distribution. Where lines are far apart, uncertainty is high. Where they converge, model is confident. You get prediction intervals for free, and unlike confidence intervals from linear regression, these don't assume normality.

Practical uses beyond lending: demand forecasting (you need to stock for 95th percentile, not average), delivery time estimates (Uber and Amazon show ranges, not point estimates), and energy grid planning (99th percentile of demand determines whether you need new power plant).

One quirk: if you fit quantile regressions independently for different quantiles, predicted lines can *cross*. Your 90th percentile prediction for specific input might end up lower than 50th percentile prediction. This is called **quantile crossing**. Physically nonsensical. Joint quantile models prevent this, but are more complex. In practice, crossing happens most often in sparse data regions — reminder that edge cases get interesting.

### Bayesian Linear Regression — Uncertainty as a Feature, Not a Bug

Ordinary least squares gives you coefficients. Single numbers. "Effect of income on default probability is −0.03." Is that precise? Could it be −0.01 or −0.08? OLS doesn't tell you, not directly. You can compute confidence intervals, but they rely on assumptions about residual distributions that may not hold.

**Bayesian linear regression** takes different approach. Instead of single-point estimates for coefficients, it produces **full probability distributions**. Coefficient for income isn't −0.03. It's distribution centered around −0.03, spread according to model uncertainty. With lots of data, distribution tightens. With little data, it stays wide. Uncertainty is baked into answer.

Every prediction then carries natural uncertainty bounds. Not "expected loss is $2,000" but "expected loss is $2,000, and we're 95% sure it's between $800 and $4,500." These are **credible intervals**, Bayesian counterpart to confidence intervals, and interpretation is more intuitive: 95% probability true value falls in this range, given data and prior.

Cost: computation. Bayesian inference is more expensive than OLS, sometimes much more. For large datasets with plenty of signal, extra uncertainty quantification may not be worth compute. But for small datasets, high-stakes decisions, or situations where model operates near edge of training distribution — basically, wherever knowing what you *don't* know matters as much as knowing what you do — Bayesian regression earns keep.

I'll be honest: mechanics of prior selection still feel uncomfortable. Choosing prior feels like smuggling in assumptions, and question "but how do you pick prior?" comes up in every Bayesian conversation. Pragmatic answer: with enough data, prior gets overwhelmed by evidence, and different reasonable priors converge. With very little data, prior matters — and that is feature, because with very little data you *should* bring prior knowledge. Prior makes that explicit instead of hiding it.

### Probability Calibration — When "80% Confident" Means 60%

Our lending platform has classifier that scores each application. It says it's 80% confident certain borrower will repay. We use that probability to set interest rate. Months later, we discover that among borrowers model rated at 80%, only 60% actually repaid. Model was systematically overconfident, and we priced loans too cheaply. Not classification error — model picked right class more often than not. It's **calibration** error, and it is common.

Different classifiers have different calibration tendencies. Logistic regression is usually well-calibrated out of box — it was designed to output probabilities. **Random Forests** tend to push predictions toward 0.5, because they average many trees and averages regress toward center. **Gradient boosting** models and **neural networks** tend toward overconfidence — they learn to produce extreme scores during training. SVMs don't even output probabilities natively; their decision function values need conversion.

Diagnostic tool: **reliability diagram** (or calibration curve). Bin predictions by predicted probability, then plot predicted probability against actual fraction of positives in each bin. Perfect calibration is diagonal line. If curve bows below diagonal, model is overconfident. If it bows above, it is underconfident. Takes ten seconds to plot and tells you immediately whether calibration problem exists.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Reliability diagram: predicted probability across, actual fraction of positives up. The diagonal is perfect calibration. An overconfident model bows below it: borrowers scored 0.8 repay only 0.6 of the time."><title>Reliability diagram: predicted probability across, actual fraction of positives up. The diagonal is perfect calibration. An overconfident model bows below it: borrowers scored 0.8 repay only 0.6 of the time.</title><desc>Below the diagonal means overconfident: the model says 80% but only 60% repay.</desc>
<path class="ln" d="M70,24 V244 H290"/>
<path class="ln dash" d="M70,244 L290,24"/>
<path class="lw" d="M70,244 L72.8,244 L75.5,244 L78.2,243.9 L81,243.8 L83.8,243.6 L86.5,243.4 L89.2,243.2 L92,242.9 L94.8,242.5 L97.5,242.1 L100.2,241.7 L103,241.1 L105.8,240.6 L108.5,239.9 L111.2,239.2 L114,238.5 L116.8,237.7 L119.5,236.8 L122.2,235.8 L125,234.8 L127.8,233.7 L130.5,232.5 L133.2,231.3 L136,230 L138.8,228.7 L141.5,227.2 L144.2,225.7 L147,224.1 L149.8,222.4 L152.5,220.7 L155.2,218.9 L158,217 L160.8,215 L163.5,213 L166.2,210.8 L169,208.6 L171.8,206.3 L174.5,204 L177.2,201.5 L180,199 L182.8,196.4 L185.5,193.7 L188.2,190.9 L191,188 L193.8,185.1 L196.5,182 L199.2,178.9 L202,175.7 L204.8,172.4 L207.5,169 L210.2,165.5 L213,161.9 L215.8,158.3 L218.5,154.5 L221.2,150.7 L224,146.8 L226.8,142.7 L229.5,138.6 L232.2,134.4 L235,130.1 L237.8,125.7 L240.5,121.3 L243.2,116.7 L246,112 L248.8,107.2 L251.5,102.4 L254.2,97.4 L257,92.3 L259.8,87.2 L262.5,81.9 L265.2,76.6 L268,71.1 L270.8,65.6 L273.5,60 L276.2,54.2 L279,48.4 L281.8,42.4 L284.5,36.4 L287.2,30.2 L290,24"/>
<line class="gr dash" x1="246" y1="244" x2="246" y2="112"/>
<line class="gr dash" x1="70" y1="112" x2="246" y2="112"/>
<circle class="fw" cx="246" cy="112" r="5"/>
<text class="s m" x="70" y="262" text-anchor="middle">0</text>
<text class="s m" x="62" y="248" text-anchor="end">0</text>
<text class="s m" x="180" y="262" text-anchor="middle">0.5</text>
<text class="s m" x="62" y="138" text-anchor="end">0.5</text>
<text class="s m" x="290" y="262" text-anchor="middle">1</text>
<text class="s m" x="62" y="28" text-anchor="end">1</text>
<text class="s wa" x="246" y="262" text-anchor="middle">0.8</text>
<text class="s wa" x="62" y="116" text-anchor="end">0.6</text>
<text class="s m" x="180" y="286" text-anchor="middle">predicted probability</text>
<text class="s" x="310" y="60">dashed diagonal:</text>
<text class="s m" x="310" y="76">perfect</text>
<text class="s wa" x="310" y="120">below it:</text>
<text class="s wa" x="310" y="136">overconfident</text>
<text class="s" x="310" y="180">fix on held-out</text>
<text class="s" x="310" y="196">data: Platt or</text>
<text class="s" x="310" y="212">isotonic</text>
<text class="s m" x="10" y="12">actual rate</text>
</svg>
<figcaption>Below the diagonal means overconfident: the model says 80% but only 60% repay.</figcaption>
</figure>

Two standard fixes exist. **Platt scaling** fits logistic regression on top of raw classifier scores — it learns parameters A and B such that calibrated probability is 1/(1 + exp(A·score + B)). It works well when relationship between raw scores and true probabilities is roughly sigmoid-shaped, and it has only two parameters, so overfitting is hard. **Isotonic regression** is more flexible — it fits non-parametric, non-decreasing step function from scores to probabilities. No assumptions about mapping shape. But it has more degrees of freedom, so it needs more data to avoid overfitting.

In scikit-learn, `CalibratedClassifierCV` wraps any classifier with either method. Pass `method='sigmoid'` for Platt scaling or `method='isotonic'` for isotonic regression. Critical rule: always calibrate on held-out data, never on training set. Calibrating on training data gives perfectly calibrated *training* predictions and worthless test-time calibration.

Calibration matters most when you use predicted probabilities for downstream decisions — setting thresholds, pricing, ranking, or as inputs to another model. If you only care about ranking order (who is most likely to default), calibration doesn't matter. If you care about actual probability values, it matters enormously.

### Multi-label Classification — When Labels Aren't Mutually Exclusive

Standard multiclass classification assumes each sample belongs to exactly one class. Dog or cat. Spam or not spam. Digit 0 through 9. Classes are **mutually exclusive** — probabilities sum to one, and softmax enforces this. Right setup when you're categorizing into bins.

But our lending platform needs to flag risk factors on each application, and single application might trigger *multiple* flags simultaneously: "high debt-to-income ratio" AND "employment gap" AND "recent credit inquiry." These aren't mutually exclusive categories. They are independent tags that can co-occur in any combination. This is **multi-label classification**, and moment you reach for softmax, mistake already happened.

Core fix is mechanical but important: replace softmax with **sigmoid** on output layer, and replace categorical cross-entropy with **binary cross-entropy** (applied independently to each label). Softmax forces all output probabilities to sum to 1, which means raising one prediction forces others down. Sigmoid treats each output independently — sample can be 90% likely to have flag A and 85% likely to have flag B simultaneously. Whole insight in one sentence: **sigmoid for multi-label, softmax for multiclass.**

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Same three scores for three risk flags: high debt-to-income, employment gap, credit inquiry. Softmax gives 0.61, 0.38 and 0.01, which must sum to 1. Sigmoid gives 0.90, 0.85 and 0.10, each on its own, so two flags can both be on."><title>Same three scores for three risk flags: high debt-to-income, employment gap, credit inquiry. Softmax gives 0.61, 0.38 and 0.01, which must sum to 1. Sigmoid gives 0.90, 0.85 and 0.10, each on its own, so two flags can both be on.</title><desc>Softmax makes the flags compete for one total of 1; sigmoid scores each flag on its own, so several can be on at once.</desc>
<text class="h" x="120" y="24" text-anchor="middle">softmax</text>
<text class="s m" x="120" y="42" text-anchor="middle">sum = 1.00</text>
<rect class="bxw" x="34" y="118.647" width="44" height="91.3534" rx="2"/>
<text class="s" x="56" y="112.647" text-anchor="middle">0.61</text>
<text class="s" x="56" y="228" text-anchor="middle">high DTI</text>
<rect class="bxw" x="98" y="152.481" width="44" height="57.5188" rx="2"/>
<text class="s" x="120" y="146.481" text-anchor="middle">0.38</text>
<text class="s" x="120" y="228" text-anchor="middle">job gap</text>
<rect class="bxw" x="162" y="208.872" width="44" height="1.12782" rx="2"/>
<text class="s" x="184" y="202.872" text-anchor="middle">0.01</text>
<text class="s" x="184" y="228" text-anchor="middle">inquiry</text>
<line class="ln" x1="20" y1="210" x2="220" y2="210"/>
<line class="gr dash" x1="20" y1="135" x2="220" y2="135"/>
<text class="h" x="360" y="24" text-anchor="middle">sigmoid</text>
<text class="s m" x="360" y="42" text-anchor="middle">each on its own</text>
<rect class="bxo" x="274" y="75" width="44" height="135" rx="2"/>
<text class="s" x="296" y="69" text-anchor="middle">0.90</text>
<text class="s" x="296" y="228" text-anchor="middle">high DTI</text>
<rect class="bxo" x="338" y="82.5" width="44" height="127.5" rx="2"/>
<text class="s" x="360" y="76.5" text-anchor="middle">0.85</text>
<text class="s" x="360" y="228" text-anchor="middle">job gap</text>
<rect class="bxo" x="402" y="195" width="44" height="15" rx="2"/>
<text class="s" x="424" y="189" text-anchor="middle">0.10</text>
<text class="s" x="424" y="228" text-anchor="middle">inquiry</text>
<line class="ln" x1="260" y1="210" x2="460" y2="210"/>
<line class="gr dash" x1="260" y1="135" x2="460" y2="135"/>
<text class="s m" x="20" y="254">Same raw scores into both.</text>
<text class="s" x="20" y="274">Multi-label: sigmoid + binary cross-entropy per flag.</text>
</svg>
<figcaption>Softmax makes the flags compete for one total of 1; sigmoid scores each flag on its own, so several can be on at once.</figcaption>
</figure>

Three classical approaches exist for multi-label problems. **Binary relevance** trains separate independent binary classifier for each label. Simplest approach and scales well, but completely ignores correlations between labels. If "high debt-to-income" and "employment gap" tend to co-occur, binary relevance won't learn that. **Classifier chains** fix this by arranging labels in sequence — each classifier gets input features *plus* predictions from all previous classifiers in chain. This captures dependencies, but chain order matters, and different orders give different results. Ensembles of classifier chains (training multiple chains with random orderings and averaging) mitigate this.

In deep learning, sigmoid multi-output approach dominates because neural networks can learn label correlations implicitly through shared hidden layers, without explicit chaining machinery. Architecture is identical to multiclass — only changes are final activation and loss function.

Evaluation is different too. Accuracy in multi-label means *every single label* must be correct for sample to count as "right" — that's **subset accuracy**, and it is brutally strict. **Hamming loss** counts fraction of individual labels that are wrong, which is usually more informative. Micro and macro F1 scores generalize from binary classification. Choice matters — pick wrong metric and you'll optimize for wrong thing.

### Ordinal Regression — When Order Matters but Distances Don't

Our lending platform assigns credit ratings: A, B, C, D, E. These have clear order — A is best, E is worst. But is gap between A and B same as between D and E? Almost certainly not. If we treat this as standard classification, model sees no difference between predicting A when truth is B (off by one notch) and predicting A when truth is E (off by four notches). Both are equally "wrong." Absurd.

If we treat it as regression by mapping A=1, B=2, C=3, D=4, E=5, we've assumed gaps are equal and target is continuous. Also wrong, but in different way — model might predict 2.7, and now we're rounding to category, which feels arbitrary.

**Ordinal regression** threads needle. Most elegant version — **proportional odds model** (also called cumulative link model) — imagines hidden continuous score for each borrower. Think of it as their "true creditworthiness" on invisible number line. Model learns both relationship between features and this hidden score, *and* thresholds that divide number line into ordered categories. Thresholds aren't evenly spaced — model figures out where natural breaks fall.

Mathematically, it models P(Y ≤ k) = sigmoid(θ\_k − wᵀx) for each threshold k. Feature weights w are shared across all thresholds — features shift borrower's position on hidden score, and thresholds determine which category that position falls into. For five categories, you learn four thresholds. Elegant part: single set of weights works for all categories, and ordering is built into structure.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A hidden score line cut by four uneven thresholds theta 1 to theta 4 into five ordered ratings A to E. Two borrowers are dots on the line; features move a dot, thresholds stay fixed."><title>A hidden score line cut by four uneven thresholds theta 1 to theta 4 into five ordered ratings A to E. Two borrowers are dots on the line; features move a dot, thresholds stay fixed.</title><desc>Four learned cut points split one hidden score into five ordered ratings; gaps between them need not be equal.</desc>
<defs><marker id="b0507in" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M30,110 H450" marker-end="url(#b0507in)"/>
<rect class="bxa" x="30" y="80" width="80" height="24" rx="0"/>
<text class="s" x="70" y="97" text-anchor="middle">A</text>
<rect class="bx" x="110" y="80" width="60" height="24" rx="0"/>
<text class="s" x="140" y="97" text-anchor="middle">B</text>
<rect class="bxa" x="170" y="80" width="120" height="24" rx="0"/>
<text class="s" x="230" y="97" text-anchor="middle">C</text>
<rect class="bx" x="290" y="80" width="50" height="24" rx="0"/>
<text class="s" x="315" y="97" text-anchor="middle">D</text>
<rect class="bxa" x="340" y="80" width="110" height="24" rx="0"/>
<text class="s" x="395" y="97" text-anchor="middle">E</text>
<line class="la" x1="110" y1="70" x2="110" y2="120"/>
<text class="s ac" x="110" y="138" text-anchor="middle">θ₁</text>
<line class="la" x1="170" y1="70" x2="170" y2="120"/>
<text class="s ac" x="170" y="138" text-anchor="middle">θ₂</text>
<line class="la" x1="290" y1="70" x2="290" y2="120"/>
<text class="s ac" x="290" y="138" text-anchor="middle">θ₃</text>
<line class="la" x1="340" y1="70" x2="340" y2="120"/>
<text class="s ac" x="340" y="138" text-anchor="middle">θ₄</text>
<text class="s m" x="450" y="138" text-anchor="end">hidden score</text>
<circle class="fo" cx="140" cy="110" r="6"/>
<text class="s ok" x="140" y="162" text-anchor="middle">borrower 1</text>
<circle class="fo" cx="315" cy="110" r="6"/>
<text class="s ok" x="315" y="162" text-anchor="middle">borrower 2</text>
<text class="s" x="240" y="22" text-anchor="middle">P(Y ≤ k) = σ(θₖ − wᵀx)</text>
<text class="s m" x="240" y="210" text-anchor="middle">One weight vector w for all cuts; 5 classes need 4 cuts.</text>
</svg>
<figcaption>Four learned cut points split one hidden score into five ordered ratings; gaps between them need not be equal.</figcaption>
</figure>

In practice, scikit-learn doesn't have native ordinal regression (common interview gotcha — knowing this shows you've actually tried to use it). `mord` library in Python fills gap. In R, `polr()` from MASS package is standard tool. For deep learning, CORAL (Consistent Rank Logits) approach extends ordinal regression to neural networks by converting ordinal targets into sequence of binary tasks while sharing weights.

Use ordinal regression for survey responses, star ratings, severity scores, educational levels — any target where being close to right answer is meaningfully better than being far off, but distances between categories aren't meaningful numbers.

### Online Learning — When Data Never Stops Arriving

Our lending platform processes thousands of applications per day. We could retrain model every night on all historical data. But data keeps growing, and "retrain on everything" gets increasingly expensive. Worse, patterns shift — economic conditions change, new fraud patterns emerge, borrower behavior evolves. By time we retrain on last month's data, last month's patterns may already be stale.

**Online learning** updates model incrementally as each new data point (or small batch) arrives. Instead of learning from entire dataset at once, model sees one example, adjusts slightly, and moves on. In scikit-learn, `SGDClassifier` and `SGDRegressor` support this through `partial_fit()` — you can feed in new data without reloading old. Model carries forward what it learned and integrates new evidence on fly.

Deeper motivation isn't only efficiency. It's **concept drift** — phenomenon where relationship between features and target changes over time. Fraud model trained on 2022 patterns will miss 2024 fraud tactics. Online learning naturally adapts because recent examples have more influence than ancient ones. Some algorithms explicitly add forgetting mechanisms — exponential decay on older data, sliding windows, or adaptive learning rates that increase when model detects predictions are getting worse.

Tricky part is evaluation. Standard k-fold cross-validation assumes data points are independent and identically distributed, which streaming data violates (tomorrow's data depends on today's economy). **Prequential validation** (also called progressive validation) is online learning equivalent: for each new data point, first make prediction, then reveal true label and use error to update model. Test error is computed from predictions made *before* seeing answers. Honest evaluation for non-stationary data.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Prequential validation loop: a new application arrives, the model predicts, the true label arrives, the error is added to the running score, then the model updates with partial fit, and the loop repeats."><title>Prequential validation loop: a new application arrives, the model predicts, the true label arrives, the error is added to the running score, then the model updates with partial fit, and the loop repeats.</title><desc>Predict first, then learn: every error is scored before the model has seen that label.</desc>
<defs><marker id="b0507ja" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="10" width="140" height="40" rx="5"/>
<text class="s" x="240" y="34.2" text-anchor="middle">new point x</text>
<rect class="bxa" x="330" y="92" width="140" height="40" rx="5"/>
<text class="s" x="400" y="116.2" text-anchor="middle">predict ŷ</text>
<rect class="bx" x="170" y="174" width="140" height="40" rx="5"/>
<text class="s" x="240" y="198.2" text-anchor="middle">label y arrives</text>
<rect class="bxo" x="10" y="92" width="140" height="40" rx="5"/>
<text class="s" x="80" y="116.2" text-anchor="middle">score error</text>
<path class="la" d="M310,36 C360,40 400,60 400,90" marker-end="url(#b0507ja)"/>
<path class="la" d="M400,132 C400,170 360,190 312,194" marker-end="url(#b0507ja)"/>
<path class="la" d="M170,194 C120,190 80,170 80,134" marker-end="url(#b0507ja)"/>
<path class="la" d="M80,92 C80,60 120,40 168,34" marker-end="url(#b0507ja)"/>
<text class="s ac" x="240" y="140" text-anchor="middle">then partial_fit</text>
<text class="s m" x="240" y="116" text-anchor="middle">next point</text>
<text class="s m" x="240" y="250" text-anchor="middle">Score uses only predictions made before the answer.</text>
</svg>
<figcaption>Predict first, then learn: every error is scored before the model has seen that label.</figcaption>
</figure>

Formal framework for online learning introduces **regret** — cumulative difference between model's loss and loss of best fixed model in hindsight. Good online learning algorithm has sublinear regret, meaning it converges toward best fixed model over time even though it never retrains from scratch. If interviewer asks about online learning and you mention regret, you show understanding of theoretical foundation, not only `partial_fit()` API.

### The Interview Landmines

These "nice to know" topics have disproportionate number of gotchas in interviews with experienced practitioners. Here are ones I've seen trip people up most often.

**GLMs:** "Is logistic regression a GLM?" Yes. It's binomial family with logit link. Many people who use logistic regression daily don't realize it is special case of broader framework. Follow-up: "What's link function for Poisson regression?" Natural log — because exponentiating linear predictor guarantees positive count.

**Survival analysis:** "Can you drop censored observations from dataset?" No. This introduces survivorship bias. Censored observations contain real information — fact that someone survived up to time t constrains survival function. Dropping them biases model toward shorter survival times. This is single most common conceptual error in survival analysis.

**Calibration:** "Your random forest says 80% probability of default. Should you trust that number?" Not without checking calibration first. Random forests are notoriously poorly calibrated — they push predictions toward 0.5 because they average across trees. Gradient boosting tends toward overconfidence. Logistic regression is usually well-calibrated. Follow-up: "How would you fix it?" Platt scaling or isotonic regression, always on held-out data.

**Multi-label:** "Why not use softmax for multi-label classification?" Because softmax forces probabilities to sum to 1, enforcing mutual exclusivity. For multi-label problems you need sigmoid — each label gets independent probability. Using softmax for multi-label is like being told you can only pick one topping on pizza that allows unlimited toppings. Architecture is wrong at fundamental level.

**Quantile regression:** "Can 90th percentile prediction be lower than 50th percentile?" Yes — this is quantile crossing, and it happens when quantiles are fit independently. It is physically impossible but mathematically allowed. Knowing this problem exists, and that joint quantile models address it, shows depth.

**Online learning:** "How do you evaluate online learning model?" Not with k-fold cross-validation — that assumes i.i.d. data. Prequential validation: predict first, then update. One of those answers where knowing right evaluation strategy matters more than knowing model itself.

## Recall
1. What is the link function for Poisson regression, and why?
2. Why can you not drop censored observations or label them "no event"?
3. What is quantile crossing?
4. Which classifiers tend to be badly calibrated, and how do you fix it?
5. Why use sigmoid and not softmax for multi-label classification?
6. How do you evaluate an online learning model?

<details><summary>Answers</summary>

1. The natural log. The model exponentiates the linear predictor, so the predicted count is always positive.
2. Both add systematic bias. A censored observation still carries information (the borrower survived up to time t); dropping it biases the model toward shorter survival times.
3. Quantile models fit independently can cross, so the 90th percentile prediction ends up below the 50th percentile one. Joint quantile models prevent it.
4. Random Forests push predictions toward 0.5; gradient boosting and neural networks tend to be overconfident; SVMs do not output probabilities natively. Fix with Platt scaling or isotonic regression (`CalibratedClassifierCV`), always on held-out data.
5. Softmax forces probabilities to sum to 1, which enforces mutual exclusivity. Sigmoid gives each label an independent probability, so several labels can be on at once.
6. Prequential (progressive) validation: for each new point, predict first, then reveal the label and update.

</details>

## Related on BackpropBytes
- [143 — prereq: 03 Math › Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
