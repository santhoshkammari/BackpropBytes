# Monitoring & Observability

## Idea
A broken model still returns valid answers, so normal uptime checks miss it. This section shows how to detect drift, estimate accuracy without labels, alert well, test new models safely and debug at 2 AM.

## Picture
```mermaid
flowchart LR
    accTitle: Monitoring & Observability
    accDescr: Flowchart: Production traffic; Logs, metrics, traces; Drift checks PSI, KS test, KL divergence; Schema validation; Proxy performance CBPE, slice metrics; Alerts static plus CUSUM; ...
  A["Production traffic"] --> B["Logs, metrics, traces"]
  B --> C["Drift checks<br/>PSI, KS test, KL divergence"]
  B --> D["Schema validation"]
  B --> E["Proxy performance<br/>CBPE, slice metrics"]
  C --> F["Alerts<br/>static plus CUSUM"]
  D --> F
  E --> F
  F --> G["Investigation playbook"]
  G --> H["Retrain trigger"]
  H --> I["Shadow, then A/B<br/>champion vs challenger"]
```

Recommendation model shipped. Returned wrong predictions three straight weeks. No alert fired. No error log. No Slack message. API said 200 OK, JSON well-formed, uptime dashboard green. Meanwhile, model confidently suggested winter coats to July users — upstream feature pipeline silently sending stale data. Three weeks. Deploying a model and *monitoring* a model are different disciplines.

**Monitoring**: watching ML system post-deployment to detect unexpected behavior. **Observability**: broader ability to investigate *why* it misbehaved, using signals you recorded. Together: statistical drift detection to 2 AM investigation playbook. Roots in DevOps, but ML-specific layers — data drift, silent degradation, delayed ground truth — are challenges classical software monitoring never faced.

## The Silent Failure Problem

ShopFlow sells three products: headphones, notebook, coffee mug. Recommendation model picks which product to show first. Training: younger users → headphones, older → notebooks, mugs as fallback. Day-one accuracy: 78%.

Traditional software monitor checks: server up? Response under 200ms? Error rate below 1%? All three stay “yes” even if model recommends coffee mugs to every person on earth.

Fundamental asymmetry: broken model produces *valid outputs*. No stack trace for “wrong prediction.” No HTTP 500 for “world changed, model didn’t notice.” Model keeps returning valid JSON while business metric — actual purchases — quietly tanks.

Weather station analogy: traditional monitoring checks instruments are powered and transmitting. ML monitoring must also check if thermometer reads 35°C in January. Instruments work perfectly while producing nonsense. Gap between “system running?” and “system *right*?” — that’s where this section lives.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="The request goes through the model and returns valid JSON with 200 OK, and all uptime checks pass. Under that, the model recommends mugs to everyone and purchases fall, and nothing checks this."><title>The request goes through the model and returns valid JSON with 200 OK, and all uptime checks pass. Under that, the model recommends mugs to everyone and purchases fall, and nothing checks this.</title><desc>Uptime checks look at the server; nothing in them looks at whether the prediction is still correct.</desc>
<defs><marker id="b1506a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1506b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Running is not the same as right</text>
<text class="s ok" x="16" y="48">checked: server up · &lt; 200 ms · errors &lt; 1%</text>
<path class="lo" d="M16,56 H464"/>
<rect class="bx" x="16" y="72" width="100" height="40" rx="6"/>
<text x="66" y="97" text-anchor="middle">request</text>
<path class="ln" d="M116,92 H148" marker-end="url(#b1506a)"/>
<rect class="bxa" x="150" y="72" width="100" height="40" rx="6"/>
<text x="200" y="97" text-anchor="middle">model</text>
<path class="ln" d="M250,92 H282" marker-end="url(#b1506a)"/>
<rect class="bxo" x="284" y="72" width="180" height="40" rx="6"/>
<text class="s" x="374" y="96" text-anchor="middle">200 OK, valid JSON</text>
<path class="lw" d="M200,112 V146" marker-end="url(#b1506b)"/>
<rect class="bxw" x="100" y="148" width="200" height="40" rx="6"/>
<text class="s" x="200" y="172" text-anchor="middle">mugs for everyone</text>
<path class="lw" d="M300,168 H334" marker-end="url(#b1506b)"/>
<rect class="bxw" x="336" y="148" width="128" height="40" rx="6"/>
<text class="s" x="400" y="172" text-anchor="middle">purchases fall</text>
<path class="lw dash" d="M16,206 H464"/>
<text class="s wa" x="16" y="228">not checked: is the answer right?</text>
<text class="s m" x="16" y="256">Day-one accuracy 78%. Nothing tells you when it drops.</text>
</svg>
<figcaption>Uptime checks look at the server; nothing in them looks at whether the prediction is still correct.</figcaption>
</figure>

## The Three Faces of Drift

“Drift” sounds like one thing. Actually three distinct phenomena. Confusing them leads to wrong response.

### Covariate Shift — The Inputs Moved

Training data came from campaign targeting users aged 25–35. New campaign targets retirees: users now 55–70, region model barely saw. Relationship between age and preference unchanged (older users still prefer notebooks), but model never trained on this population. Extrapolation instead of interpolation.

Formal: input distribution P(X) changed; mapping P(Y|X) unchanged. That’s **covariate shift**. Model’s learned function still correct — trained on region it’s no longer seeing.

Concrete numbers: training avg user age 30, std 5. Production avg 62, std 8. Two distributions side by side:

```text
Training distribution:     [    ████████████    ]
                          20   25   30   35   40

Production distribution:                    [  ██████████████  ]
                                           50  55   62   70  75

Almost no overlap. The model is flying blind.
```

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Two bell curves of user age: training centred at 30 with spread 5, production centred at 62 with spread 8. They barely overlap."><title>Two bell curves of user age: training centred at 30 with spread 5, production centred at 62 with spread 8. They barely overlap.</title><desc>Production users sit almost entirely outside the age range the model trained on, so it must extrapolate.</desc>
<text class="h" x="16" y="22">Covariate shift: the inputs moved</text>
<path class="la" d="M40,189 L48,187 L55,185 L62,180 L70,174 L78,164 L85,151 L92,135 L100,117 L108,99 L115,84 L122,74 L130,70 L138,74 L145,84 L152,99 L160,117 L168,135 L175,151 L182,164 L190,174 L198,180 L205,185 L212,187 L220,189"/>
<path class="lw" d="M178,189 L190,188 L202,187 L214,184 L226,180 L238,174 L250,166 L262,156 L274,145 L286,133 L298,124 L310,117 L322,115 L334,117 L346,124 L358,133 L370,145 L382,156 L394,166 L406,174 L418,180 L430,184 L442,187 L454,188 L466,189"/>
<text class="s ac" x="130" y="46" text-anchor="middle">training</text>
<text class="s ac" x="130" y="62" text-anchor="middle">mean 30, sd 5</text>
<text class="s wa" x="322" y="88" text-anchor="middle">production</text>
<text class="s wa" x="322" y="104" text-anchor="middle">mean 62, sd 8</text>
<path class="ln" d="M30,190 H470"/>
<text class="s m" x="70" y="208" text-anchor="middle">20</text>
<text class="s m" x="130" y="208" text-anchor="middle">30</text>
<text class="s m" x="190" y="208" text-anchor="middle">40</text>
<text class="s m" x="250" y="208" text-anchor="middle">50</text>
<text class="s m" x="310" y="208" text-anchor="middle">60</text>
<text class="s m" x="370" y="208" text-anchor="middle">70</text>
<text class="s m" x="430" y="208" text-anchor="middle">80</text>
<text class="s m" x="470" y="224" text-anchor="end">user age</text>
<text class="s" x="16" y="252">P(X) moved. P(Y|X) is the same.</text>
</svg>
<figcaption>Production users sit almost entirely outside the age range the model trained on, so it must extrapolate.</figcaption>
</figure>

Fix: retrain with data covering new input distribution, or collect from underrepresented region. Old training data still useful — underlying relationship unchanged, just expanding coverage.

### Concept Drift — The Rules Changed

Same age distribution as training. Cultural shift happened — viral TikTok made mugs “cool” for twenty-somethings. Users aged 25 who always bought headphones now buy mugs. Same inputs, different correct answer.

P(X) untouched. P(Y|X) changed — mapping from features to correct label. That’s **concept drift**, scarier of the two. Old training data becomes actively misleading — encodes relationship that no longer exists.

Fix: retrain on *recent* data with fresh labels. Old data harmful, not helpful. May need shorter training window or time-based weighting.

### Prior Probability Shift — The Outcomes Moved

Neither demographics nor preferences changed, but BOGO promotion on notebooks pushed return rate from 5% to 25%. Distribution of outcomes P(Y) shifted. Model’s predictions as accurate as before, but *business impact* of each prediction changed. Model calibrated for 5% returns makes poor decisions in 25% return world.

That’s **prior probability shift** (also called label drift). Fix: recalibrate thresholds and decision boundaries. May not need to retrain at all — adjusting operating point can be enough.

**Why the distinction matters:** Teams waste a week retraining for what was prior probability shift — threshold adjustment fixes it in minutes. Others adjust thresholds when problem is concept drift — adjusting thermostat while house is on fire. Different diagnoses demand different treatments.

Covariate shift: measuring temperature in unfamiliar city — thermometer works, environment unfamiliar. Concept drift: laws of physics changed — reading correct, but what temperature *means* for people shifted. Prior probability shift: overall climate warming — instrument and physics fine, baseline expectation needs updating.

All three happen in production. Statistical tests tell you something moved. Judgment tells you which type it is.

## Measuring Drift from Scratch

Drift is dangerous. Need numbers, not feelings. Three statistical tools, starting with the most intuitive.

### Population Stability Index (PSI) — The Bin-and-Compare Approach

PSI formula looks like gibberish first time. Actually doing something straightforward.

1,000 training users, 500 production users. Question: did age distribution change?

Chop training ages into bins. Three bins:

```text
Bin         Training (1000 users)    Production (500 users)
18-25       300  (30%)               50   (10%)
26-35       500  (50%)               200  (40%)
36+         200  (20%)               250  (50%)
```

Bins defined from training data, applied to production. Proportions per bin: 30% vs 10%, 50% vs 40%, 20% vs 50%.

PSI: for each bin, how much did proportion change, weighted by surprise? Formula for single bin:

```text
PSI_bin = (actual% - expected%) × ln(actual% / expected%)
```

First bin (ages 18–25). Expected (training): 0.30. Actual (production): 0.10.

```text
PSI_bin1 = (0.10 - 0.30) × ln(0.10 / 0.30)
         = (-0.20) × ln(0.333)
         = (-0.20) × (-1.099)
         = 0.220
```

For the second bin (26–35): expected 0.50, actual 0.40.

```text
PSI_bin2 = (0.40 - 0.50) × ln(0.40 / 0.50)
         = (-0.10) × (-0.223)
         = 0.022
```

For the third bin (36+): expected 0.20, actual 0.50.

```text
PSI_bin3 = (0.50 - 0.20) × ln(0.50 / 0.20)
         = (0.30) × (0.916)
         = 0.275
```

Total PSI = 0.220 + 0.022 + 0.275 = **0.517**

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Grouped bars for three age bins. Training 30, 50, 20 percent; production 10, 40, 50 percent. Per-bin PSI 0.220, 0.022, 0.275. Total 0.517 lies in the retrain zone above 0.25."><title>Grouped bars for three age bins. Training 30, 50, 20 percent; production 10, 40, 50 percent. Per-bin PSI 0.220, 0.022, 0.275. Total 0.517 lies in the retrain zone above 0.25.</title><desc>The two bins that changed most give almost all of the PSI, and the total lands well past the 0.25 retrain line.</desc>
<text class="h" x="16" y="22">PSI, bin by bin</text>
<rect class="bxa" x="290" y="11" width="12" height="12"/><text class="s" x="308" y="22">training</text>
<rect class="bxw" x="388" y="11" width="12" height="12"/><text class="s" x="406" y="22">prod</text>
<path class="ln" d="M40,180 H460"/>
<rect class="bxa" x="70" y="108" width="36" height="72"/><text class="s" x="88" y="102" text-anchor="middle">30%</text>
<rect class="bxw" x="114" y="156" width="36" height="24"/><text class="s" x="132" y="150" text-anchor="middle">10%</text>
<rect class="bxa" x="210" y="60" width="36" height="120"/><text class="s" x="228" y="54" text-anchor="middle">50%</text>
<rect class="bxw" x="254" y="84" width="36" height="96"/><text class="s" x="272" y="78" text-anchor="middle">40%</text>
<rect class="bxa" x="350" y="132" width="36" height="48"/><text class="s" x="368" y="126" text-anchor="middle">20%</text>
<rect class="bxw" x="394" y="60" width="36" height="120"/><text class="s" x="412" y="54" text-anchor="middle">50%</text>
<text class="s" x="110" y="198" text-anchor="middle">age 18–25</text>
<text class="s" x="250" y="198" text-anchor="middle">age 26–35</text>
<text class="s" x="390" y="198" text-anchor="middle">age 36+</text>
<text class="s mono wa" x="110" y="220" text-anchor="middle">0.220</text>
<text class="s mono m" x="250" y="220" text-anchor="middle">0.022</text>
<text class="s mono wa" x="390" y="220" text-anchor="middle">0.275</text>
<text class="s m" x="16" y="220">PSI</text>
<text class="ac" x="16" y="252">total PSI = 0.517</text>
<rect class="bxo" x="40" y="266" width="70" height="22"/><text class="s" x="75" y="282" text-anchor="middle">similar</text>
<rect class="bx" x="110" y="266" width="105" height="22"/><text class="s" x="162" y="282" text-anchor="middle">investigate</text>
<rect class="bxw" x="215" y="266" width="245" height="22"/><text class="s" x="300" y="282" text-anchor="middle">retrain</text>
<path class="fa" d="M402,262 l-6,-10 h12 z"/>
<text class="s m" x="110" y="304" text-anchor="middle">0.1</text>
<text class="s m" x="215" y="304" text-anchor="middle">0.25</text>
<text class="s ac" x="402" y="304" text-anchor="middle">0.517</text>
<text class="s m" x="16" y="338">= KL(train‖prod) 0.258 + KL(prod‖train) 0.259</text>
</svg>
<figcaption>The two bins that changed most give almost all of the PSI, and the total lands well past the 0.25 retrain line.</figcaption>
</figure>

Well above 0.25 threshold (from credit risk industry). Distribution drifted significantly.

When actual = expected: difference zero, log ratio zero, PSI contributes nothing. When they diverge: both grow, amplifying signal. ln(actual/expected) borrowed from information theory — PSI is symmetrized version of **Kullback-Leibler divergence**.

In code:

```python
import numpy as np

def compute_psi(expected, actual, bins=10):
    # Define bin edges from the expected (training) data
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf

    # Count proportions in each bin (add tiny epsilon to avoid log(0))
    exp_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected) + 1e-6
    act_pct = np.histogram(actual, bins=breakpoints)[0] / len(actual) + 1e-6

    # The PSI formula: sum of (actual - expected) * ln(actual / expected)
    return np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
```

`np.percentile` creates bin edges from training data using quantiles — each bin has roughly equal expected counts. `1e-6` epsilon prevents division by zero. Final line: formula vectorized across all bins.

Standard thresholds:

| **PSI Value** | **What It Means** | **What To Do** |
|---|---|---|
| < 0.1 | Distributions are similar | No action needed |
| 0.1 – 0.25 | Moderate shift detected | Investigate, consider retraining |
| > 0.25 | Significant shift | Model is out of distribution — retrain |

PSI: simple to explain, works for continuous and categorical data, single interpretable number. Limitation: bin count matters, no p-value — no statistical confidence, no “significant at 5% level.” For that, need proper statistical test.

### The Kolmogorov-Smirnov Test — Maximum Distance Between Distributions

PSI gives score. **Kolmogorov-Smirnov test** (KS test) gives verdict. Nonparametric — no assumptions about distribution shape.

Geometric idea: take both samples, sort, compute **cumulative distribution functions** (CDFs). CDF answers: “what fraction of data falls below this value?” Find point where two CDFs farthest apart. That maximum gap is the KS statistic.

Training CDF climbs steeply 25–35 (most training users). Production CDF climbs steeply 36–65. Around age 35: training CDF at 0.80, production CDF at 0.45. Gap of 0.35 is the KS statistic.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Two cumulative distribution curves over age. At age 35 the training curve is at 0.80 and the production curve at 0.45. The largest vertical gap, 0.35, is the KS statistic."><title>Two cumulative distribution curves over age. At age 35 the training curve is at 0.80 and the production curve at 0.45. The largest vertical gap, 0.35, is the KS statistic.</title><desc>Both curves climb from 0 to 1; the KS test measures the widest vertical gap between them, here 0.35 at age 35.</desc>
<text class="h" x="16" y="22">KS statistic: the biggest gap between CDFs</text>
<line class="gr" x1="60" y1="50" x2="460" y2="50"/>
<line class="gr" x1="60" y1="135" x2="460" y2="135"/>
<path class="ln" d="M60,44 V220 H464"/>
<text class="s m" x="52" y="54" text-anchor="end">1</text>
<text class="s m" x="52" y="139" text-anchor="end">0.5</text>
<text class="s m" x="52" y="224" text-anchor="end">0</text>
<path class="la" d="M60,220 L114,203 L152,144 L191,84 L229,62 L306,50 L460,50"/>
<path class="lw" d="M60,220 L114,206 L152,178 L191,144 L229,115 L306,87 L422,50 L460,50"/>
<path class="ln" d="M191,84 V144"/>
<path class="ln" d="M186,84 h10 M186,144 h10"/>
<text class="s ac" x="184" y="80" text-anchor="end">0.80</text>
<text class="s wa" x="200" y="172">0.45</text>
<path class="ln dash" d="M195,112 L262,166"/><text class="s" x="264" y="180">gap 0.35 = KS statistic</text>
<text class="s ac" x="240" y="46">training</text>
<text class="s wa" x="370" y="96">production</text>
<text class="s m" x="75" y="240" text-anchor="middle">20</text>
<text class="s m" x="191" y="240" text-anchor="middle">35</text>
<text class="s m" x="306" y="240" text-anchor="middle">50</text>
<text class="s m" x="422" y="240" text-anchor="middle">65</text>
<text class="s m" x="464" y="258" text-anchor="end">age</text>
<text class="s m" x="16" y="270">share of users below this age</text>
</svg>
<figcaption>Both curves climb from 0 to 1; the KS test measures the widest vertical gap between them, here 0.35 at age 35.</figcaption>
</figure>

```python
from scipy import stats
import numpy as np

# Simulate our ShopFlow age distributions
training_ages = np.random.normal(30, 5, 1000)
production_ages = np.random.normal(62, 8, 500)

ks_statistic, p_value = stats.ks_2samp(training_ages, production_ages)
# ks_statistic ≈ 0.99, p_value ≈ 0.0 (extremely significant)
```

`stats.ks_2samp` returns two things: `ks_statistic` (maximum CDF gap, 0–1) and `p_value` (“if samples came from same distribution, how likely is gap this large?”). Tiny p-value: drift is real.

KS test: best for continuous features, no shape assumptions. Blind spot: huge sample sizes flag tiny, meaningless shifts as “statistically significant.” Always pair statistical significance with practical significance — check if magnitude large enough to hurt model.

### KL Divergence — How Much Information Did You Lose?

Information theory approach. **Kullback-Leibler divergence** asks: if I built encoding scheme optimized for distribution P, how many extra bits wasted encoding data from distribution Q?

Model learned to be efficient recognizing users from training distribution — carved decision boundaries assuming 50% in 26–35 range. When production shifts those proportions, model’s internal “encoding” is wasteful. KL divergence quantifies that waste.

```python
import numpy as np

def kl_divergence(p, q):
    """KL(P || Q): extra bits needed when using Q to encode P."""
    # Both must be proper probability distributions (sum to 1)
    # Add epsilon to avoid log(0)
    p = np.array(p) + 1e-10
    q = np.array(q) + 1e-10
    return np.sum(p * np.log(p / q))

# ShopFlow age bins: training vs production proportions
training_props = [0.30, 0.50, 0.20]
production_props = [0.10, 0.40, 0.50]

kl_train_to_prod = kl_divergence(training_props, production_props)
kl_prod_to_train = kl_divergence(production_props, training_props)
# These two numbers are DIFFERENT — KL is asymmetric
```

Asymmetry is key: KL(P||Q) ≠ KL(Q||P). “How surprised is training by production” ≠ “how surprised is production by training.” PSI sums KL in both directions — symmetric, doesn’t depend on which distribution is “reference.”

Catch: KL divergence undefined when Q has zero probability where P has nonzero probability (log of infinity). Fix: smooth both distributions with small epsilon, or use **Jensen-Shannon divergence** (average of KL both directions, always finite).

### When to Use Which

Mental model:

| **Method** | **Best For** | **Gives You** | **Watch Out For** |
|---|---|---|---|
| PSI | Business reporting, stakeholder dashboards | Single interpretable number | Depends on bin count; no p-value |
| KS test | Continuous features, statistical rigor | Statistic + p-value | Overly sensitive at large sample sizes |
| KL divergence | Information-theoretic analysis, model internals | Divergence score in nats/bits | Asymmetric; undefined when bins are empty |

Many teams run all three. PSI on stakeholder dashboard. KS tests feed alerting. KL divergence in deep-dive notebooks. Different lenses, same question: did data move?

Statistical tests don’t catch **schema drift** — structural, not statistical: column renamed, new enum value appeared, field now has nulls. Usually caused by upstream engineer refactoring event logging without telling you. Defense: validation checks that run *before* model ever sees data.

```python
def validate_schema(df, expected):
    """Structural data checks — run BEFORE inference."""
    issues = []
    for col, rules in expected.items():
        if col not in df.columns:
            issues.append(f"Missing column: {col}")
            continue
        null_rate = df[col].isnull().mean()
        if null_rate > rules.get("max_null_rate", 0.01):
            issues.append(f"{col}: null rate {null_rate:.1%} exceeds limit")
        if "allowed_values" in rules:
            unexpected = set(df[col].dropna().unique()) - set(rules["allowed_values"])
            if unexpected:
                issues.append(f"{col}: unexpected values {unexpected}")
    return issues
```

Walks each expected column: exists? null rate within bounds? categorical values in allowed set? Catches class of problems statisticians call “bugs not drift” — causes ~40% of production ML incidents.

Short version: monitor input distributions with PSI or KS tests, validate schema before every inference batch, know that drift type determines response (retrain, recalibrate, or collect new data).

Detection is half the story. Drift type determines what to do, how to test replacement safely, how to investigate 2 AM incident.

## Performance Monitoring Without Ground Truth

Uncomfortable truth: can’t compute accuracy in real time without ground truth. ShopFlow recommendation: won’t know if correct until user buys or doesn’t — minutes to days later. Loan default prediction: months. Long-term health outcomes: years.

Two-layer strategy. Like doctor’s checkup: layer one is vital signs — temperature, heart rate. Don’t tell you the disease, but abnormal means something wrong. Layer two is lab results taking days — definitive diagnosis.

**Layer one — proxy signals (real-time):** Track output distribution. Model’s avg confidence changing? Predicting one class more often? Features drifting? None confirm model is wrong, but changes warrant investigation — vital signs.

**Layer two — true metrics (delayed):** When ground truth arrives, compute accuracy, precision, recall, AUC. Backfill dashboards. Trigger retroactive alerts if numbers bad.

Clever bridging technique from NannyML: **Confidence-Based Performance Estimation (CBPE)**. During validation (have labels), learn relationship between model’s confidence and actual accuracy. “90% confidence → correct 87% of time.” In production, use calibration curve to estimate performance from confidence scores alone.

```python
import numpy as np

def estimate_accuracy_cbpe(confidences, calibration_map):
    """
    Estimate accuracy without ground truth using CBPE.
    calibration_map: dict mapping confidence bins to historical accuracy.
    Example: {0.5: 0.52, 0.6: 0.61, 0.7: 0.73, 0.8: 0.82, 0.9: 0.91}
    """
    bins = sorted(calibration_map.keys())
    estimated_correct = 0
    for conf in confidences:
        # Find the closest calibration bin
        closest_bin = min(bins, key=lambda b: abs(b - conf))
        estimated_correct += calibration_map[closest_bin]
    return estimated_correct / len(confidences)
```

Takes batch of production confidence scores, maps each to historically observed accuracy. Result: estimate of current model performance without labels.

Critical assumption: calibration relationship must hold in production. Concept drift breaks CBPE — model stays confident but is wrong. CBPE works for covariate shift (model less confident in unfamiliar regions), breaks for concept drift.

Slice metrics. Aggregate numbers hide disasters. ShopFlow’s 78% overall could be 95% for returning users and 40% for new users. Or 90% desktop, 55% mobile. Aggregate looks fine. One segment on fire. Monitor every dimension: geography, device, user cohort, time of day, traffic source.

## Alerting That Doesn’t Destroy Your Sanity

50 alerts per day, 48 false positives. Within two weeks everyone ignores all 50. Real incident — feature pipeline silently dropping values — came in at alert 49. Nobody looked for three days.

Alert fatigue = boy who cried wolf. Solution: not fewer checks — severity architecture that respects team attention.

Two threshold types work together. **Static thresholds**: absolute floor — “if accuracy drops below 0.70, wake someone up.” Catches catastrophic failures fast. Misses gradual decline. ShopFlow accuracy could decay 0.78 → 0.72 over six weeks and never trigger.

**Statistical change detection** catches slow bleed. Asks: “is this week’s performance statistically different from trailing four-week average?” **CUSUM** (Cumulative Sum Control Chart) and **Page-Hinkley test** accumulate small deviations, fire when cumulative evidence exceeds threshold.

Use both. Static for “building on fire.” Statistical for “something slowly getting worse.” Different urgencies, different channels.

```python
class CUSUMDetector:
    """Cumulative sum change-point detector for streaming metrics."""
    def __init__(self, threshold=5.0, drift_rate=0.5):
        self.threshold = threshold
        self.drift_rate = drift_rate
        self.pos_cusum = 0
        self.neg_cusum = 0

    def update(self, value, expected_mean):
        self.pos_cusum = max(0, self.pos_cusum + value - expected_mean - self.drift_rate)
        self.neg_cusum = max(0, self.neg_cusum - value + expected_mean - self.drift_rate)

        if self.pos_cusum > self.threshold:
            self.pos_cusum = 0
            return "upward_shift"
        if self.neg_cusum > self.threshold:
            self.neg_cusum = 0
            return "downward_shift"
        return None
```

`drift_rate` controls sensitivity — how much deviation tolerated before accumulating evidence. `threshold` controls how much accumulated evidence triggers alert. Start with defaults, calibrate against historical data. More than two false alerts per week: increase threshold. Real incidents slipping through: decrease it.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: accuracy slides from 0.78 to 0.72 over six weeks and never crosses the static floor at 0.70. Bottom: the CUSUM sum of small drops climbs, crosses its threshold around week four and fires an alert, then resets."><title>Top: accuracy slides from 0.78 to 0.72 over six weeks and never crosses the static floor at 0.70. Bottom: the CUSUM sum of small drops climbs, crosses its threshold around week four and fires an alert, then resets.</title><desc>Accuracy decays too slowly to hit the static floor, but CUSUM adds up the small drops and fires.</desc>
<text class="h" x="16" y="22">Slow bleed: static floor vs CUSUM</text>
<line class="gr" x1="70" y1="67" x2="460" y2="67"/>
<path class="ln" d="M70,44 V150 H462"/>
<text class="s m" x="62" y="71" text-anchor="end">0.78</text>
<text class="s m" x="62" y="137" text-anchor="end">0.70</text>
<path class="la" d="M70,67 L101,64 L133,70 L165,68 L197,76 L228,74 L260,85 L292,83 L323,94 L355,92 L387,106 L418,103 L450,117"/>
<text class="s ac" x="450" y="104" text-anchor="end">0.72</text>
<path class="lw dash" d="M70,133 H460"/>
<text class="s wa" x="90" y="126">static floor: never fires</text>
<text class="s m" x="70" y="166" text-anchor="middle">week 0</text>
<text class="s m" x="260" y="166" text-anchor="middle">3</text>
<text class="s m" x="450" y="166" text-anchor="middle">6</text>
<text class="h" x="16" y="200">CUSUM: sum of small drops</text>
<path class="ln" d="M70,212 V300 H462"/>
<path class="lo dash" d="M70,232 H460"/>
<text class="s ok" x="460" y="226" text-anchor="end">threshold</text>
<path class="la" d="M70,300 L133,298 L197,290 L260,276 L323,256 L348,232"/>
<path class="ln dash" d="M348,232 V300"/>
<path class="la" d="M348,300 L387,292 L450,272"/>
<circle class="fo" cx="348" cy="232" r="6"/>
<text class="s ok" x="340" y="220" text-anchor="end">alert</text>
<text class="s m" x="462" y="318" text-anchor="end">reset, keep summing</text>
</svg>
<figcaption>Accuracy decays too slowly to hit the static floor, but CUSUM adds up the small drops and fires.</figcaption>
</figure>

Structure alerts into tiers. Critical: page on-call (accuracy catastrophically below floor, serving errors above 5%, all-nulls in required feature). Warning: Slack channel for investigation within hours (significant PSI, confidence distribution shift). Info: weekly dashboard review (minor drift, new categorical values). Hierarchy keeps pager sacred — when it fires, people respond.

## Shadow Mode and the Champion-Challenger Pattern

Drift detected. Model retrained. Now need to deploy. But how to know it’s actually better in production, not just better on validation data?

Weather station: before replacing thermometer, run old and new side by side comparing against reference. **Shadow mode** does same for ML models.

Deployed model = **champion**. New candidate = **challenger**. Shadow mode: every request processed by both. Champion’s predictions go to users, affect outcomes. Challenger’s predictions logged, thrown away — affect nothing. Both see identical inputs, compare after the fact.

```python
def serve_with_shadow(request, champion_model, challenger_model):
    # Champion serves the real response
    champion_pred = champion_model.predict(request.features)

    # Challenger runs in shadow — its output is logged, not used
    challenger_pred = challenger_model.predict(request.features)

    log_shadow_comparison(
        request_id=request.id,
        champion_prediction=champion_pred,
        challenger_prediction=challenger_pred,
        timestamp=time.time(),
    )
    # Only the champion's prediction reaches the user
    return champion_pred
```

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Each request goes to both models. The champion's answer goes to the user. The challenger's answer goes only to a shadow log together with the champion's. Later, with labels, the challenger is promoted if it wins and passes guardrails."><title>Each request goes to both models. The champion's answer goes to the user. The challenger's answer goes only to a shadow log together with the champion's. Later, with labels, the challenger is promoted if it wins and passes guardrails.</title><desc>Both models see the same input, but only the champion's prediction reaches the user; the challenger's is only logged.</desc>
<defs><marker id="b1506c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1506d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Shadow mode: two models, one answer used</text>
<rect class="bx" x="16" y="112" width="100" height="44" rx="6"/>
<text x="66" y="139" text-anchor="middle">request</text>
<path class="la" d="M116,124 L168,82" marker-end="url(#b1506d)"/>
<path class="ln" d="M116,144 L168,186" marker-end="url(#b1506c)"/>
<rect class="bxa" x="170" y="50" width="140" height="44" rx="6"/>
<text x="240" y="77" text-anchor="middle">champion</text>
<rect class="bx dash" x="170" y="174" width="140" height="44" rx="6"/>
<text x="240" y="201" text-anchor="middle">challenger</text>
<path class="la" d="M310,72 H348" marker-end="url(#b1506d)"/>
<rect class="bxo" x="350" y="50" width="114" height="44" rx="6"/>
<text x="407" y="77" text-anchor="middle">user</text>
<path class="ln dash" d="M290,94 L360,172" marker-end="url(#b1506c)"/>
<path class="ln" d="M310,196 H348" marker-end="url(#b1506c)"/>
<rect class="bx" x="350" y="174" width="114" height="44" rx="6"/>
<text x="407" y="201" text-anchor="middle">shadow log</text>
<text class="s m" x="16" y="250">later, when labels arrive:</text>
<text class="s ok" x="16" y="272">challenger wins + guardrails pass → promote</text>
</svg>
<figcaption>Both models see the same input, but only the champion's prediction reaches the user; the challenger's is only logged.</figcaption>
</figure>

After enough data and labels arrive, compare both. Challenger consistently wins on primary metric and doesn’t degrade guardrails (latency, error rate, fairness) → promote to champion.

Shadow mode: zero-risk. Users never see challenger output. Cost: running two models per request. Cheap for ShopFlow recommendation; for LLM inference, shadow on sampled subset instead.

Blind spot: can’t measure *behavioral* differences — effects only manifest when users see prediction. Challenger recommends different products → different browsing, different purchases. Shadow tells you “challenger would have predicted X,” not what would have happened if user saw X. For that, need real experiment.

## A/B Testing ML Models — The Traps Nobody Warns You About

A/B testing button color: split users, measure click-through, run t-test. A/B testing ML models has traps.

ShopFlow tests v2 vs v1: split users 50/50. Standard so far. Here’s where it gets uncomfortable.

**Trap 1 — Network effects.** v2 aggressively recommending headphones might deplete stock, affecting v1 users who would have bought headphones. Treatments aren’t isolated. Marketplaces, ad auctions, social platforms — interference real, makes results meaningless. Defense: split by isolated units (geographic regions, time periods) not individual users.

**Trap 2 — Delayed outcomes.** ShopFlow’s real metric: “purchase within 7 days.” Experiment must run at least 7 days after last user assignment before computing results. Peeking early and stopping when results look good inflates false positive rate. **Peeking problem**: endemic in ML A/B tests with long feedback loops.

**Trap 3 — Multiple metrics.** Testing purchase rate, revenue, latency, satisfaction simultaneously at 5% significance → ~19% chance of at least one false positive. **Bonferroni correction**: divide significance threshold by number of tests, α = 0.05/4 = 0.0125 per metric.

Non-negotiable: **deterministic assignment**. Same user must always see same model variant, regardless of server. Hash-based assignment:

```python
import hashlib

def assign_variant(experiment_id, user_id, control_pct=0.50):
    """Deterministic, reproducible variant assignment."""
    raw = f"{experiment_id}:{user_id}".encode()
    hash_val = int(hashlib.sha256(raw).hexdigest(), 16)
    bucket = (hash_val % 10000) / 10000
    return "control" if bucket < control_pct else "treatment"
```

Same assignment every time for same user and experiment. SHA-256 distributes users uniformly. No database lookups, no state, works across distributed servers.

Define **guardrail metrics** before experiment starts. Metrics you refuse to degrade even if primary metric improves. ShopFlow guardrails: p99 latency below 200ms, error rate below 1%, no demographic group’s purchase rate drops more than 5%. Any guardrail fails → experiment fails, regardless of primary metric gain.

## Retraining Triggers — When to Pull the Lever

Drift detected. Performance degrading. When to retrain? Too early: waste compute on normal fluctuation. Too late: users suffer bad predictions. Calibration problem — no universal answer, but patterns exist.

**Time-based triggers**: retrain every week/month/quarter. Easy (cron job), guarantees freshness. Retrain when nothing changed; fail to retrain when something changes between runs.

**Performance-based triggers**: fire when metric drops below threshold — “retrain if weekly accuracy < 0.85.” More responsive, but requires ground truth labels — often delayed.

**Drift-based triggers**: fire when statistical tests detect significant distribution change — “retrain if PSI > 0.25 or KS test p < 0.001.” No ground truth needed, fires immediately. Risk: false alarms from natural variation.

**Volume-based triggers**: fire after accumulating enough new data — “retrain after 100,000 new labeled examples.” Ensures sufficient training data, ignores whether data actually changed.

Robust approach: combine multiple triggers. ShopFlow: monthly scheduled baseline + immediate retrain when PSI > 0.25 on any top-5 feature + retrain within a week when weekly accuracy < 0.75 (once delayed labels arrive).

```python
class RetrainingDecision:
    """Combine multiple signals to decide when to retrain."""
    def __init__(self, max_age_days=30, psi_threshold=0.25,
                 accuracy_floor=0.75, min_new_samples=10000):
        self.max_age_days = max_age_days
        self.psi_threshold = psi_threshold
        self.accuracy_floor = accuracy_floor
        self.min_new_samples = min_new_samples

    def should_retrain(self, model_age_days, max_feature_psi,
                       current_accuracy, new_sample_count):
        reasons = []
        if model_age_days > self.max_age_days:
            reasons.append(f"Model is {model_age_days} days old")
        if max_feature_psi > self.psi_threshold:
            reasons.append(f"Feature PSI {max_feature_psi:.3f} exceeds threshold")
        if current_accuracy is not None and current_accuracy < self.accuracy_floor:
            reasons.append(f"Accuracy {current_accuracy:.3f} below floor")

        should = len(reasons) > 0 and new_sample_count >= self.min_new_samples
        return should, reasons
```

`min_new_samples` guard: don’t retrain when insufficient fresh data. Function returns decision and reasons — log why you retrained. Audit these decisions later.

## The Observability Stack — Logs, Metrics, Traces for ML

Monitoring: predefined checks against known questions. Observability: broader capability — answer questions you didn’t anticipate. “Why did predictions for Brazilian users flip Tuesday?” No alert for that specific scenario, but solid observability stack lets you investigate after the fact.

Three pillars, settled on years ago: **logs**, **metrics**, **traces**. Apply to ML with adaptations. Weather station: logs are detailed journal entries, metrics are time-series charts, traces are end-to-end timeline for single measurement.

### Logs — What to Capture for Every Prediction

What to never skip logging:

```python
import json, time, uuid

def log_prediction(model_version, features, prediction, confidence, metadata=None):
    """Structured prediction log — your future debugging self will thank you."""
    return {
        "prediction_id": str(uuid.uuid4()),
        "timestamp": time.time(),
        "model_version": model_version,

        # Input snapshot — you WILL need this for debugging
        "features": features,
        "feature_hash": hashlib.md5(
            json.dumps(features, sort_keys=True).encode()
        ).hexdigest(),

        # Output details
        "prediction": prediction,
        "confidence": confidence,

        # Context for investigation
        "latency_ms": None,  # filled by serving layer
        "user_id": metadata.get("user_id") if metadata else None,
        "request_source": metadata.get("source") if metadata else None,
        "experiment_variant": metadata.get("variant") if metadata else None,
    }
```

`prediction_id`: correlation key — ties prediction to downstream outcomes and debug sessions. `model_version`: which model made call (critical during A/B tests or shadow deployments). `features`: input snapshot — without it, can’t reproduce bad prediction three weeks later. `feature_hash`: compact fingerprint for deduplication.

Storage cost: logging every feature vector for every prediction gets expensive at scale. If constrained, log hash and store full feature vectors in time-limited queryable store (90-day TTL on columnar database). Hash lets you find matching records when needed.

### Metrics — The Time-Series Dashboard Layer

Metrics: aggregated numbers tracked over time. Essential ones for ML serving:

```python
from prometheus_client import Histogram, Counter, Gauge

# How long each prediction takes
PRED_LATENCY = Histogram(
    "ml_prediction_seconds", "Inference latency",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

# How many predictions we serve, broken down by class
PRED_COUNTER = Counter(
    "ml_predictions_total", "Predictions served",
    ["model_version", "predicted_class"]
)

# Current PSI score for each feature
DRIFT_PSI = Gauge(
    "ml_feature_psi", "PSI score per feature",
    ["feature_name"]
)
```

`Histogram` tracks full latency distribution (not average — averages hide tail behavior). `Counter` tracks prediction volume and class distribution — if model suddenly predicts one class 90% of time, visible here. `Gauge` for PSI makes drift scores visible on Grafana and alertable via Prometheus rules.

### Traces — Following a Prediction Through the System

Single prediction at ShopFlow touches: API gateway, feature store lookup, preprocessing, model inference, post-processing with business rules, response serializer. Latency spikes — which stage?

```python
from opentelemetry import trace

tracer = trace.get_tracer("shopflow-ml")

def predict_with_tracing(request):
    with tracer.start_as_current_span("ml-prediction") as parent:

        with tracer.start_as_current_span("feature-retrieval"):
            features = fetch_features(request.user_id)

        with tracer.start_as_current_span("preprocessing"):
            tensor = preprocess(features)

        with tracer.start_as_current_span("model-inference"):
            raw_output = model(tensor)

        with tracer.start_as_current_span("postprocessing"):
            result = apply_business_rules(raw_output)

        parent.set_attribute("model.version", MODEL_VERSION)
        parent.set_attribute("model.confidence", float(result.confidence))
        return result
```

Each `start_as_current_span` creates timed segment. Spans nest — “feature-retrieval” appears as child of “ml-prediction.” Ship to Jaeger or Tempo: visual timeline per request. “Predictions slow today” → pull trace view, immediately see bottleneck: feature store, model, or business rules.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="A trace timeline. The parent span ml-prediction covers four child spans in order: feature-retrieval, preprocessing, model-inference and postprocessing. In this example, feature-retrieval is the longest bar."><title>A trace timeline. The parent span ml-prediction covers four child spans in order: feature-retrieval, preprocessing, model-inference and postprocessing. In this example, feature-retrieval is the longest bar.</title><desc>Nested spans show where one request spent its time, so the slow stage stands out at a glance.</desc>
<text class="h" x="16" y="22">One trace, as a timeline (example)</text>
<text class="s" x="16" y="58">ml-prediction</text>
<rect class="bxa" x="160" y="44" width="290" height="20" rx="3"/>
<text class="s" x="28" y="92">feature-retrieval</text>
<rect class="bxw" x="160" y="78" width="140" height="20" rx="3"/>
<text class="s" x="28" y="126">preprocessing</text>
<rect class="bx" x="300" y="112" width="30" height="20" rx="3"/>
<text class="s" x="28" y="160">model-inference</text>
<rect class="bx" x="330" y="146" width="80" height="20" rx="3"/>
<text class="s" x="28" y="194">postprocessing</text>
<rect class="bx" x="410" y="180" width="40" height="20" rx="3"/>
<path class="ln" d="M160,210 H462"/>
<text class="s m" x="462" y="226" text-anchor="end">time →</text>
<text class="s wa" x="225" y="226" text-anchor="middle">longest bar = bottleneck</text>
</svg>
<figcaption>Nested spans show where one request spent its time, so the slow stage stands out at a glance.</figcaption>
</figure>

Three pillars connect via shared identifiers. `prediction_id` from logs matches trace ID from OpenTelemetry, labels Prometheus metrics. Dashboard shows latency spike (metrics) → click through to traces for that window, identify slow span → search logs for prediction IDs to see features involved. Cross-pillar navigation turns monitoring data into debugging power.

## Debugging Production Models — The Investigation Playbook

2 AM. Alert fires. ShopFlow recommendation accuracy dropped 78% → 52% over last 6 hours. Playbook in order — each step resolves issue or narrows search space.

**First: infrastructure or model?** Check latency, error rates, CPU/memory, pod health. Serving container out of memory and crashing — ops problem, not ML. Weather station: check if thermometer is plugged in before questioning readings.

**Second: data problem?** Run schema validation. Check null rates, feature distributions, PSI scores. ~40% of “model problems” are data pipeline problems: upstream column renamed, third-party API changed format, feature store cache expired. Highest hit rate, least glamorous check.

**Third: specific segment?** Slice accuracy by every dimension — country, device, user cohort, time, traffic source. 52% overall but 78% desktop and 15% mobile → blast radius dramatically narrowed. Segment tells you where to look next.

**Fourth: when did it start?** Plot metric over time, find inflection point. Overlay deployments, pipeline runs, upstream changes, external events. Accuracy dropped at 8 PM, pipeline ran at 7:45 PM — not coincidence.

**Fifth: can you reproduce it?** Pull production examples where model was wrong. Run through model locally with exact same feature values. If features were logged: straightforward. If not — this is when you promise to start logging them.

```python
def investigate(predictions_log, bad_period, good_period):
    """Automated first-pass: compare bad period against a known-good baseline."""
    bad = predictions_log.query(f"timestamp.between('{bad_period[0]}', '{bad_period[1]}')")
    good = predictions_log.query(f"timestamp.between('{good_period[0]}', '{good_period[1]}')")

    report = {}

    # Has the prediction distribution shifted?
    from scipy import stats
    report["prediction_shift"] = stats.ks_2samp(
        good["prediction"], bad["prediction"]
    )

    # Which features drifted?
    feature_cols = [c for c in bad.columns if c.startswith("feat_")]
    report["drifted_features"] = {
        col: stats.ks_2samp(good[col].dropna(), bad[col].dropna())
        for col in feature_cols
        if stats.ks_2samp(good[col].dropna(), bad[col].dropna()).pvalue < 0.01
    }

    # Which segments are worst?
    for seg in ["country", "device", "source"]:
        if seg in bad.columns:
            report[f"segment_{seg}"] = bad.groupby(seg)["correct"].mean().to_dict()

    return report
```

Automates first-pass investigation: compares prediction distribution, identifies drifted features, breaks down accuracy by segment. Won’t solve problem — still requires judgment — but saves 20 minutes of manual slicing at 2 AM when brain runs at half capacity.

**Production ML incident breakdown:** ~40% data pipeline problems, ~25% upstream schema/feature changes, ~20% genuine drift, ~15% infrastructure. Start with data — not a guess, playing the odds.

<figure class="dg">
<svg viewBox="0 0 480 404" role="img" aria-label="Five checks in order: infrastructure or model, data problem, one segment, when it started, reproduce it. Below, a bar splits incidents: 40 percent data pipeline, 25 percent schema or feature change, 20 percent drift, 15 percent infrastructure."><title>Five checks in order: infrastructure or model, data problem, one segment, when it started, reproduce it. Below, a bar splits incidents: 40 percent data pipeline, 25 percent schema or feature change, 20 percent drift, 15 percent infrastructure.</title><desc>Go from cheap checks to deep ones; the data checks come early because data causes the most incidents.</desc>
<defs><marker id="b1506e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">2 AM playbook: check in this order</text>
<rect class="bx" x="16" y="36" width="448" height="38" rx="6"/>
<text x="28" y="60">1. infra or model?</text><text class="s m" x="452" y="60" text-anchor="end">latency, errors, pods</text>
<path class="ln" d="M40,74 V84" marker-end="url(#b1506e)"/>
<rect class="bxa" x="16" y="86" width="448" height="38" rx="6"/>
<text x="28" y="110">2. data problem?</text><text class="s m" x="452" y="110" text-anchor="end">schema, nulls, PSI</text>
<path class="ln" d="M40,124 V134" marker-end="url(#b1506e)"/>
<rect class="bx" x="16" y="136" width="448" height="38" rx="6"/>
<text x="28" y="160">3. one segment?</text><text class="s m" x="452" y="160" text-anchor="end">slice: device, country</text>
<path class="ln" d="M40,174 V184" marker-end="url(#b1506e)"/>
<rect class="bx" x="16" y="186" width="448" height="38" rx="6"/>
<text x="28" y="210">4. when did it start?</text><text class="s m" x="452" y="210" text-anchor="end">overlay deploys, runs</text>
<path class="ln" d="M40,224 V234" marker-end="url(#b1506e)"/>
<rect class="bx" x="16" y="236" width="448" height="38" rx="6"/>
<text x="28" y="260">5. can you reproduce?</text><text class="s m" x="452" y="260" text-anchor="end">rerun logged features</text>
<text class="h" x="16" y="308">What incidents turn out to be</text>
<rect class="bxa" x="16" y="320" width="179" height="28"/><text class="s" x="105" y="339" text-anchor="middle">40%</text>
<rect class="bxw" x="195" y="320" width="112" height="28"/><text class="s" x="251" y="339" text-anchor="middle">25%</text>
<rect class="bx" x="307" y="320" width="90" height="28"/><text class="s" x="352" y="339" text-anchor="middle">20%</text>
<rect class="bx" x="397" y="320" width="67" height="28"/><text class="s" x="430" y="339" text-anchor="middle">15%</text>
<text class="s" x="105" y="368" text-anchor="middle">data pipeline</text>
<text class="s" x="251" y="368" text-anchor="middle">schema change</text>
<text class="s" x="352" y="368" text-anchor="middle">drift</text>
<text class="s" x="430" y="368" text-anchor="middle">infra</text>
<text class="s m" x="16" y="396">Start with data: it is the most likely cause.</text>
</svg>
<figcaption>Go from cheap checks to deep ones; the data checks come early because data causes the most incidents.</figcaption>
</figure>

## Choosing Your Tools

Tool landscape crowded. Honest assessment after working with several:

**Evidently AI**: open-source, Python-native, interactive reports. Fastest path from zero monitoring to useful drift dashboard. Best for batch monitoring, notebook exploration, full control without SaaS pricing. Limitation: not optimized for high-volume real-time streaming.

**NannyML**: open-source, specializes in delayed-label problem. CBPE implementation estimates performance without ground truth — no other tool matches this. Labels take days or weeks (insurance, loans, medical) → NannyML fills gap.

**WhyLabs**: SaaS with open-source agents. Enterprise scale: privacy-preserving analytics, real-time monitoring, cross-team collaboration. Best for larger orgs with compliance requirements (healthcare, banking) willing to pay for managed infrastructure.

**Prometheus + Grafana**: DIY path. Ops team already runs this stack? Expose ML-specific metrics from serving endpoint, integrate into existing dashboards. Build ML-specific parts yourself. Full control, zero vendor lock-in.

**Alibi Detect**: drift-detection toolkit from Seldon, strong statistical tests and outlier detection. Toolkit, not platform — bring own infrastructure for storing results and alerting.

For ShopFlow (small, budget-conscious): Evidently for drift reports, Prometheus + Grafana for operational metrics. Labels delayed → add NannyML. Company grows → evaluate WhyLabs. No one tool covers everything.

## Recall
1. What changes in covariate shift, concept drift and prior probability shift?
2. What do the standard PSI thresholds mean?
3. When does CBPE break?
4. Why combine static thresholds with CUSUM or Page-Hinkley?

<details><summary>Answers</summary>

1. Covariate shift: P(X) changes, P(Y|X) stays. Concept drift: P(Y|X) changes. Prior probability shift: P(Y) changes.
2. Below 0.1: similar, no action. 0.1 to 0.25: moderate shift, investigate. Above 0.25: significant shift, retrain.
3. Under concept drift, because the model stays confident while being wrong, so the calibration relationship no longer holds. It works for covariate shift.
4. Static thresholds catch sudden catastrophic drops fast but miss slow decline; statistical change detection accumulates small deviations and catches the slow bleed.

</details>

## Related on BackpropBytes
- [12 MLOps](../parts/12-mlops.html)
- [12 MLOps · Full syllabus](../syllabus/12-mlops.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
