# 481 — Alerting That Doesn't Destroy Your Sanity

**Part:** 12 MLOps › Monitoring, Drift & Observability
**Status:** done
**Started:** 2026-12-22
**Method:** read the section long read, then primary sources (SRE books and workbook, Prometheus/Alertmanager, Grafana, PagerDuty, Evidently, NannyML, WhyLabs, Datadog, CloudWatch, NIST) → cross-check → notes → diagrams → short page

## What we are looking at

Alerting is the part of monitoring that spends human attention. A dashboard can sit unread; an alert cannot. The design question is not "what can we detect?" but "what deserves to interrupt someone, at what severity, with what context, and how do we keep that true as the system changes?"

ML makes the question harder. The quantity you actually care about — is the prediction still right? — is delayed by labels, expensive to measure, or visible only through a proxy. So an ML alerting system has to combine two things:

- classical reliability alerting: SLOs, burn rate, symptom-based pages, deduplication, inhibition;
- ML-specific signals: schema and data quality, drift, proxy performance, slice metrics, delayed ground truth.

The unifying idea is that an alert is a promise: *if this fires, someone can and should act*. Everything else is a dashboard, a ticket, or noise.

## Deep reads

### Source 1: Google SRE book, "Monitoring Distributed Systems" (Rob Ewaschuk)

**URL:** https://sre.google/sre-book/monitoring-distributed-systems/

- Monitoring is collecting, processing, aggregating and displaying real-time quantitative data. An **alert** is a notification meant to be read by a human, pushed to a ticket queue, an email alias or a pager; those are respectively *tickets*, *email alerts* and *pages*.
- Paging a human is expensive: it interrupts work, sleep and personal time. "When pages occur too frequently, employees second-guess, skim, or even ignore incoming alerts, sometimes even ignoring a 'real' page that's masked by the noise."
- **Symptoms versus causes**: the monitoring system should answer both "what's broken" and "why", but pages belong on symptoms. Black-box monitoring is symptom-oriented and represents active problems; white-box monitoring sees internals and can catch imminent problems and failures masked by retries.
- The **four golden signals**: latency, traffic, errors, saturation. Track failed-request latency separately from successful latency, and watch the tail, not the mean.
- Questions to ask of every alert: does it detect an otherwise undetected condition that is urgent, actionable and actively or imminently user-visible? Will I ever be able to ignore it knowing it is benign? Does it definitely indicate users are hurt? Can I act, and is the action urgent? Are other people already paged for the same thing?
- The resulting philosophy: every page should be actionable; every page response should require intelligence; pages should be about a novel problem. If a page only merits a robotic response, it should not be a page.
- Simplicity: rules that catch real incidents most often should be the simplest and most predictable. Alerting configuration rarely exercised (less than once a quarter) is a candidate for removal, and signals that are neither on a dashboard nor used by an alert are candidates for removal too.
- The Bigtable case study: an SLO built on a synthetic client's *mean* latency, driven by a large tail, produced voluminous email and paging alerts. The team temporarily loosened the target and disabled email alerts to get breathing room to fix the underlying performance. Too many pages can prevent the work that would remove them.
- The Gmail/Workqueue case study: paging on every de-scheduled task, when there were thousands of tasks each representing a fraction of a percent of users, was unmaintainable. A scriptable "poke" workaround created tension with doing the real fix. Pages with rote, algorithmic responses are a red flag: if the team will not automate them, it may lack confidence that it can clean up the debt.

### Source 2: Google SRE book, "Practical Alerting from Time-Series Data" (Jamie Wilkinson)

**URL:** https://sre.google/sre-book/practical-alerting/

- Time-series monitoring turns raw exported variables into rates and ratios; alerts are just rules over those series.
- Alerts **flap**. Rules therefore allow a minimum duration for which the condition must be true before a notification is sent; typically at least two rule-evaluation cycles, also to avoid false alerts from missed collections.
- Example rule: error ratio over 10 minutes above 1% **and** more than 1 error per second, held for 2 minutes, with `severity=page`.
- The Alertmanager is the notification layer: it **inhibits** alerts when others are active, **deduplicates** alerts from multiple sources with the same labelset, and **fans in or out** alerts by labelset.
- Teams route page-worthy alerts to the on-call rotation, important-but-subcritical alerts to ticket queues, and everything else to informational dashboards.
- Black-box probing complements white-box metrics: it sees what users see, including failures that never reach your server.

### Source 3: Google SRE book, "Being On-Call" (Andrea Spadaccini)

**URL:** https://sre.google/sre-book/being-on-call/

- Quantity: at least 50% of SRE time goes to engineering, and **no more than 25% to on-call**.
- Quality: an incident (root-cause analysis, remediation, postmortem, bug fixes) averages about **6 hours**. That gives a maximum of **2 incidents per 12-hour on-call shift**.
- Typical paging response times: 5 minutes for user-facing or time-critical services, 30 minutes for less time-sensitive systems.
- **Misconfigured monitoring is a common cause of operational overload.** Paging alerts should align with SLO-threatening symptoms and every page should be actionable.
- Control alert fan-out: group related alerts, silence duplicates during an incident, and aim for a **1:1 alert-to-incident ratio**.
- Stress hormones impair deliberate thinking; clear escalation paths, incident procedures and a blameless postmortem culture are part of making on-call safe.
- Multi-site "follow the sun" rotations avoid night shifts; a single-site 24/7 primary+secondary rotation needs roughly eight engineers to respect the 25% rule.

### Source 4: Google SRE Workbook, "Alerting on SLOs" (Steven Thurgood et al.)

**URL:** https://sre.google/workbook/alerting-on-slos/

This is the core source for modern alert strategy. It compares six ways to alert on a significant event, with four properties:

- **Precision** — of the alerts that fired, how many were significant?
- **Recall** — of the significant events, how many alerted?
- **Detection time** — how long until the notification?
- **Reset time** — how long the alert keeps firing after the issue is over?

The six approaches, in increasing fidelity:

1. **Immediate error rate above the SLO threshold** (e.g. 10-minute error rate ≥ 0.1% for a 99.9% SLO). Fast detection, bad precision: a 0.1% error rate for 10 minutes consumes only 0.02% of the monthly budget, yet could alert up to 144 times a day while still meeting the SLO.
2. **A longer alert window** (36 hours to consume 5% of budget). Better precision, terrible reset time: the alert can keep firing for 36 hours.
3. **A duration clause** (`for: 1h`). Better precision, worse recall and detection: a 100% outage alerts after an hour, the same as a 0.2% outage, and a fluctuating signal can reset the timer forever. Not recommended as the main SLO mechanism.
4. **Burn rate** — error rate divided by the error budget rate. With a 99.9% SLO, burn rate 1 means 0.1% errors and budget exhaustion in 30 days; burn 2 → 15 days; 10 → 3 days; 1,000 → 43 minutes. A 1-hour window at burn 36 alerts after 5% of budget. Good precision and detection, but low recall (a 35× burn never alerts, though it would exhaust the month in 20.5 hours) and reset time is still 58 minutes.
5. **Multiple burn-rate alerts** with different windows and severities. Adapts to criticality, but more parameters and multiple notifications for the same incident unless suppression exists.
6. **Multiwindow, multi-burn-rate** alerts: pair each long window with a short window (guideline: short = long / 12) so the alert stops soon after the burn stops.

Recommended starting parameters for a 99.9% SLO:

| Severity | Long window | Short window | Burn rate | Budget consumed |
|---|---|---|---|---|
| Page | 1 hour | 5 minutes | 14.4 | 2% |
| Page | 6 hours | 30 minutes | 6 | 5% |
| Ticket | 3 days | 6 hours | 1 | 10% |

Other important points:

- Low-traffic services break burn-rate alerting: with 10 requests per hour, a single failure is a 10% hourly error rate and a 1,000× burn. Options: generate synthetic traffic, combine related services, make clients retry or fall back, or lower the SLO.
- At 99.999%, a 100% outage exhausts the budget in **26 seconds**; alerting cannot defend that SLO, so canarying and system design have to.
- At scale, don't hand-tune windows per service. Group request types into a few availability buckets (CRITICAL, HIGH_FAST, HIGH_SLOW, LOW, NO_SLO) and apply the same parameters.

### Source 5: Google SRE Workbook, "On-Call"

**URL:** https://sre.google/workbook/on-call/

- Pager load is the number of paging incidents per shift; the team target is **at most two incidents per 12-hour shift**.
- Not everything should page. A revenue-impacting outage may deserve a 5-minute response, a stuck batch system 30 minutes, and a failing backup for a pre-launch service a ticket.
- Pager load has three families of inputs: production bugs, alerting (thresholds, new alerts, SLO alignment) and human processes.
- New paging alerts should be reviewed by the whole team, run in a non-paging mode in production for about a week (to cover weekly peaks and rollouts), have their expected pager-budget consumption predicted, and be explicitly approved or rejected.
- Every alert should be immediately actionable, have a high signal-to-noise ratio, and have a playbook entry. The playbook explains severity and impact, debugging suggestions, and actions that mitigate and resolve.
- The Evernote example classifies events into **P1** (page immediately, SLO-impacting), **P2** (next business day, email + event stream), **P3** (informational, dashboard only). P1/P2 events get an incident ticket.
- Receiving a page has a negative psychological impact; introduce new paging alerts only when really needed.

### Source 6: Google SRE book, "Service Level Objectives" (Chris Jones, John Wilkes, Niall Murphy)

**URL:** https://sre.google/sre-book/service-level-objectives/

- SLI = a quantitative measure of service level (latency, error rate, throughput, availability). SLO = a target for that SLI. SLA = an agreement with consequences.
- Prefer percentiles to means: averages hide the tail, and a 99th percentile of one backend can become the median of a frontend.
- Keep the number of SLOs small, simple, and tied to what users care about. Don't pick a target from current performance; avoid absolutes; perfection can wait.
- Error budgets turn reliability into a resource that can be spent and tracked; they are the bridge from "alert" to "should we ship or stabilize?"

### Source 7: Google SRE book, "Dealing with Interrupts" (Dave O'Connor)

**URL:** https://sre.google/sre-book/dealing-with-interrupts/

- Operational load is pages, tickets and ongoing responsibilities.
- Interruptions destroy flow. A 20-minute interruption while working on a project entails two context switches and realistically costs a couple of hours of truly productive work.
- **Polarize time**: a person should know whether today is project work or interrupt work. An on-call engineer should not also be expected to make project progress.
- Useful interrupt metrics: expected response time, backlog, severity, frequency, and number of people available.

### Source 8: Prometheus, "Alerting" best practices

**URL:** https://prometheus.io/docs/practices/alerting/

- Keep alerting simple, alert on symptoms, have good consoles to pinpoint causes, and avoid pages where there is nothing to do.
- Aim for as few alerts as possible. Alerts should link to relevant consoles.
- Online serving: alert on latency and error rates as high in the stack as possible. Page on latency at only one point in the stack; if a lower component is slow but user latency is fine, don't page. Page on user-visible errors.
- Batch jobs: page if the job has not succeeded recently enough to cause user-visible problems; generally allow at least two full runs. If a single failed run cannot be tolerated, run the job more often instead.
- Capacity is worth alerting on even when there is no immediate user impact.
- **Metamonitoring**: have alerts that prove the monitoring path itself works (Prometheus, Alertmanager, Pushgateway), preferably a black-box test end to end.

### Source 9: Prometheus alerting rules + Alertmanager

**URLs:** https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/ · https://prometheus.io/docs/alerting/latest/alertmanager/ · https://prometheus.io/docs/alerting/latest/configuration/

- `for:` makes an alert wait in a *pending* state before firing, so transient spikes don't page. `keep_firing_for:` keeps it firing after the condition clears, to avoid flapping and false resolution.
- Labels and annotations are templated (`$labels`, `$value`); annotations carry summary, description and runbook links. Prometheus exposes `ALERTS{alertstate="pending|firing"}` for inspection.
- Prometheus rules are not a notification system. Alertmanager adds summarization, rate limiting, silencing and dependencies.
- Alertmanager **grouping** batches similar alerts into one notification (e.g. by cluster and alertname) during a large outage.
- **Inhibition** suppresses a target alert while a source alert is firing (e.g. mute all cluster alerts when the cluster is unreachable), with `equal` labels required to match.
- **Silences** mute alerts for a time period by matchers. They should be scoped and time-boxed.
- Routing-tree defaults: `group_wait` 30s, `group_interval` 5m, `repeat_interval` 4h. Time intervals can mute or activate routes (off-hours, holidays).
- Per-alertname limits (`--alerts.per-alertname-limit`) can drop new alerts when an unexpected number of instances of one alert arrive, protecting receivers from a flood.

### Source 10: Grafana, "Alerting best practices"

**URL:** https://grafana.com/docs/grafana/latest/alerting/best-practices/

- Prioritize symptoms, but don't ignore infrastructure signals. Infra alerts are usually better as lower-severity channels/dashboards than pages; use them for diagnosis and prevention.
- Escalate by **confidence**, not just impact: a single ambiguous signal shouldn't page; sustained or correlated signals should.
- Scope alerts: multi-dimensional rules over per-host rules; start with one dimension (service or endpoint), add dimensions only when they improve actionability.
- Design alerts for the first responder, not the author: what is wrong, why it exists, how to investigate, with dashboard and runbook links.
- Every alert needs an **owner** and a system scope. Notification routing is as important as the alert itself.
- Prevent notification overload with grouping across service/owner and cascading failures.
- Mitigate flapping with pending periods, smoothing (`avg_over_time`), percentiles, `keep_firing_for` and recovery thresholds.
- When a symptom alert fires often, it is a candidate for an SLO and burn-rate alerting.
- Review alerts in postmortems, use silences during incidents, and schedule regular review/removal. "Alerts behave like technical debt: easy to create, costly to maintain, and hard to remove."

### Source 11: PagerDuty, "Understanding Alert Fatigue & How to Prevent it"

**URL:** https://www.pagerduty.com/resources/learn/alert-fatigue/

- Alert fatigue (alarm fatigue) is desensitization after a barrage of notifications, many low-priority or false positives, leading to delayed or missed responses and burnout.
- The page reports an average of **4,484 daily alerts** for a security operations team (citing Help Net Security, 2023).
- Classify alerts: records (keep, no action), actionable (route), low urgency (email/chat), high urgency (phone/SMS).
- Signs include delayed response, missed alerts, ignoring false positives, stress/burnout, lower productivity, worse threat assessment and inconsistent documentation.
- Remedies: eliminate non-actionable alerts, adjust thresholds, defer non-urgent alerts, clear names and descriptions, route to the right team, use analytics, review regularly, and combine related alerts into one incident.

### Source 12: Alarm fatigue (cross-domain evidence)

**URL:** https://en.wikipedia.org/wiki/Alarm_fatigue

This is a secondary summary, used only for the cross-domain point; the numbers are attributed to the primary sources it cites.

- Alarm fatigue is desensitization to safety alerts after repeated exposure, seen in healthcare, construction, mining, cybersecurity and nuclear power.
- The FDA cataloged **566 deaths from ignored alarms** in 2005–2008. The Joint Commission made clinical alarm safety a National Patient Safety Goal, and ECRI listed alarms as the top health technology hazard in 2014.
- In the 2009 Washington Metro collision, the NTSB found track-circuit alerts arrived at about **8,000 per week** and desensitized dispatchers.

### Source 13: CUSUM

**URLs:** https://en.wikipedia.org/wiki/CUSUM · http://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm

- CUSUM (cumulative sum control chart) was introduced by E. S. Page (1954). It accumulates deviations from a target: `S(n+1) = max(0, S(n) + x(n+1) - ω)`, and signals when `S` crosses a threshold.
- The **average run length** (ARL) measures both the cost of false alarms (in-control ARL) and detection delay (out-of-control ARL).
- NIST: CUSUM is more efficient than Shewhart charts for detecting small shifts, especially **2σ or less**. Tabular form: `S_hi(i) = max(0, S_hi(i−1) + x_i − μ0 − k)` (and the mirror for `S_lo`); signal when either exceeds `h`.
- Design rule of thumb: `k` = half the shift you want to detect; `h` about 4 or 5. You can also design from desired α (false-alarm probability), β (miss probability) and δ (shift size).
- Example: no single observation is 3σ away, yet CUSUM crosses its threshold at the 17th observation.

### Source 14: EWMA chart

**URL:** https://en.wikipedia.org/wiki/EWMA_chart

- The exponentially weighted moving average chart plots `z_i = λ·x̄_i + (1−λ)·z_{i−1}`.
- λ controls how much weight the newest sample gets; a 2005 textbook recommends **0.05 ≤ λ ≤ 0.25**, and control limits are usually `L = 3` standard deviations.
- EWMA is sensitive to small shifts but less capable than Shewhart charts at large shifts; combining EWMA with a Shewhart chart is a common recommendation.

### Source 15: Change detection

**URL:** https://en.wikipedia.org/wiki/Change_detection

- Online change detection trades three quantities against each other: **false alarm rate, misdetection rate and detection delay**.
- Offline methods (whole series available) are more accurate about the change time but cannot react in real time; online methods use sequential analysis.

### Source 16: Datadog anomaly monitors

**URL:** https://docs.datadoghq.com/monitors/types/anomaly/

- Anomaly detection compares a metric to its own history, accounting for trends and day-of-week/time-of-day seasonality; it suits metrics with strong patterns that are hard to threshold.
- Trigger window and recovery window are separate; a too-short trigger window causes false alarms from noise, and recovery is recommended to match the trigger window.
- Algorithms: `basic` (no seasonality), `agile` (seasonal, adapts quickly to level shifts), `robust` (seasonal, stable through long anomalies but slower to adapt).
- Seasonal algorithms need at least three times the seasonality period of history (3 weeks for weekly seasonality).
- Thresholds are expressed as the fraction of points in the window that must be anomalous.

### Source 17: AWS CloudWatch anomaly detection

**URL:** https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch_Anomaly_Detection.html

- Learns a band of expected values per metric and statistic, with hourly, daily and weekly patterns; trains on up to two weeks of data.
- Alarms based on it have no static threshold; they fire when the metric is outside the band (above, below or both).
- The model keeps retraining as the metric evolves; you can exclude deployment or unusual periods from training.

### Source 18: Evidently docs — tests, alerts, drift

**URLs:** https://docs.evidentlyai.com/docs/library/tests.md · https://docs.evidentlyai.com/docs/platform/alerts.md · https://docs.evidentlyai.com/metrics/explainer_drift.md

- Tests turn metrics into pass/fail checks with conditions (`eq`, `gt`, `gte`, `lt`, `lte`, `is_in`, …). Conditions can be auto-generated from a reference dataset or heuristics.
- `is_critical=False` turns a failed test into a warning, which does not trigger an alert. Evidently's own docs frame this as a way to avoid alert fatigue.
- Alerts need a notification channel (email, Slack, Discord) and a condition (failed tests or a metric threshold).
- Default drift detection picks a method by column type and data size. For ≤1000 reference observations: KS for numeric, chi-square for categorical, proportion z-test for binary. For >1000: Wasserstein distance for numeric, Jensen–Shannon divergence for categorical, with a default threshold of 0.1. Text uses a domain classifier and ROC AUC (default threshold 0.55).
- Null-count changes are **not** part of drift by default; run separate null-share tests.

### Source 19: NannyML docs — thresholds and performance estimation

**URLs:** https://nannyml.readthedocs.io/en/stable/how_it_works/thresholds.html · https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html

- Every metric or drift method has thresholds that produce an alert flag. `ConstantThreshold` is fixed; `StandardDeviationThreshold` uses the reference mean ± a multiplier of the standard deviation (default **3**).
- Thresholds are computed on reference data and compared with each analysis chunk; metrics with mathematical bounds clamp the threshold to the valid range.
- CBPE estimates classification performance without labels by treating calibrated confidence as the probability a prediction is correct, then estimating confusion-matrix elements.
- CBPE assumptions: well-calibrated probabilities, no covariate shift into unseen regions, **no concept drift**, and a large enough sample. It handles covariate shift but not concept drift.
- DLE trains a "nanny model" to predict the monitored model's loss per observation, then averages it into metrics such as MAE for regression.

### Source 20: WhyLabs docs

**URL:** https://docs.whylabs.ai/docs/

- WhyLabs separates the logging component from analysis and alerting: whylogs/LangKit create privacy-preserving statistical profiles locally, and the platform analyzes them and sends alerts.
- It monitors data quality, data drift, concept drift and model performance with delayed ground truth, across predictive ML and GenAI.

### Source 21: Hidden Technical Debt in ML Systems (Sculley et al., NeurIPS 2015)

**URL:** https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html

- ML systems incur ongoing maintenance costs from data dependencies, configuration issues, changes in the external world, entanglement, hidden feedback loops and undeclared consumers.
- This is the argument for alerting on data and configuration, not only on model accuracy: the surrounding pipeline is part of the model.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two bars compare a pager budget of 2 incidents per 12-hour shift with the 5 incidents per shift the Connection team actually received. A note says one-third of shifts were over budget.">
<text class="h" x="16" y="22">Pager budget vs pager reality</text>
<path class="ln" d="M60,40 V190 H460"/>
<text class="s m" x="52" y="44" text-anchor="end">6</text>
<text class="s m" x="52" y="119" text-anchor="end">3</text>
<text class="s m" x="52" y="194" text-anchor="end">0</text>
<line class="gr" x1="60" y1="40" x2="460" y2="40"/>
<line class="gr" x1="60" y1="115" x2="460" y2="115"/>
<rect class="bxo" x="120" y="140" width="90" height="50"/>
<text class="s ok" x="165" y="130" text-anchor="middle">2</text>
<text class="s" x="165" y="212" text-anchor="middle">budget</text>
<rect class="bxw" x="280" y="65" width="90" height="125"/>
<text class="s wa" x="325" y="55" text-anchor="middle">5</text>
<text class="s" x="325" y="212" text-anchor="middle">observed</text>
<text class="s m" x="16" y="238">incidents per 12-hour shift · one-third of shifts over budget</text>
</svg>
<figcaption>Google's guidance is at most two incidents per 12-hour shift; the overloaded Connection team averaged five.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three burn-rate alerts as rows. Page: one hour long window and five minute short window, burn rate 14.4, 2 percent of budget. Page: six hours and thirty minutes, burn rate 6, 5 percent. Ticket: three days and six hours, burn rate 1, 10 percent.">
<text class="h" x="16" y="22">Multiwindow burn-rate ladder</text>
<text class="s m" x="16" y="42">an alert fires only when both windows exceed the burn rate</text>
<text class="s m" x="16" y="76">severity</text>
<text class="s m" x="120" y="76">long</text>
<text class="s m" x="210" y="76">short</text>
<text class="s m" x="300" y="76">burn</text>
<text class="s m" x="380" y="76">budget</text>
<line class="gr" x1="16" y1="86" x2="464" y2="86"/>
<rect class="bxa" x="16" y="98" width="88" height="34" rx="4"/>
<text class="s" x="60" y="119" text-anchor="middle">page</text>
<text class="s mono" x="120" y="119">1h</text>
<text class="s mono" x="210" y="119">5m</text>
<text class="s mono" x="300" y="119">14.4×</text>
<text class="s mono" x="380" y="119">2%</text>
<rect class="bxa" x="16" y="148" width="88" height="34" rx="4"/>
<text class="s" x="60" y="169" text-anchor="middle">page</text>
<text class="s mono" x="120" y="169">6h</text>
<text class="s mono" x="210" y="169">30m</text>
<text class="s mono" x="300" y="169">6×</text>
<text class="s mono" x="380" y="169">5%</text>
<rect class="bx" x="16" y="198" width="88" height="34" rx="4"/>
<text class="s" x="60" y="219" text-anchor="middle">ticket</text>
<text class="s mono" x="120" y="219">3d</text>
<text class="s mono" x="210" y="219">6h</text>
<text class="s mono" x="300" y="219">1×</text>
<text class="s mono" x="380" y="219">10%</text>
<line class="gr" x1="16" y1="244" x2="464" y2="244"/>
<text class="s m" x="16" y="268">short window ≈ long window / 12, so the alert resets sooner</text>
<text class="s m" x="16" y="288">starting points for a 99.9% SLO, not universal constants</text>
</svg>
<figcaption>Each tier pairs a long window for evidence with a short window for reset, and a burn rate that maps to a fraction of the error budget.</figcaption>
</figure>

## The strategies, one by one

### Strategy 1: Page on symptoms, enrich with causes

A symptom is what a user feels: errors, slow responses, wrong answers, a business KPI falling. A cause is why: a full disk, a drifted feature, a bad deploy. Pages belong on symptoms because that is the only category that is guaranteed to matter. Causes are cheap to attach as labels, annotations, dashboards and runbooks, and expensive to page on because most of them are harmless most of the time.

For ML this means: a feature's PSI crossing 0.2 is a cause; a slice's purchase rate collapsing is a symptom. Page on the second, attach the first.

The one exception is a cause that is *imminently* going to become a symptom: disk full in four hours, no replicas left, the last model version failed to load. Those can page because the action is clear and the urgency is real.

### Strategy 2: Use a severity ladder, not a binary

Every signal should have a destination. The working pattern is three tiers:

- **Page** — a human must act now, even at night: user-facing outage, fast error-budget burn, all-nulls in a required feature, model serving down. Page goes to the on-call rotation with a 5-minute expectation for critical services.
- **Ticket** — a human should act the next business day: sustained drift, slow budget burn, a failing batch job whose next run can recover, a metric that has been slightly off for a week. Email or tracker, not a phone.
- **Info** — no action promised: a dashboard, a weekly digest, a single feature's distribution moving. If nobody ever looks, delete it.

The ladder is what keeps the pager sacred. If everything is P1, nothing is.

### Strategy 3: Static thresholds are the floor, not the whole house

A static threshold is an absolute line: `accuracy < 0.70`, `error_rate > 5%`, `null_share > 1%`, `p99 > 2s`. It is simple, explainable, fast, and perfect for catastrophic failure. It is also blind to slow decay: an accuracy that slides from 0.78 to 0.72 over six weeks never crosses a 0.70 floor, and a feature that slowly rots never trips a PSI line.

Use static thresholds for:

- hard invariants (schema missing, all values null, serving is down);
- legal/safety ceilings;
- a last-resort floor you never expect to hit.

Do not use a single static threshold as your entire ML quality strategy. It catches cliffs, not leaks.

### Strategy 4: Statistical change detection catches the leak

Change detection asks whether the process has moved, not whether it is past an arbitrary line. The three workhorses:

- **EWMA** smooths with `z_i = λx_i + (1−λ)z_{i−1}`, with λ typically 0.05–0.25 and limits around ±3σ. It reacts to small persistent shifts and is easy to explain.
- **CUSUM** accumulates deviations above a tolerance `k` and signals when the sum passes `h`. NIST's guidance: `k` = half the shift you care about, `h` ≈ 4–5, and it is most useful for shifts ≤ 2σ. It is designed for exactly the "slow bleed" case.
- **Page–Hinkley** is the one-sided cumulative-mean variant; it is common in streaming drift libraries and online learning.

The design trade-off is unavoidable: lower threshold → faster detection, more false alarms; higher threshold → fewer false alarms, longer delay (and more missed changes). Tune on your own history, then re-tune when the traffic mix changes. A practical rule from the long read: more than two false pages a week → raise the threshold; real incidents slipping through → lower it.

Anomaly/forecast bands (Datadog-style, CloudWatch-style) are the same idea with seasonality learned automatically. They are excellent for metrics with daily/weekly shape, and dangerous for metrics with regime changes: an algorithm that adapts to a long anomaly can call the recovery anomalous, and one that is too robust can take a long time to notice a genuine level shift.

### Strategy 5: SLO burn rate is the default for user-facing reliability

If you can define a good SLI, burn rate is the best-understood page trigger we have. It answers "how fast are we spending the budget we agreed to spend?" and it lets one alert cover a fast outage and a slow leak with different severities. The multiwindow form fixes the reset problem.

The practical recipe:

1. Define one SLI per user-visible request class (availability, latency, quality).
2. Set an SLO you can defend, not the current number.
3. Page at 14.4× over 1h and 5m; page at 6× over 6h and 30m; ticket at 1× over 3d and 6h.
4. Add a fast hard floor for total outages (a static threshold is fine here).
5. Revisit the parameters only when you have incident data, and apply them uniformly across services.

For ML, the SLI can be a proxy quality metric as long as you label it as a proxy and revisit it when labels arrive. Do not silently call CBPE accuracy "accuracy".

### Strategy 6: Deduplicate, group, inhibit, silence

The notification layer is where sanity is won or lost. Before a human sees anything:

- **Group** related alerts into one notification (service + alertname + region).
- **Deduplicate** identical alerts from multiple Prometheus servers.
- **Inhibit** dependent alerts while a higher-level one fires (cluster unreachable → mute its pods; model serving down → mute its latency alerts).
- **Silence** during known maintenance or an active incident, with an owner and an expiry.
- **Delay** with `for:` so a 30-second spike doesn't page, and **hold** with `keep_firing_for:` so recovery doesn't flap.
- **Recover with hysteresis**: a different, looser threshold to resolve than to fire.

If five alerts describe one broken database, the on-call should get one page, not five. Alert-to-incident ratio is a measurable target (Google aims for 1:1).

### Strategy 7: Every alert carries context and an owner

A page that says "PSI high" is a page that wastes the most expensive minutes of the responder's night. A usable alert contains:

- **What** is broken, in plain words, and **where** (service, model, feature, environment).
- **How bad**: current value, threshold, window, and whether this is page/ticket.
- **Since when** and how it is trending.
- **Evidence**: a query, a dashboard, a trace/log link, the model version.
- **What to do**: a runbook that actually exists, and the first three commands or checks.
- **Who owns it**: a team, not a person; an alert without an owner is ignored by default.

If the response is deterministic, automate it. If there is no action, it is not an alert. If it needs deep knowledge only its author has, it is not ready to page.

### Strategy 8: ML-specific layers, because labels are late

For a model, "errors" are not enough: the service can return 200 OK with wrong answers for weeks. A layered scheme:

1. **Serving and schema (seconds)** — 5xx rate, latency, timeout, model load failure, missing column, dtype change, all-nulls, out-of-range values, unseen categorical levels. These are pages or immediate tickets because they are certain and cheap to diagnose.
2. **Input/output drift (minutes to hours)** — PSI/KS/Wasserstein/Jensen–Shannon on top features, prediction distribution, confidence distribution, embedding drift. These are usually tickets, escalating to pages when combined with a symptom (e.g. drift + error-budget burn + a slice drop).
3. **Proxy performance (hours)** — CBPE/DLE estimates, calibration error, share of low-confidence predictions, per-slice metrics. Alert on sustained breaches with a margin, not on single points.
4. **True performance (days to weeks)** — when labels arrive: accuracy, AUC, calibration, business KPI. Use it to confirm or refute the earlier layers, and to recalibrate the proxy.

The ordering matters: an early layer that is noisy will destroy trust in the later ones. Each layer should have a different severity and a different expected response time.

### Strategy 9: Tune the alert system like a product

Treat alerting as a system with its own metrics:

- pages per shift (budget: ≤2 per 12h);
- fraction of pages that led to an action;
- alert-to-incident ratio;
- precision and recall on a labeled history of incidents;
- detection time and reset time;
- time to acknowledge, time to mitigate;
- number of alerts per incident;
- number of permanent silences (a smell);
- age of each alert (alerts as debt).

New alerts should run in shadow/non-paging mode for about a week, have their expected pager cost predicted, and be approved by the team. Old alerts should be reviewed after every incident and retired when they no longer lead to action. A quarter without a page is not automatically success; a quarter with no review is not automatically failure either, but it is how alert debt accumulates.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The alert lifecycle as a loop: propose, test in shadow, review the pager budget, page, review the incident, tune or retire, then back to propose. Retiring an alert nobody acts on is part of the loop.">
<defs><marker id="r481a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">The alert lifecycle</text>
<rect class="bx" x="16" y="48" width="128" height="44" rx="6"/>
<text class="s" x="80" y="74" text-anchor="middle">propose</text>
<rect class="bx" x="176" y="48" width="128" height="44" rx="6"/>
<text class="s" x="240" y="74" text-anchor="middle">test in shadow</text>
<rect class="bx" x="336" y="48" width="128" height="44" rx="6"/>
<text class="s" x="400" y="74" text-anchor="middle">budget review</text>
<path class="ln" d="M144,70 H172" marker-end="url(#r481a)"/>
<path class="ln" d="M304,70 H332" marker-end="url(#r481a)"/>
<path class="ln" d="M400,92 V126" marker-end="url(#r481a)"/>
<rect class="bxa" x="336" y="130" width="128" height="44" rx="6"/>
<text class="s" x="400" y="156" text-anchor="middle">page</text>
<rect class="bx" x="176" y="130" width="128" height="44" rx="6"/>
<text class="s" x="240" y="156" text-anchor="middle">review</text>
<rect class="bx dash" x="16" y="130" width="128" height="44" rx="6"/>
<text class="s" x="80" y="156" text-anchor="middle">tune or retire</text>
<path class="ln" d="M336,152 H308" marker-end="url(#r481a)"/>
<path class="ln" d="M176,152 H148" marker-end="url(#r481a)"/>
<path class="ln" d="M80,130 V96" marker-end="url(#r481a)"/>
<text class="s m" x="16" y="222">an alert nobody acts on is debt, not coverage</text>
</svg>
<figcaption>Alerts are created, tested, budgeted, used, reviewed and removed; removal is part of the loop, not a failure.</figcaption>
</figure>

## A short code sketch

A CUSUM detector is small enough to keep in your own codebase and tune with your own data:

```python
class CUSUM:
    def __init__(self, h=5.0, k=0.5):
        self.h, self.k, self.pos, self.neg = h, k, 0.0, 0.0

    def update(self, x, target):
        self.pos = max(0.0, self.pos + x - target - self.k)
        self.neg = max(0.0, self.neg - x + target - self.k)
        if self.pos > self.h:
            self.pos = 0.0
            return "up"
        if self.neg > self.h:
            self.neg = 0.0
            return "down"
        return None
```

`k` is the shift size you tolerate for free (half the shift you want to detect), `h` is how much evidence you require. Both should be calibrated on historical data, and the returned signal should feed a severity gate, not a pager directly.

## Anti-patterns

- Paging on a cause (CPU, PSI, a single feature's histogram) with no user symptom.
- One alert per host or per feature; a hundred near-identical pages for one event.
- Copying a threshold from a blog post and never validating it on your own history.
- Drift alerts with no action attached: "PSI > 0.2" → who does what?
- Alerting on a metric whose owner is a dashboard nobody has opened in a month.
- Permanent silences and alerts with no expiry.
- Flapping: no `for:`, no `keep_firing_for:`, no recovery threshold.
- Retraining automatically on a single drift alert; that turns noise into model churn.
- Treating the alert count as a KPI ("we fired 300 alerts this week") instead of the page count and the action rate.
- Building a beautiful dashboard and calling it monitoring.

## The short version

Page on symptoms with SLO burn rate and a hard floor. Route everything else to a ticket or a dashboard. Deduplicate before notifying. For ML, add schema/data-quality checks now, drift and proxy quality as early warnings, and true labels later. Tune thresholds on history, budget pages per shift, give every alert an owner and a runbook, and retire alerts that stop earning their keep. Sanity is not the absence of alerts; it is the confidence that an alert means something.
