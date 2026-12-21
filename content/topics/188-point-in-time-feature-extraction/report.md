# 188 — Point-in-time feature extraction

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Point-in-time (PiT) feature extraction is the discipline of ensuring that every row in a training table carries only the feature values available at the time of that row's observation — no future data leaking into training. The Hopsworks MLOps Dictionary states it precisely: "In SQL, a PiT Join is an ASOF LEFT JOIN. That is, a point-in-time correct join is a temporal join between two tables where the output reflects the state of the both tables at a specific point in time defined by timestamps from the left table (containing the labels)." The left table holds the labels and a timestamp; the ASOF LEFT JOIN then pulls the most recent feature values from feature tables "AS OF" each label's timestamp. The two advantages are avoiding label leakage — "the features used for training are only derived from data available at the point in time corresponding to the label prevents label leakage" — and reproducibility — "PIT-Correct Join makes it possible to recreate historical snapshots of data consistently." The dotData time-series guide is the feature side: rows carry a `Date` and a label, and lag/window features are computed from the past relative to that date. The dotData "What IS Feature Engineering" frames the output: a flat feature table, a snapshot of feature values per observation, which is exactly what the PiT join produces.

<figure class="dg">
<svg viewBox="0 0 460 236" role="img" aria-label="Timeline for one customer in January. Feature rows: spend 10 on day 1, 25 on day 5, 40 on day 9. Label rows on day 3, 7 and 10 each take the newest spend at or before their time: 10, 25 and 40. Taking the day 9 value for the day 3 label would leak the future."><title>Timeline for one customer in January. Feature rows: spend 10 on day 1, 25 on day 5, 40 on day 9. Label rows on day 3, 7 and 10 each take the newest spend at or before their time: 10, 25 and 40. Taking the day 9 value for the day 3 label would leak the future.</title><desc>Each label looks back to the newest feature row at or before its own time; reaching forward in time is label leakage.</desc>
<defs><marker id="d187ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d187aw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="392" y="62" class="s m">features</text>
<text x="40" y="42" text-anchor="middle" class="s ac">10</text>
<circle class="fa" cx="40" cy="58" r="5"/>
<text x="184" y="42" text-anchor="middle" class="s ac">25</text>
<circle class="fa" cx="184" cy="58" r="5"/>
<text x="328" y="42" text-anchor="middle" class="s ac">40</text>
<circle class="fa" cx="328" cy="58" r="5"/>
<text x="392" y="136" class="s m">labels</text>
<rect class="fo" x="107" y="127" width="10" height="10" rx="1"/>
<text x="112" y="154" text-anchor="middle" class="s">churn 0</text>
<text x="112" y="170" text-anchor="middle" class="s ok">gets 10</text>
<rect class="fo" x="251" y="127" width="10" height="10" rx="1"/>
<text x="256" y="154" text-anchor="middle" class="s">churn 1</text>
<text x="256" y="170" text-anchor="middle" class="s ok">gets 25</text>
<rect class="fo" x="359" y="127" width="10" height="10" rx="1"/>
<text x="364" y="154" text-anchor="middle" class="s">churn 1</text>
<text x="364" y="170" text-anchor="middle" class="s ok">gets 40</text>
<path class="lo" d="M112,125L46.1,69.2" marker-end="url(#d187ao)"/>
<path class="lo" d="M256,125L190.1,69.2" marker-end="url(#d187ao)"/>
<path class="lo" d="M364,125L332.0,70.9" marker-end="url(#d187ao)"/>
<path class="lw dash" d="M116,124L320.3,66.2" marker-end="url(#d187aw)"/>
<text x="146" y="140" class="s wa">future = leak</text>
<path class="ln" d="M30,188H376"/>
<path class="ln" d="M40,184V192"/>
<text x="40" y="206" text-anchor="middle" class="s m">1</text>
<path class="ln" d="M76,184V192"/>
<text x="76" y="206" text-anchor="middle" class="s m">2</text>
<path class="ln" d="M112,184V192"/>
<text x="112" y="206" text-anchor="middle" class="s m">3</text>
<path class="ln" d="M148,184V192"/>
<text x="148" y="206" text-anchor="middle" class="s m">4</text>
<path class="ln" d="M184,184V192"/>
<text x="184" y="206" text-anchor="middle" class="s m">5</text>
<path class="ln" d="M220,184V192"/>
<text x="220" y="206" text-anchor="middle" class="s m">6</text>
<path class="ln" d="M256,184V192"/>
<text x="256" y="206" text-anchor="middle" class="s m">7</text>
<path class="ln" d="M292,184V192"/>
<text x="292" y="206" text-anchor="middle" class="s m">8</text>
<path class="ln" d="M328,184V192"/>
<text x="328" y="206" text-anchor="middle" class="s m">9</text>
<path class="ln" d="M364,184V192"/>
<text x="364" y="206" text-anchor="middle" class="s m">10</text>
<text x="202" y="226" text-anchor="middle" class="s m">day in January</text>
</svg>
<figcaption>Each label looks back to the newest feature row at or before its own time; reaching forward in time is label leakage.</figcaption>
</figure>

## Deep reads

### Source 1: Hopsworks MLOps Dictionary — Point-in-Time Correct Joins
**URL:** https://www.hopsworks.ai/mlops-dictionary/point-in-time-correct-joins
- "In SQL, a PiT Join is an ASOF LEFT JOIN... a temporal join between two tables where the output reflects the state of the both tables at a specific point in time defined by timestamps from the left table (containing the labels)."
- "the ASOF LEFT JOIN joins feature values from another table... with every row in the output table containing the feature AS OF the value of the point in time of timestamp value from the label table."
- "The solution is a Point-in-Time correct Join that starts with the timestamps for the labels and retrieves the most recent feature values for the features from all the tables joined with the table containing the labels."
- Advantages: "Avoiding label leakage" and "Reproducibility."

<figure class="dg">
<svg viewBox="0 0 420 204" role="img" aria-label="Label rows on 2026-01-03, 01-07 and 01-10 joined to spend. The as-of join gives 10, 25, 40. Taking the latest value gives 40 for every row, so the first two rows see a value from January 9, which is the future."><title>Label rows on 2026-01-03, 01-07 and 01-10 joined to spend. The as-of join gives 10, 25, 40. Taking the latest value gives 40 for every row, so the first two rows see a value from January 9, which is the future.</title><desc>The as-of join gives each label the value known at its time; the latest-value join copies a future value into the older rows.</desc>
<text x="20" y="20" class="s ok">as-of: newest spend with f.ts &lt;= label ts</text>
<text x="20" y="38" class="s wa">latest: newest spend, time ignored</text>
<rect class="bxo" x="188" y="78" width="92" height="20" rx="3"/>
<rect class="bxo" x="188" y="102" width="92" height="20" rx="3"/>
<rect class="bxo" x="188" y="126" width="92" height="20" rx="3"/>
<rect class="bxw" x="284" y="78" width="96" height="20" rx="3"/>
<rect class="bxw" x="284" y="102" width="96" height="20" rx="3"/>
<rect class="ln" x="38" y="52" width="344" height="96" rx="3"/>
<rect class="bxa" x="38" y="52" width="344" height="24" rx="3"/>
<path class="gr" d="M38,100H382"/>
<path class="gr" d="M38,124H382"/>
<path class="gr" d="M130,52V148"/>
<path class="gr" d="M186,52V148"/>
<path class="gr" d="M282,52V148"/>
<text x="84" y="68" text-anchor="middle" class="s ac">label ts</text>
<text x="158" y="68" text-anchor="middle" class="s ac">churn</text>
<text x="234" y="68" text-anchor="middle" class="s ac">as-of spend</text>
<text x="332" y="68" text-anchor="middle" class="s ac">latest spend</text>
<text x="84" y="92" text-anchor="middle" class="s">2026-01-03</text>
<text x="158" y="92" text-anchor="middle" class="s">0</text>
<text x="234" y="92" text-anchor="middle" class="s">10</text>
<text x="332" y="92" text-anchor="middle" class="s">40</text>
<text x="84" y="116" text-anchor="middle" class="s">2026-01-07</text>
<text x="158" y="116" text-anchor="middle" class="s">1</text>
<text x="234" y="116" text-anchor="middle" class="s">25</text>
<text x="332" y="116" text-anchor="middle" class="s">40</text>
<text x="84" y="140" text-anchor="middle" class="s">2026-01-10</text>
<text x="158" y="140" text-anchor="middle" class="s">1</text>
<text x="234" y="140" text-anchor="middle" class="s">40</text>
<text x="332" y="140" text-anchor="middle" class="s">40</text>
<text x="210" y="172" text-anchor="middle" class="s wa">the 40 is from Jan 9: rows 1 and 2</text>
<text x="210" y="190" text-anchor="middle" class="s wa">would train on the future</text>
</svg>
<figcaption>The as-of join gives each label the value known at its time; the latest-value join copies a future value into the older rows.</figcaption>
</figure>

### Source 2: dotData — Practical Guide for Feature Engineering of Time Series Data
**URL:** https://dotdata.com/blog/practical-guide-for-feature-engineering-of-time-series-data
- The dataset rows carry `Date: The date of the sale` and `Sales` — each row is a labeled observation at a timestamp.
- Lag features are built "by shifting the values of a variable backward or forward in time."

### Source 3: dotData — What IS Feature Engineering?
**URL:** https://dotdata.com/blog/what-is-feature-engineering
- "data scientists ... create flat tables that combine data from multiple related tables in one single 'feature table'."
- The flat feature table is the output snapshot that PiT extraction guarantees is temporally correct.

## The single fact

**Point-in-time feature extraction is an ASOF LEFT JOIN keyed on the label's timestamp that retrieves, for each observation, the most recent feature values available at that moment — preventing label leakage and making the flat feature table reproducible.**

## What is still missing

- The full ASOF LEFT JOIN SQL syntax (Hopsworks defines it conceptually; the Databricks feature-store doc was 404).
- A worked example with real tables (lab work, not report text).
- The next group: DSA complexity and the problem-solving loop.

## Next targets

- Item 189: "Query optimization and indexes" (the next SQL item)
- Then the DSA group from 191 (Big-O, Big-Theta, Big-Omega notation)
