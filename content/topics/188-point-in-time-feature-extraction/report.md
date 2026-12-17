# 188 — Point-in-time feature extraction

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Point-in-time (PiT) feature extraction is the discipline of ensuring that every row in a training table carries only the feature values available at the time of that row's observation — no future data leaking into training. The Hopsworks MLOps Dictionary states it precisely: "In SQL, a PiT Join is an ASOF LEFT JOIN. That is, a point-in-time correct join is a temporal join between two tables where the output reflects the state of the both tables at a specific point in time defined by timestamps from the left table (containing the labels)." The left table holds the labels and a timestamp; the ASOF LEFT JOIN then pulls the most recent feature values from feature tables "AS OF" each label's timestamp. The two advantages are avoiding label leakage — "the features used for training are only derived from data available at the point in time corresponding to the label prevents label leakage" — and reproducibility — "PIT-Correct Join makes it possible to recreate historical snapshots of data consistently." The dotData time-series guide is the feature side: rows carry a `Date` and a label, and lag/window features are computed from the past relative to that date. The dotData "What IS Feature Engineering" frames the output: a flat feature table, a snapshot of feature values per observation, which is exactly what the PiT join produces.

## Deep reads

### Source 1: Hopsworks MLOps Dictionary — Point-in-Time Correct Joins
**URL:** https://www.hopsworks.ai/mlops-dictionary/point-in-time-correct-joins
- "In SQL, a PiT Join is an ASOF LEFT JOIN... a temporal join between two tables where the output reflects the state of the both tables at a specific point in time defined by timestamps from the left table (containing the labels)."
- "the ASOF LEFT JOIN joins feature values from another table... with every row in the output table containing the feature AS OF the value of the point in time of timestamp value from the label table."
- "The solution is a Point-in-Time correct Join that starts with the timestamps for the labels and retrieves the most recent feature values for the features from all the tables joined with the table containing the labels."
- Advantages: "Avoiding label leakage" and "Reproducibility."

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
