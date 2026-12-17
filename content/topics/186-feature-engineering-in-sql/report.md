# 186 — Feature engineering in SQL

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Feature engineering is the step where raw tables become model-ready columns. The dotData "What IS Feature Engineering" defines it in three steps — feature ideation, feature selection, feature creation — and names the output: a flat feature table that "combines data from multiple related tables in one single 'feature table'." That flat table is exactly what SQL builds: joins pull the related tables together, CASE expressions turn continuous values into labels, window functions compute lag/window features, and date/time functions extract calendar components. The dotData "Practical Guide for Feature Engineering of Time Series Data" is the how-to: four feature types (lagged variables, moving window statistics, time-based features, and their combination) built in both pandas and SQL on the Kaggle Store Sales dataset, where "the most complex part being the feature engineering piece" becomes concrete. The PostgreSQL window-function reference is the function catalog for the SQL side: `LAG`/`LEAD` for lag features, aggregate functions with `OVER` for rolling-window features, and `NTILE`/`RANK`/`ROW_NUMBER` for segmentation.

## Deep reads

### Source 1: dotData — What IS Feature Engineering?
**URL:** https://dotdata.com/blog/what-is-feature-engineering
- "At a most basic level, feature engineering is comprised of three distinct steps: 1. Feature ideation, 2. Feature selection, 3. Feature creation."
- "data scientists collaborate with business analysts and data engineers to create flat tables that combine data from multiple related tables in one single 'feature table'."
- "the most complex part being the feature engineering piece."

### Source 2: dotData — Practical Guide for Feature Engineering of Time Series Data
**URL:** https://dotdata.com/blog/practical-guide-for-feature-engineering-of-time-series-data
- "Feature engineering ... involves selecting and transforming raw data into meaningful features that can enhance the accuracy of predictive statistical models."
- Three feature types: lagged variables, moving window statistics, and time-based features.
- Four features built: lag, window, time-based, combined; code in pandas and SQL.

### Source 3: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- `lag`/`lead` for lag features; aggregate functions with `OVER` for rolling-window features; `row_number`, `rank`, `dense_rank`, `ntile` for segmentation.

## The single fact

**Feature engineering in SQL is the creation of a flat feature table by combining related tables with joins, transforming values with CASE, and computing lag, window, and rank-based columns with window functions — the SQL verbs that turn raw transaction data into model-ready features.**

## What is still missing

- A full worked example building a complete flat feature table (lab work, not report text).
- The pandas-side equivalents of each SQL feature (mentioned, not built).
- The next item: date and time features, which are the calendar-derived subset of feature engineering.

## Next targets

- Item 187: "Date and time features" (day of week, month, holidays, lag-by-date)
