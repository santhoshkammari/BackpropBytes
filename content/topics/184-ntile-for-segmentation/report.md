# 184 — NTILE for segmentation

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

NTILE() is the window function that turns an ordered column into a small set of integer buckets. It "divides an ordered result set into a specified number of approximately equal parts" and is the SQL verb for quantiles, quartiles, deciles, and performance segments. The SQLServerCentral NTILE article works the classic example: `NTILE(4) OVER (ORDER BY SalesAmount DESC)` on six salespeople puts the top two in Quartile 1, the next two in Quartile 2, one in Quartile 3, one in Quartile 4. The PostgreSQL reference defines the function precisely: `ntile(num_buckets) → integer`, "dividing the partition as equally as possible," and confirms the `OVER`/`PARTITION BY`/`ORDER BY` shape. The uneven-distribution rule is the subtle one: if the row count does not divide evenly, NTILE puts the extra rows in the early tiles, so a 6-row set split into 4 tiles is 2+2+1+1. The dotData time-series guide is the feature-engineering reason it exists: dividing data into segments (quartiles, windows, per-store buckets) is the same operation, and NTILE is the SQL form of it.

## Deep reads

### Source 1: SQLServerCentral — NTILE()
**URL:** https://www.sqlservercentral.com/articles/sql-window-functions-series-ntile
- "NTILE() is a window function that allows you to divide an ordered result set into a specified number of approximately equal parts. It's an excellent tool for ranking items into buckets or quantiles."
- Syntax: `NTILE(number_of_tiles) OVER ([PARTITION BY ...] [ORDER BY ...])`.
- "Note that if the number of rows in the result set is not evenly divisible by the number of tiles, NTILE() will distribute the extra rows starting from the first tile."
- Advanced: `NTILE(4) OVER (PARTITION BY Department ORDER BY SalesAmount DESC)` for departmental quartiles.

### Source 2: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- `ntile` (*`num_buckets`* `integer` ) → `integer`: "Returns an integer ranging from 1 to the argument value, dividing the partition as equally as possible."
- "These functions must be invoked using window function syntax, i.e., an `OVER` clause is required."

### Source 3: dotData — Practical Guide for Feature Engineering of Time Series Data
**URL:** https://dotdata.com/blog/practical-guide-for-feature-engineering-of-time-series-data
- "A typical approach to feature engineering in time series forecasting involves the following types of features: lagged variables; moving window statistics; Time-based features such as the day of the week, the month of the year, holiday indicators, seasonality."
- Window features: "aggregating the time series values over a rolling window... per product and store segment."

## The single fact

**NTILE(num) divides an ordered partition into `num` approximately-equal integer buckets, distributing extra rows into the earliest tiles; it is the SQL form of quantile segmentation, used in feature engineering to split a column into quartiles, deciles, or performance bands.**

## What is still missing

- A full worked example against a real table (lab work, not report text).
- The exact tie-breaking when two rows are equal on the ORDER BY column.
- Comparing NTILE to `percentile_cont`/`percentile_disc` for true quantile boundaries.
- The next item: CASE WHEN patterns, the conditional expression for building label-like feature columns.

## Next targets

- Item 185: "CASE WHEN patterns" (searched vs simple CASE, ELSE, END)
