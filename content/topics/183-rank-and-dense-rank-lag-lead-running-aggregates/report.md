# 183 — RANK and DENSE_RANK, LAG, LEAD, running aggregates

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A window function that assigns ranks or walks a sequence of rows is the tool for "top-N" and "day-over-day" analysis. `RANK()` and `DENSE_RANK()` both give a rank to the current row, but they treat ties differently: `RANK()` keeps the rank of the first row in each tie and skips the next ranks ("with gaps"), `DENSE_RANK()` keeps the rank of the first row in each tie and continues without gaps ("without gaps; this function effectively counts peer groups"). Both need `ORDER BY` in their `OVER` clause; a missing `ORDER BY` makes the ranking order unpredictable. `PARTITION BY` restricts each ranking to a group. `LAG()` and `LEAD()` are the other core window functions: they fetch a value from a row before or after the current row, within the partition, by an offset. `LAG(sales) OVER(ORDER BY date)` is the previous day's sales; `LAG(sales, 2) OVER(PARTITION BY product_category ORDER BY date)` is the sales two days ago within the category. The window frame controls the accumulated window: the default frame runs from the first row of the window to the current row, and if you need a different window you declare it with `ROWS BETWEEN`. Running totals and moving averages come from aggregate functions (SUM, AVG, COUNT, MIN, MAX) called as window functions via `OVER`, which is the standard way to compute running aggregates.

## Deep reads

### Source 1: SQLServerCentral — RANK() and DENSE_RANK()
**URL:** https://www.sqlservercentral.com/articles/sql-window-functions-series-rank-and-dense_rank
- RANK: "assigns a unique rank to each distinct row... If two (or more) rows have the same values... they get the same rank. However... it causes the next rank(s) in the sequence to be skipped."
- DENSE_RANK: "doesn't skip any ranks when there are duplicates, ensuring a continuous ranking sequence."
- Ties: RANK example — 90→1, 88→2, 85→3 (twice), 80→5, 78→6. DENSE_RANK example — 90→1, 88→2, 85→3 (twice), 80→4, 78→5.
- Multi-column partition: `DENSE_RANK() OVER(PARTITION BY class ORDER BY score DESC, attendance DESC)`.
- Pitfalls: "Forgetting the ORDER BY clause in the OVER() partition... ranking order becomes unpredictable."
- Performance: "Consider filtering your data first with a subquery or a CTE (Common Table Expression) to reduce the dataset size before applying window functions."

### Source 2: SQLServerCentral — LAG() and LEAD()
**URL:** https://www.sqlservercentral.com/articles/sql-window-functions-series-lag-and-lead
- "LAG() and LEAD() are window functions designed to provide a means to fetch data from rows in a relative position to the current row, within a result set."
- Syntax: `LAG(expression [, offset [, default]]) OVER ([PARTITION BY ...] [ORDER BY ...])`.
- Day-over-day: `LAG(sales) OVER(ORDER BY date)` gives `previous_day_sales` and the daily difference.
- Window frame: "By default, the window frame for these functions is between the first row and the current row. If this is not intended... Define your window frame explicitly using the `ROWS BETWEEN` clause."
- Running metrics: "window functions ... provide running totals, moving averages, and other cumulative metrics without altering the granularity of the query result."

### Source 3: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- `rank () → bigint`: "Returns the rank of the current row, with gaps; that is, the `row_number` of the first row in its peer group."
- `dense_rank () → bigint`: "Returns the rank of the current row, without gaps; this function effectively counts peer groups."
- `lag`/`lead`: "Returns the row's value `offset` rows before/after the current row within the partition; if there is no such row, returns `default`."

## The single fact

**`RANK()` skips ranks on ties and `DENSE_RANK()` does not; `LAG()` and `LEAD()` fetch the value of the previous or next row in a partition by offset; running totals and moving averages are aggregate functions (SUM/AVG) called with `OVER` and an explicit `ROWS BETWEEN` window frame.**

## What is still missing

- A full worked example against a real dataset.
- The `percent_rank` and `cume_dist` functions (covered by PostgreSQL in the table, not in the tutorial sources).
- `NTILE` bucketing for quantiles.
- The next SQL item, if the SQL group ends at 183, or the next group.

## Next targets

- Check the SQL group end; the next node after 183 in the PROGRESS.md ledger is the next topic group.
