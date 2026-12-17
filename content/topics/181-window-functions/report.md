# 181 — Window functions

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A window function runs a calculation across rows related to the current row, inside a window defined by `OVER`. The contrast with an aggregate is the first thing to nail: an aggregate returns one row per group, a window function returns one value per row. PostgreSQL defines window functions to "perform calculations across sets of rows that are related to the current query row". Nailbang describes the same: "they often lead to more efficient queries as compared to self-joins or subqueries... provide running totals, moving averages, and other cumulative metrics without altering the granularity of the query result." The pieces that decide every window calculation are: the function, the window filter `PARTITION BY`, the order `ORDER BY` in the window, and the frame. Soft window functions: aggregation like SUM can be used as a window function when `OVER` follows the call. The framework of functions that matter for analytics: ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, FIRST_VALUE, LAST_VALUE, NTILE, plus percent_rank and cume_dist. The longer list from the reference covers all of them.

## Deep reads

### Source 1: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- "*Window functions* provide the ability to perform calculations across sets of rows that are related to the current query row."
- "These functions *must* be invoked using window function syntax, i.e., an `OVER` clause is required."
- `row_number`: "Returns the number of the current row within its partition, counting from 1."
- `rank`: "with gaps"; `dense_rank`: "without gaps; this function effectively counts peer groups."
- `lag`/`lead`: "Returns the row's value `offset` rows before/after the current row within the partition."
- Also: `percent_rank`, `cume_dist`, `ntile`, `first_value`, `last_value`, `nth_value`.
- Aggregate optimality: "any built-in or user-defined ordinary aggregate ... can be used as a window function" when `OVER` follows.

### Source 2: SQLServerCentral — RANK() and DENSE_RANK()
**URL:** https://www.sqlservercentral.com/articles/sql-window-functions-series-rank-and-dense_rank
- "SQL window functions, also known as OLAP (Online Analytical Processing) functions, are a subset of SQL functions that operate over a set (or 'window') of rows related to the current row within the result set. Unlike aggregate functions, which return a single value for a group of rows, window functions return a single value for each row from the underlying query."
- Popular list: RANK(), DENSE_RANK(), LAG(), LEAD(), ROW_NUMBER(), FIRST_VALUE(), LAST_VALUE(), NTILE().
- Pitfalls: "Forgetting the ORDER BY clause in the OVER() partition... ranking order becomes unpredictable."
- Performance: "Consider filtering your data first with a subquery or a CTE (Common Table Expression) to reduce the dataset size before applying window functions."

### Source 3: SQLServerCentral — LAG() and LEAD()
**URL:** https://www.sqlservercentral.com/articles/sql-window-functions-series-lag-and-lead
- "LAG() and LEAD() are window functions designed to provide a means to fetch data from rows in a relative position to the current row, within a result set."
- Syntax: `LAG(expression [, offset [, default]]) OVER ([PARTITION BY ...] [ORDER BY ...])`.
- Window frame pitfall: "By default, the window frame for these functions is between the first row and the current row. If this is not intended, it can skew results... Define your window frame explicitly using the `ROWS BETWEEN` clause."
- COALESCE for NULL from adjacent rows; performance advice to break down into CTEs with multiple window functions.

## The single fact

**A window function performs a calculation across rows within a window defined by `OVER` with `PARTITION BY` and `ORDER BY`; it returns one value per row, unlike an aggregate that returns one value per group, and the six core window functions are ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD and NTILE.**

## What is still missing

- Physical execution of window functions in the query plan: sort-merge vs window aggregates.
- The window frame and its explicit `ROWS BETWEEN` in detail, beyond the LAG/LEAD warning.
- `OVER` with `GROUP BY` window functions in OLAP/MDX.
- The next item: ROW_NUMBER for deduplication, where the row numbering is applied to a duplicate key.

## Next targets

- Item 182: "ROW_NUMBER for deduplication" (identify duplicates, rank them, delete extras)
