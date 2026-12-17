# 185 — CASE WHEN patterns

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A CASE expression is SQL's if/else, and it is the workhorse for turning raw values into label-like feature columns, for binning continuous values into categories, and for computing per-row adjustments. It has two forms: the **searched CASE** (`CASE WHEN condition THEN result ... ELSE ... END`) and the **simple CASE** (`CASE expression WHEN value THEN result ... ELSE ... END`), where the expression is evaluated once and compared to each value. The PostgreSQL reference pins the contract: "If the condition's result is true, the value of the CASE expression is the result that follows the condition, and the remainder of the CASE expression is not processed" — that is the short-circuit rule — and "If the ELSE clause is omitted and no condition is true, the result is null." Programiz gives the beginner framing ("evaluates a list of conditions and adds a column with values based on the condition") with two concrete examples (voter eligibility, discount), and W3Schools adds the simple-CASE form and a wider example set. The two tutorial sources plus the PostgreSQL §9.18 specification together cover both forms and the evaluation semantics.

## Deep reads

### Source 1: Programiz — SQL CASE
**URL:** https://www.programiz.com/sql/case
- "The SQL `CASE` statement evaluates a list of conditions and adds a column with values based on the condition."
- Example: `CASE WHEN amount >= 10000 THEN 'Large Order' WHEN amount < 10000 THEN 'Small Order' END`.
- "The syntax of CASE always starts with the CASE keyword and ends with the END keyword followed by a column name alias."
- Examples: voter eligibility (`WHEN age >= 18 THEN 'Allowed' ELSE 'Not Allowed'`), discount calculation.

### Source 2: W3Schools — SQL CASE Expression
**URL:** https://www.w3schools.com/sql/sql_case.asp
- The searched CASE: `CASE WHEN condition THEN result ... ELSE result END`.
- The simple CASE: `CASE expression WHEN value THEN result [ELSE result] END`, where the expression is compared to each value.
- A wider set of examples: changing a status column, formatting a value, computing a grade.

### Source 3: PostgreSQL docs — 9.18. Conditional Expressions
**URL:** https://www.postgresql.org/docs/current/functions-conditional.html
- "The SQL `CASE` expression is a generic conditional expression, similar to if/else statements in other programming languages."
- "If the condition's result is true, the value of the CASE expression is the result that follows the condition, and the remainder of the CASE expression is not processed."
- "If the ELSE clause is omitted and no condition is true, the result is null."
- Companion conditional expressions: COALESCE, NULLIF, GREATEST, LEAST.

## The single fact

**A CASE expression is SQL's if/else with two forms — searched CASE (WHEN condition) and simple CASE (CASE expression WHEN value) — that return one result per row by short-circuiting at the first true condition, and return NULL when no condition matches and there is no ELSE.**

## What is still missing

- A full worked example against a real table (lab work, not report text).
- CASE in UPDATE/INSERT/DELETE contexts beyond SELECT.
- The interaction of CASE with window functions and aggregation.
- The next item: feature engineering in SQL.

## Next targets

- Item 186: "Feature engineering in SQL" (feature ideation, selection, creation; flat feature tables)
