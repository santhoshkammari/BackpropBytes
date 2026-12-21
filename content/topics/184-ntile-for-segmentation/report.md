# 184 — NTILE for segmentation

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

NTILE() is the window function that turns an ordered column into a small set of integer buckets. It "divides an ordered result set into a specified number of approximately equal parts" and is the SQL verb for quantiles, quartiles, deciles, and performance segments. The SQLServerCentral NTILE article works the classic example: `NTILE(4) OVER (ORDER BY SalesAmount DESC)` on six salespeople puts the top two in Quartile 1, the next two in Quartile 2, one in Quartile 3, one in Quartile 4. The PostgreSQL reference defines the function precisely: `ntile(num_buckets) → integer`, "dividing the partition as equally as possible," and confirms the `OVER`/`PARTITION BY`/`ORDER BY` shape. The uneven-distribution rule is the subtle one: if the row count does not divide evenly, NTILE puts the extra rows in the early tiles, so a 6-row set split into 4 tiles is 2+2+1+1. The dotData time-series guide is the feature-engineering reason it exists: dividing data into segments (quartiles, windows, per-store buckets) is the same operation, and NTILE is the SQL form of it.

<figure class="dg">
<svg viewBox="0 0 420 262" role="img" aria-label="NTILE(4) ordered by amount descending on six salespeople: Ana and Ben get tile 1, Cy and Dee tile 2, Eli tile 3, Fay tile 4. Six rows into four tiles splits 2, 2, 1, 1."><title>NTILE(4) ordered by amount descending on six salespeople: Ana and Ben get tile 1, Cy and Dee tile 2, Eli tile 3, Fay tile 4. Six rows into four tiles splits 2, 2, 1, 1.</title><desc>Six rows do not split evenly into four tiles, so the two extra rows go to the first tiles: 2 + 2 + 1 + 1.</desc>
<text x="210" y="20" text-anchor="middle" class="s mono m">NTILE(4) OVER (ORDER BY amt DESC)</text>
<rect class="bxa" x="40" y="58" width="210" height="24" rx="0"/>
<rect class="bxa" x="40" y="82" width="210" height="24" rx="0"/>
<rect class="bxa" x="40" y="154" width="210" height="24" rx="0"/>
<rect class="ln" x="40" y="34" width="210" height="168" rx="3"/>
<rect class="bxa" x="40" y="34" width="210" height="24" rx="3"/>
<path class="gr" d="M40,82H250"/>
<path class="gr" d="M40,106H250"/>
<path class="gr" d="M40,130H250"/>
<path class="gr" d="M40,154H250"/>
<path class="gr" d="M40,178H250"/>
<path class="gr" d="M110,34V202"/>
<path class="gr" d="M180,34V202"/>
<text x="75" y="50" text-anchor="middle" class="s ac">name</text>
<text x="145" y="50" text-anchor="middle" class="s ac">amt</text>
<text x="215" y="50" text-anchor="middle" class="s ac">tile</text>
<text x="75" y="74" text-anchor="middle" class="s">Ana</text>
<text x="145" y="74" text-anchor="middle" class="s">900</text>
<text x="215" y="74" text-anchor="middle" class="s">1</text>
<text x="75" y="98" text-anchor="middle" class="s">Ben</text>
<text x="145" y="98" text-anchor="middle" class="s">800</text>
<text x="215" y="98" text-anchor="middle" class="s">1</text>
<text x="75" y="122" text-anchor="middle" class="s">Cy</text>
<text x="145" y="122" text-anchor="middle" class="s">700</text>
<text x="215" y="122" text-anchor="middle" class="s">2</text>
<text x="75" y="146" text-anchor="middle" class="s">Dee</text>
<text x="145" y="146" text-anchor="middle" class="s">600</text>
<text x="215" y="146" text-anchor="middle" class="s">2</text>
<text x="75" y="170" text-anchor="middle" class="s">Eli</text>
<text x="145" y="170" text-anchor="middle" class="s">500</text>
<text x="215" y="170" text-anchor="middle" class="s">3</text>
<text x="75" y="194" text-anchor="middle" class="s">Fay</text>
<text x="145" y="194" text-anchor="middle" class="s">400</text>
<text x="215" y="194" text-anchor="middle" class="s">4</text>
<path class="la" d="M254,61H260V103H254"/>
<text x="268" y="86" class="s ac">tile 1: 2 rows</text>
<path class="ln" d="M254,109H260V151H254"/>
<text x="268" y="134" class="s">tile 2: 2 rows</text>
<path class="la" d="M254,157H260V175H254"/>
<text x="268" y="170" class="s ac">tile 3: 1 row</text>
<path class="ln" d="M254,181H260V199H254"/>
<text x="268" y="194" class="s">tile 4: 1 row</text>
<text x="210" y="228" text-anchor="middle" class="s">6 rows into 4 tiles: 1 row each, 2 left over</text>
<text x="210" y="246" text-anchor="middle" class="s ok">the 2 extra rows go to tiles 1 and 2</text>
</svg>
<figcaption>Six rows do not split evenly into four tiles, so the two extra rows go to the first tiles: 2 + 2 + 1 + 1.</figcaption>
</figure>

## Deep reads

### Source 1: SQLServerCentral — NTILE()
**URL:** https://www.sqlservercentral.com/articles/sql-window-functions-series-ntile
- "NTILE() is a window function that allows you to divide an ordered result set into a specified number of approximately equal parts. It's an excellent tool for ranking items into buckets or quantiles."
- Syntax: `NTILE(number_of_tiles) OVER ([PARTITION BY ...] [ORDER BY ...])`.
- "Note that if the number of rows in the result set is not evenly divisible by the number of tiles, NTILE() will distribute the extra rows starting from the first tile."
- Advanced: `NTILE(4) OVER (PARTITION BY Department ORDER BY SalesAmount DESC)` for departmental quartiles.

<figure class="dg">
<svg viewBox="0 0 430 290" role="img" aria-label="NTILE(4) with PARTITION BY dept: department A has 5 rows and gets tiles 1, 1, 2, 3, 4. Department B has 3 rows, restarts at tile 1 and gets 1, 2, 3, so tile 4 is empty there."><title>NTILE(4) with PARTITION BY dept: department A has 5 rows and gets tiles 1, 1, 2, 3, 4. Department B has 3 rows, restarts at tile 1 and gets 1, 2, 3, so tile 4 is empty there.</title><desc>PARTITION BY dept restarts the tiles in each department; with fewer rows than tiles, the last tile stays empty.</desc>
<text x="20" y="20" class="s mono m">NTILE(4) OVER (PARTITION BY dept</text>
<text x="34" y="36" class="s mono m">ORDER BY amt DESC)</text>
<rect class="bxa" x="202" y="196" width="52" height="20" rx="3"/>
<rect class="ln" x="30" y="50" width="226" height="216" rx="3"/>
<rect class="bxa" x="30" y="50" width="226" height="24" rx="3"/>
<path class="gr" d="M30,98H256"/>
<path class="gr" d="M30,122H256"/>
<path class="gr" d="M30,146H256"/>
<path class="gr" d="M30,170H256"/>
<path class="gr" d="M30,194H256"/>
<path class="gr" d="M30,218H256"/>
<path class="gr" d="M30,242H256"/>
<path class="gr" d="M80,50V266"/>
<path class="gr" d="M140,50V266"/>
<path class="gr" d="M200,50V266"/>
<text x="55" y="66" text-anchor="middle" class="s ac">dept</text>
<text x="110" y="66" text-anchor="middle" class="s ac">name</text>
<text x="170" y="66" text-anchor="middle" class="s ac">amt</text>
<text x="228" y="66" text-anchor="middle" class="s ac">tile</text>
<text x="55" y="90" text-anchor="middle" class="s">A</text>
<text x="110" y="90" text-anchor="middle" class="s">Ana</text>
<text x="170" y="90" text-anchor="middle" class="s">900</text>
<text x="228" y="90" text-anchor="middle" class="s">1</text>
<text x="55" y="114" text-anchor="middle" class="s">A</text>
<text x="110" y="114" text-anchor="middle" class="s">Ben</text>
<text x="170" y="114" text-anchor="middle" class="s">800</text>
<text x="228" y="114" text-anchor="middle" class="s">1</text>
<text x="55" y="138" text-anchor="middle" class="s">A</text>
<text x="110" y="138" text-anchor="middle" class="s">Cy</text>
<text x="170" y="138" text-anchor="middle" class="s">700</text>
<text x="228" y="138" text-anchor="middle" class="s">2</text>
<text x="55" y="162" text-anchor="middle" class="s">A</text>
<text x="110" y="162" text-anchor="middle" class="s">Dee</text>
<text x="170" y="162" text-anchor="middle" class="s">600</text>
<text x="228" y="162" text-anchor="middle" class="s">3</text>
<text x="55" y="186" text-anchor="middle" class="s">A</text>
<text x="110" y="186" text-anchor="middle" class="s">Eli</text>
<text x="170" y="186" text-anchor="middle" class="s">500</text>
<text x="228" y="186" text-anchor="middle" class="s">4</text>
<text x="55" y="210" text-anchor="middle" class="s">B</text>
<text x="110" y="210" text-anchor="middle" class="s">Fay</text>
<text x="170" y="210" text-anchor="middle" class="s">400</text>
<text x="228" y="210" text-anchor="middle" class="s">1</text>
<text x="55" y="234" text-anchor="middle" class="s">B</text>
<text x="110" y="234" text-anchor="middle" class="s">Gus</text>
<text x="170" y="234" text-anchor="middle" class="s">300</text>
<text x="228" y="234" text-anchor="middle" class="s">2</text>
<text x="55" y="258" text-anchor="middle" class="s">B</text>
<text x="110" y="258" text-anchor="middle" class="s">Hal</text>
<text x="170" y="258" text-anchor="middle" class="s">200</text>
<text x="228" y="258" text-anchor="middle" class="s">3</text>
<path class="la" d="M30,194H256"/>
<path class="ln" d="M264,77H270V191H264"/>
<text x="278" y="130" class="s">dept A: 5 rows</text>
<text x="278" y="146" class="s">tiles 2+1+1+1</text>
<path class="la" d="M264,197H270V263H264"/>
<text x="278" y="214" class="s">dept B: 3 rows</text>
<text x="278" y="232" class="s ac">restarts at 1</text>
<text x="278" y="250" class="s wa">tile 4 is empty</text>
</svg>
<figcaption>PARTITION BY dept restarts the tiles in each department; with fewer rows than tiles, the last tile stays empty.</figcaption>
</figure>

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
