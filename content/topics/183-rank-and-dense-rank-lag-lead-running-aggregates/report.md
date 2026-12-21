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

<figure class="dg">
<svg viewBox="0 0 440 244" role="img" aria-label="Scores 90, 88, 85, 85, 80, 78 ranked by score descending. RANK gives 1, 2, 3, 3, 5, 6 and skips 4. DENSE_RANK gives 1, 2, 3, 3, 4, 5 with no gap."><title>Scores 90, 88, 85, 85, 80, 78 ranked by score descending. RANK gives 1, 2, 3, 3, 5, 6 and skips 4. DENSE_RANK gives 1, 2, 3, 3, 4, 5 with no gap.</title><desc>The two 85s tie at 3; after the tie RANK jumps to 5, while DENSE_RANK goes on with 4.</desc>
<text x="220" y="20" text-anchor="middle" class="s mono m">ORDER BY score DESC</text>
<rect class="bxa" x="20" y="106" width="290" height="24" rx="0"/>
<rect class="bxa" x="20" y="130" width="290" height="24" rx="0"/>
<rect class="bxw" x="102" y="156" width="86" height="20" rx="3"/>
<rect class="bxo" x="192" y="156" width="116" height="20" rx="3"/>
<rect class="ln" x="20" y="34" width="290" height="168" rx="3"/>
<rect class="bxa" x="20" y="34" width="290" height="24" rx="3"/>
<path class="gr" d="M20,82H310"/>
<path class="gr" d="M20,106H310"/>
<path class="gr" d="M20,130H310"/>
<path class="gr" d="M20,154H310"/>
<path class="gr" d="M20,178H310"/>
<path class="gr" d="M100,34V202"/>
<path class="gr" d="M190,34V202"/>
<text x="60" y="50" text-anchor="middle" class="s ac">score</text>
<text x="145" y="50" text-anchor="middle" class="s ac">RANK()</text>
<text x="250" y="50" text-anchor="middle" class="s ac">DENSE_RANK()</text>
<text x="60" y="74" text-anchor="middle" class="s">90</text>
<text x="145" y="74" text-anchor="middle" class="s">1</text>
<text x="250" y="74" text-anchor="middle" class="s">1</text>
<text x="60" y="98" text-anchor="middle" class="s">88</text>
<text x="145" y="98" text-anchor="middle" class="s">2</text>
<text x="250" y="98" text-anchor="middle" class="s">2</text>
<text x="60" y="122" text-anchor="middle" class="s">85</text>
<text x="145" y="122" text-anchor="middle" class="s">3</text>
<text x="250" y="122" text-anchor="middle" class="s">3</text>
<text x="60" y="146" text-anchor="middle" class="s">85</text>
<text x="145" y="146" text-anchor="middle" class="s">3</text>
<text x="250" y="146" text-anchor="middle" class="s">3</text>
<text x="60" y="170" text-anchor="middle" class="s">80</text>
<text x="145" y="170" text-anchor="middle" class="s">5</text>
<text x="250" y="170" text-anchor="middle" class="s">4</text>
<text x="60" y="194" text-anchor="middle" class="s">78</text>
<text x="145" y="194" text-anchor="middle" class="s">6</text>
<text x="250" y="194" text-anchor="middle" class="s">5</text>
<path class="la" d="M314,109H320V151H314"/>
<text x="328" y="134" class="s ac">tie: both 3</text>
<text x="318" y="170" class="s wa">RANK: 4 skipped</text>
<text x="220" y="226" text-anchor="middle" class="s ok">DENSE_RANK: no gap, 3 then 4</text>
</svg>
<figcaption>The two 85s tie at 3; after the tie RANK jumps to 5, while DENSE_RANK goes on with 4.</figcaption>
</figure>

### Source 2: SQLServerCentral — LAG() and LEAD()
**URL:** https://www.sqlservercentral.com/articles/sql-window-functions-series-lag-and-lead
- "LAG() and LEAD() are window functions designed to provide a means to fetch data from rows in a relative position to the current row, within a result set."
- Syntax: `LAG(expression [, offset [, default]]) OVER ([PARTITION BY ...] [ORDER BY ...])`.
- Day-over-day: `LAG(sales) OVER(ORDER BY date)` gives `previous_day_sales` and the daily difference.
- Window frame: "By default, the window frame for these functions is between the first row and the current row. If this is not intended... Define your window frame explicitly using the `ROWS BETWEEN` clause."
- Running metrics: "window functions ... provide running totals, moving averages, and other cumulative metrics without altering the granularity of the query result."

<figure class="dg">
<svg viewBox="0 0 440 246" role="img" aria-label="Daily sales 100, 120, 90, 150. For the row of 2026-01-02, LAG gives 100 from the row before and LEAD gives 90 from the row after. LAG is NULL on the first row and LEAD is NULL on the last row."><title>Daily sales 100, 120, 90, 150. For the row of 2026-01-02, LAG gives 100 from the row before and LEAD gives 90 from the row after. LAG is NULL on the first row and LEAD is NULL on the last row.</title><desc>For the current row (highlighted), LAG reads one row back and LEAD reads one row ahead; off the edge the answer is NULL.</desc>
<defs><marker id="d182bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d182ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="220" y="20" text-anchor="middle" class="s mono m">LAG(sales) OVER (ORDER BY date)</text>
<text x="220" y="36" text-anchor="middle" class="s mono m">LEAD(sales) OVER (ORDER BY date)</text>
<rect class="bxa" x="40" y="106" width="360" height="28" rx="0"/>
<rect class="bxo" x="196" y="80" width="58" height="24" rx="3"/>
<rect class="bxo" x="134" y="108" width="58" height="24" rx="3"/>
<rect class="bxa" x="196" y="136" width="58" height="24" rx="3"/>
<rect class="bxa" x="258" y="108" width="58" height="24" rx="3"/>
<rect class="ln" x="40" y="50" width="360" height="140" rx="3"/>
<rect class="bxa" x="40" y="50" width="360" height="28" rx="3"/>
<path class="gr" d="M40,106H400"/>
<path class="gr" d="M40,134H400"/>
<path class="gr" d="M40,162H400"/>
<path class="gr" d="M132,50V190"/>
<path class="gr" d="M194,50V190"/>
<path class="gr" d="M256,50V190"/>
<path class="gr" d="M318,50V190"/>
<text x="86" y="68" text-anchor="middle" class="s ac">date</text>
<text x="163" y="68" text-anchor="middle" class="s ac">LAG</text>
<text x="225" y="68" text-anchor="middle" class="s ac">sales</text>
<text x="287" y="68" text-anchor="middle" class="s ac">LEAD</text>
<text x="359" y="68" text-anchor="middle" class="s ac">sales−LAG</text>
<text x="86" y="96" text-anchor="middle" class="s">2026-01-01</text>
<text x="163" y="96" text-anchor="middle" class="s m">NULL</text>
<text x="225" y="96" text-anchor="middle" class="s">100</text>
<text x="287" y="96" text-anchor="middle" class="s">120</text>
<text x="359" y="96" text-anchor="middle" class="s m">NULL</text>
<text x="86" y="124" text-anchor="middle" class="s">2026-01-02</text>
<text x="163" y="124" text-anchor="middle" class="s">100</text>
<text x="225" y="124" text-anchor="middle" class="s">120</text>
<text x="287" y="124" text-anchor="middle" class="s">90</text>
<text x="359" y="124" text-anchor="middle" class="s">20</text>
<text x="86" y="152" text-anchor="middle" class="s">2026-01-03</text>
<text x="163" y="152" text-anchor="middle" class="s">120</text>
<text x="225" y="152" text-anchor="middle" class="s">90</text>
<text x="287" y="152" text-anchor="middle" class="s">150</text>
<text x="359" y="152" text-anchor="middle" class="s">-30</text>
<text x="86" y="180" text-anchor="middle" class="s">2026-01-04</text>
<text x="163" y="180" text-anchor="middle" class="s">90</text>
<text x="225" y="180" text-anchor="middle" class="s">150</text>
<text x="287" y="180" text-anchor="middle" class="s m">NULL</text>
<text x="359" y="180" text-anchor="middle" class="s">60</text>
<path class="lo" d="M202,101L186,115" marker-end="url(#d182bo)"/>
<path class="la" d="M248,139L264,125" marker-end="url(#d182ba)"/>
<text x="220" y="214" text-anchor="middle" class="s ok">LAG: value 1 row before (NULL on first row)</text>
<text x="220" y="232" text-anchor="middle" class="s ac">LEAD: value 1 row after (NULL on last row)</text>
</svg>
<figcaption>For the current row (highlighted), LAG reads one row back and LEAD reads one row ahead; off the edge the answer is NULL.</figcaption>
</figure>

### Source 3: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- `rank () → bigint`: "Returns the rank of the current row, with gaps; that is, the `row_number` of the first row in its peer group."
- `dense_rank () → bigint`: "Returns the rank of the current row, without gaps; this function effectively counts peer groups."
- `lag`/`lead`: "Returns the row's value `offset` rows before/after the current row within the partition; if there is no such row, returns `default`."

## The single fact

**`RANK()` skips ranks on ties and `DENSE_RANK()` does not; `LAG()` and `LEAD()` fetch the value of the previous or next row in a partition by offset; running totals and moving averages are aggregate functions (SUM/AVG) called with `OVER` and an explicit `ROWS BETWEEN` window frame.**

<figure class="dg">
<svg viewBox="0 0 470 290" role="img" aria-label="Five days of sales 100, 120, 90, 150, 110. Running SUM is 100, 220, 310, 460, 570. The 3-row moving AVG is 100, 110, 103.33, 120, 116.67. For day 4 the SUM frame covers rows 1 to 4 and the AVG frame covers rows 2 to 4."><title>Five days of sales 100, 120, 90, 150, 110. Running SUM is 100, 220, 310, 460, 570. The 3-row moving AVG is 100, 110, 103.33, 120, 116.67. For day 4 the SUM frame covers rows 1 to 4 and the AVG frame covers rows 2 to 4.</title><desc>For day 4, SUM adds every row from the start, while the ROWS BETWEEN 2 PRECEDING frame averages only the last three rows.</desc>
<text x="20" y="20" class="s mono m">SUM(sales) OVER (ORDER BY day)</text>
<text x="20" y="38" class="s mono m">AVG(sales) OVER (ORDER BY day</text>
<text x="34" y="54" class="s mono m">ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)</text>
<rect class="bxa" x="86" y="172" width="320" height="26" rx="0"/>
<rect class="bxo" x="232" y="174" width="88" height="22" rx="3"/>
<rect class="bxo" x="324" y="174" width="80" height="22" rx="3"/>
<rect class="ln" x="86" y="68" width="320" height="156" rx="3"/>
<rect class="bxa" x="86" y="68" width="320" height="26" rx="3"/>
<path class="gr" d="M86,120H406"/>
<path class="gr" d="M86,146H406"/>
<path class="gr" d="M86,172H406"/>
<path class="gr" d="M86,198H406"/>
<path class="gr" d="M174,68V224"/>
<path class="gr" d="M230,68V224"/>
<path class="gr" d="M322,68V224"/>
<text x="130" y="85" text-anchor="middle" class="s ac">day</text>
<text x="202" y="85" text-anchor="middle" class="s ac">sales</text>
<text x="276" y="85" text-anchor="middle" class="s ac">running SUM</text>
<text x="364" y="85" text-anchor="middle" class="s ac">3-row AVG</text>
<text x="130" y="111" text-anchor="middle" class="s">2026-01-01</text>
<text x="202" y="111" text-anchor="middle" class="s">100</text>
<text x="276" y="111" text-anchor="middle" class="s">100</text>
<text x="364" y="111" text-anchor="middle" class="s">100</text>
<text x="130" y="137" text-anchor="middle" class="s">2026-01-02</text>
<text x="202" y="137" text-anchor="middle" class="s">120</text>
<text x="276" y="137" text-anchor="middle" class="s">220</text>
<text x="364" y="137" text-anchor="middle" class="s">110</text>
<text x="130" y="163" text-anchor="middle" class="s">2026-01-03</text>
<text x="202" y="163" text-anchor="middle" class="s">90</text>
<text x="276" y="163" text-anchor="middle" class="s">310</text>
<text x="364" y="163" text-anchor="middle" class="s">103.33</text>
<text x="130" y="189" text-anchor="middle" class="s">2026-01-04</text>
<text x="202" y="189" text-anchor="middle" class="s">150</text>
<text x="276" y="189" text-anchor="middle" class="s">460</text>
<text x="364" y="189" text-anchor="middle" class="s">120</text>
<text x="130" y="215" text-anchor="middle" class="s">2026-01-05</text>
<text x="202" y="215" text-anchor="middle" class="s">110</text>
<text x="276" y="215" text-anchor="middle" class="s">570</text>
<text x="364" y="215" text-anchor="middle" class="s">116.67</text>
<path class="la" d="M80,97H74V195H80"/>
<text x="68" y="144" text-anchor="end" class="s ac">SUM</text>
<text x="68" y="160" text-anchor="end" class="s ac">frame</text>
<path class="lo" d="M412,123H418V195H412"/>
<text x="424" y="157" class="s ok">AVG</text>
<text x="424" y="173" class="s ok">frame</text>
<text x="235" y="252" text-anchor="middle" class="s">day 4: SUM = 100+120+90+150 = 460</text>
<text x="235" y="270" text-anchor="middle" class="s">day 4: AVG = (120+90+150) / 3 = 120</text>
</svg>
<figcaption>For day 4, SUM adds every row from the start, while the ROWS BETWEEN 2 PRECEDING frame averages only the last three rows.</figcaption>
</figure>

## What is still missing

- A full worked example against a real dataset.
- The `percent_rank` and `cume_dist` functions (covered by PostgreSQL in the table, not in the tutorial sources).
- `NTILE` bucketing for quantiles.
- The next SQL item, if the SQL group ends at 183, or the next group.

## Next targets

- Check the SQL group end; the next node after 183 in the PROGRESS.md ledger is the next topic group.
