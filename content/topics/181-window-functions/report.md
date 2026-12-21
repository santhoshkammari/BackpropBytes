# 181 — Window functions

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A window function runs a calculation across rows related to the current row, inside a window defined by `OVER`. The contrast with an aggregate is the first thing to nail: an aggregate returns one row per group, a window function returns one value per row. PostgreSQL defines window functions to "perform calculations across sets of rows that are related to the current query row". Nailbang describes the same: "they often lead to more efficient queries as compared to self-joins or subqueries... provide running totals, moving averages, and other cumulative metrics without altering the granularity of the query result." The pieces that decide every window calculation are: the function, the window filter `PARTITION BY`, the order `ORDER BY` in the window, and the frame. Soft window functions: aggregation like SUM can be used as a window function when `OVER` follows the call. The framework of functions that matter for analytics: ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, FIRST_VALUE, LAST_VALUE, NTILE, plus percent_rank and cume_dist. The longer list from the reference covers all of them.

<figure class="dg">
<svg viewBox="0 0 420 366" role="img" aria-label="The pay table has 5 rows in two departments. SUM with GROUP BY dept gives 2 rows: Eng 100, Ops 50. SUM OVER PARTITION BY dept keeps all 5 rows and adds the department total to each: 100 for the three Eng rows, 50 for the two Ops rows."><title>The pay table has 5 rows in two departments. SUM with GROUP BY dept gives 2 rows: Eng 100, Ops 50. SUM OVER PARTITION BY dept keeps all 5 rows and adds the department total to each: 100 for the three Eng rows, 50 for the two Ops rows.</title><desc>Same sum, two shapes: GROUP BY folds each group into one row; OVER (PARTITION BY) keeps every row and writes the group value beside it.</desc>
<defs><marker id="d180a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d180a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="210" y="20" text-anchor="middle" class="s m">pay (5 rows)</text>
<rect class="bxa" x="115" y="26" width="190" height="20" rx="3"/>
<text x="145" y="40" text-anchor="middle" class="s">dept</text>
<text x="205" y="40" text-anchor="middle" class="s">name</text>
<text x="270" y="40" text-anchor="middle" class="s">amount</text>
<rect class="bxa" x="115" y="46" width="190" height="20" rx="0"/>
<text x="145" y="60" text-anchor="middle" class="s">Eng</text>
<text x="205" y="60" text-anchor="middle" class="s">Ana</text>
<text x="270" y="60" text-anchor="middle" class="s">50</text>
<rect class="bxa" x="115" y="66" width="190" height="20" rx="0"/>
<text x="145" y="80" text-anchor="middle" class="s">Eng</text>
<text x="205" y="80" text-anchor="middle" class="s">Ben</text>
<text x="270" y="80" text-anchor="middle" class="s">30</text>
<rect class="bxa" x="115" y="86" width="190" height="20" rx="0"/>
<text x="145" y="100" text-anchor="middle" class="s">Eng</text>
<text x="205" y="100" text-anchor="middle" class="s">Cai</text>
<text x="270" y="100" text-anchor="middle" class="s">20</text>
<rect class="bxo" x="115" y="106" width="190" height="20" rx="0"/>
<text x="145" y="120" text-anchor="middle" class="s">Ops</text>
<text x="205" y="120" text-anchor="middle" class="s">Dev</text>
<text x="270" y="120" text-anchor="middle" class="s">40</text>
<rect class="bxo" x="115" y="126" width="190" height="20" rx="0"/>
<text x="145" y="140" text-anchor="middle" class="s">Ops</text>
<text x="205" y="140" text-anchor="middle" class="s">Eve</text>
<text x="270" y="140" text-anchor="middle" class="s">10</text>
<path class="gr" d="M175,26V146"/>
<path class="gr" d="M235,26V146"/>
<path class="ln" d="M150,148L90,174" marker-end="url(#d180a1)"/>
<path class="la" d="M270,148L300,174" marker-end="url(#d180a2)"/>
<text x="85" y="192" text-anchor="middle" class="s mono">SUM(amount)</text>
<text x="85" y="208" text-anchor="middle" class="s mono">GROUP BY dept</text>
<text x="300" y="192" text-anchor="middle" class="s mono ac">SUM(amount) OVER</text>
<text x="300" y="208" text-anchor="middle" class="s mono ac">(PARTITION BY dept)</text>
<rect class="bxa" x="20" y="218" width="130" height="20" rx="3"/>
<text x="50" y="232" text-anchor="middle" class="s">dept</text>
<text x="115" y="232" text-anchor="middle" class="s">sum</text>
<rect class="bxa" x="20" y="238" width="130" height="20" rx="0"/>
<text x="50" y="252" text-anchor="middle" class="s">Eng</text>
<text x="115" y="252" text-anchor="middle" class="s">100</text>
<rect class="bxo" x="20" y="258" width="130" height="20" rx="0"/>
<text x="50" y="272" text-anchor="middle" class="s">Ops</text>
<text x="115" y="272" text-anchor="middle" class="s">50</text>
<path class="gr" d="M80,218V278"/>
<rect class="bxa" x="190" y="218" width="220" height="20" rx="3"/>
<text x="215" y="232" text-anchor="middle" class="s">dept</text>
<text x="265" y="232" text-anchor="middle" class="s">name</text>
<text x="322" y="232" text-anchor="middle" class="s">amount</text>
<text x="382" y="232" text-anchor="middle" class="s">total</text>
<rect class="bxa" x="190" y="238" width="220" height="20" rx="0"/>
<text x="215" y="252" text-anchor="middle" class="s">Eng</text>
<text x="265" y="252" text-anchor="middle" class="s">Ana</text>
<text x="322" y="252" text-anchor="middle" class="s">50</text>
<text x="382" y="252" text-anchor="middle" class="s">100</text>
<rect class="bxa" x="190" y="258" width="220" height="20" rx="0"/>
<text x="215" y="272" text-anchor="middle" class="s">Eng</text>
<text x="265" y="272" text-anchor="middle" class="s">Ben</text>
<text x="322" y="272" text-anchor="middle" class="s">30</text>
<text x="382" y="272" text-anchor="middle" class="s">100</text>
<rect class="bxa" x="190" y="278" width="220" height="20" rx="0"/>
<text x="215" y="292" text-anchor="middle" class="s">Eng</text>
<text x="265" y="292" text-anchor="middle" class="s">Cai</text>
<text x="322" y="292" text-anchor="middle" class="s">20</text>
<text x="382" y="292" text-anchor="middle" class="s">100</text>
<rect class="bxo" x="190" y="298" width="220" height="20" rx="0"/>
<text x="215" y="312" text-anchor="middle" class="s">Ops</text>
<text x="265" y="312" text-anchor="middle" class="s">Dev</text>
<text x="322" y="312" text-anchor="middle" class="s">40</text>
<text x="382" y="312" text-anchor="middle" class="s">50</text>
<rect class="bxo" x="190" y="318" width="220" height="20" rx="0"/>
<text x="215" y="332" text-anchor="middle" class="s">Ops</text>
<text x="265" y="332" text-anchor="middle" class="s">Eve</text>
<text x="322" y="332" text-anchor="middle" class="s">10</text>
<text x="382" y="332" text-anchor="middle" class="s">50</text>
<path class="gr" d="M240,218V338"/>
<path class="gr" d="M290,218V338"/>
<path class="gr" d="M354,218V338"/>
<text x="85" y="296" text-anchor="middle" class="s m">2 rows: one per group</text>
<text x="300" y="356" text-anchor="middle" class="s ac">5 rows: one per row</text>
</svg>
<figcaption>Same sum, two shapes: GROUP BY folds each group into one row; OVER (PARTITION BY) keeps every row and writes the group value beside it.</figcaption>
</figure>

## Deep reads

### Source 1: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- "*Window functions* provide the ability to perform calculations across sets of rows that are related to the current query row."
- "These functions *must* be invoked using window function syntax, i.e., an `OVER` clause is required."
- `row_number`: "Returns the number of the current row within its partition, counting from 1."
- `rank`: "with gaps"; `dense_rank`: "without gaps; this function effectively counts peer groups."

<figure class="dg">
<svg viewBox="0 0 420 210" role="img" aria-label="Four scores ordered high to low: Ana 90, Ben 85, Cai 85, Dev 70. row_number gives 1, 2, 3, 4. rank gives 1, 2, 2, 4 with a gap. dense_rank gives 1, 2, 2, 3 with no gap."><title>Four scores ordered high to low: Ana 90, Ben 85, Cai 85, Dev 70. row_number gives 1, 2, 3, 4. rank gives 1, 2, 2, 4 with a gap. dense_rank gives 1, 2, 2, 3 with no gap.</title><desc>Ben and Cai tie at 85: row_number still splits them, rank shares 2 and skips 3, dense_rank shares 2 and goes on to 3.</desc>
<text x="210" y="16" text-anchor="middle" class="s mono">OVER (ORDER BY score DESC)</text>
<rect class="bxa" x="33" y="28" width="354" height="22" rx="3"/>
<text x="58" y="44" text-anchor="middle" class="s">name</text>
<text x="111" y="44" text-anchor="middle" class="s">score</text>
<text x="187" y="44" text-anchor="middle" class="s">row_number</text>
<text x="263" y="44" text-anchor="middle" class="s">rank</text>
<text x="339" y="44" text-anchor="middle" class="s">dense_rank</text>
<rect class="bx" x="33" y="50" width="354" height="22" rx="0"/>
<text x="58" y="66" text-anchor="middle" class="s">Ana</text>
<text x="111" y="66" text-anchor="middle" class="s">90</text>
<text x="187" y="66" text-anchor="middle" class="s">1</text>
<text x="263" y="66" text-anchor="middle" class="s">1</text>
<text x="339" y="66" text-anchor="middle" class="s">1</text>
<rect class="bxa" x="33" y="72" width="354" height="22" rx="0"/>
<text x="58" y="88" text-anchor="middle" class="s">Ben</text>
<text x="111" y="88" text-anchor="middle" class="s">85</text>
<text x="187" y="88" text-anchor="middle" class="s">2</text>
<text x="263" y="88" text-anchor="middle" class="s">2</text>
<text x="339" y="88" text-anchor="middle" class="s">2</text>
<rect class="bxa" x="33" y="94" width="354" height="22" rx="0"/>
<text x="58" y="110" text-anchor="middle" class="s">Cai</text>
<text x="111" y="110" text-anchor="middle" class="s">85</text>
<text x="187" y="110" text-anchor="middle" class="s">3</text>
<text x="263" y="110" text-anchor="middle" class="s">2</text>
<text x="339" y="110" text-anchor="middle" class="s">2</text>
<rect class="bx" x="33" y="116" width="354" height="22" rx="0"/>
<text x="58" y="132" text-anchor="middle" class="s">Dev</text>
<text x="111" y="132" text-anchor="middle" class="s">70</text>
<text x="187" y="132" text-anchor="middle" class="s">4</text>
<text x="263" y="132" text-anchor="middle" class="s">4</text>
<text x="339" y="132" text-anchor="middle" class="s">3</text>
<path class="gr" d="M83,28V138"/>
<path class="gr" d="M139,28V138"/>
<path class="gr" d="M235,28V138"/>
<path class="gr" d="M291,28V138"/>
<rect class="bxw" x="143" y="96" width="88" height="18" rx="3" fill="none"/>
<rect class="bxw" x="239" y="118" width="48" height="18" rx="3" fill="none"/>
<rect class="bxo" x="295" y="118" width="88" height="18" rx="3" fill="none"/>
<text x="40" y="162" class="s">row_number: tie still split 2, 3</text>
<text x="40" y="180" class="s wa">rank: tie shares 2, next is 4 (gap)</text>
<text x="40" y="198" class="s ok">dense_rank: tie shares 2, next is 3 (no gap)</text>
</svg>
<figcaption>Ben and Cai tie at 85: row_number still splits them, rank shares 2 and skips 3, dense_rank shares 2 and goes on to 3.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 202" role="img" aria-label="Four months with amt 10, 14, 9, 15. LAG of amt copies the value from one row before: NULL, 10, 14, 9. LEAD copies the value from one row after: 14, 9, 15, NULL."><title>Four months with amt 10, 14, 9, 15. LAG of amt copies the value from one row before: NULL, 10, 14, 9. LEAD copies the value from one row after: 14, 9, 15, NULL.</title><desc>LAG shifts the column down one row and LEAD shifts it up one row; the empty end gets NULL (or the default you pass).</desc>
<defs><marker id="d180c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d180c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="210" y="16" text-anchor="middle" class="s mono">OVER (ORDER BY month)</text>
<rect class="bxa" x="58" y="28" width="280" height="24" rx="3"/>
<text x="86" y="46" text-anchor="middle" class="s">month</text>
<text x="156" y="46" text-anchor="middle" class="s">LAG(amt)</text>
<text x="226" y="46" text-anchor="middle" class="s">amt</text>
<text x="296" y="46" text-anchor="middle" class="s">LEAD(amt)</text>
<rect class="bx" x="58" y="52" width="280" height="24" rx="0"/>
<text x="86" y="70" text-anchor="middle" class="s">1</text>
<text x="156" y="70" text-anchor="middle" class="s">NULL</text>
<text x="226" y="70" text-anchor="middle" class="s">10</text>
<text x="296" y="70" text-anchor="middle" class="s">14</text>
<rect class="bx" x="58" y="76" width="280" height="24" rx="0"/>
<text x="86" y="94" text-anchor="middle" class="s">2</text>
<text x="156" y="94" text-anchor="middle" class="s">10</text>
<text x="226" y="94" text-anchor="middle" class="s">14</text>
<text x="296" y="94" text-anchor="middle" class="s">9</text>
<rect class="bx" x="58" y="100" width="280" height="24" rx="0"/>
<text x="86" y="118" text-anchor="middle" class="s">3</text>
<text x="156" y="118" text-anchor="middle" class="s">14</text>
<text x="226" y="118" text-anchor="middle" class="s">9</text>
<text x="296" y="118" text-anchor="middle" class="s">15</text>
<rect class="bx" x="58" y="124" width="280" height="24" rx="0"/>
<text x="86" y="142" text-anchor="middle" class="s">4</text>
<text x="156" y="142" text-anchor="middle" class="s">9</text>
<text x="226" y="142" text-anchor="middle" class="s">15</text>
<text x="296" y="142" text-anchor="middle" class="s">NULL</text>
<path class="gr" d="M114,28V148"/>
<path class="gr" d="M198,28V148"/>
<path class="gr" d="M254,28V148"/>
<path class="la" d="M210,66.0L176,85.0" marker-end="url(#d180c1)"/>
<path class="la" d="M210,90.0L176,109.0" marker-end="url(#d180c1)"/>
<path class="la" d="M210,114.0L176,133.0" marker-end="url(#d180c1)"/>
<path class="lo" d="M242,86.0L278,67.0" marker-end="url(#d180c2)"/>
<path class="lo" d="M242,110.0L278,91.0" marker-end="url(#d180c2)"/>
<path class="lo" d="M242,134.0L278,115.0" marker-end="url(#d180c2)"/>
<rect class="bxw" x="128" y="55" width="56" height="18" rx="3" fill="none"/>
<rect class="bxw" x="268" y="127" width="56" height="18" rx="3" fill="none"/>
<text x="40" y="172" class="s ac">LAG: amt from 1 row before (none for row 1)</text>
<text x="40" y="190" class="s ok">LEAD: amt from 1 row after (none for row 4)</text>
</svg>
<figcaption>LAG shifts the column down one row and LEAD shifts it up one row; the empty end gets NULL (or the default you pass).</figcaption>
</figure>

## The single fact

**A window function performs a calculation across rows within a window defined by `OVER` with `PARTITION BY` and `ORDER BY`; it returns one value per row, unlike an aggregate that returns one value per group, and the six core window functions are ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD and NTILE.**

## What is still missing

- Physical execution of window functions in the query plan: sort-merge vs window aggregates.
- The window frame and its explicit `ROWS BETWEEN` in detail, beyond the LAG/LEAD warning.
- `OVER` with `GROUP BY` window functions in OLAP/MDX.
- The next item: ROW_NUMBER for deduplication, where the row numbering is applied to a duplicate key.

## Next targets

- Item 182: "ROW_NUMBER for deduplication" (identify duplicates, rank them, delete extras)
