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

<figure class="dg">
<svg viewBox="0 0 440 380" role="img" aria-label="Searched CASE on amount: if amount is at least 10000 the result is Large Order and evaluation stops; else if amount is under 10000 it is Small Order; with no ELSE the result is NULL. Rows 12000 and 10000 give Large Order, 450 gives Small Order, a NULL amount gives NULL."><title>Searched CASE on amount: if amount is at least 10000 the result is Large Order and evaluation stops; else if amount is under 10000 it is Small Order; with no ELSE the result is NULL. Rows 12000 and 10000 give Large Order, 450 gives Small Order, a NULL amount gives NULL.</title><desc>Each row walks the WHEN tests top to bottom and stops at the first true one; a NULL amount passes no test and, with no ELSE, gets NULL.</desc>
<defs><marker id="d184am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d184ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d184aw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="20" y="20" class="s mono m">CASE WHEN amount &gt;= 10000 THEN &#x27;Large Order&#x27;</text>
<text x="56" y="36" class="s mono m">WHEN amount &lt; 10000 THEN &#x27;Small Order&#x27;</text>
<text x="20" y="52" class="s mono m">END</text>
<rect class="bxa" x="20" y="72" width="170" height="32" rx="4"/>
<text x="105" y="92" text-anchor="middle" class="s">amount &gt;= 10000 ?</text>
<rect class="bxa" x="20" y="134" width="170" height="32" rx="4"/>
<text x="105" y="154" text-anchor="middle" class="s">amount &lt; 10000 ?</text>
<rect class="bx" x="20" y="196" width="170" height="32" rx="4"/>
<text x="105" y="216" text-anchor="middle" class="s">no ELSE</text>
<path class="lo" d="M190,88H238" marker-end="url(#d184ao)"/>
<text x="214" y="82" text-anchor="middle" class="s ok">yes</text>
<rect class="bxo" x="240" y="72" width="130" height="32" rx="4"/>
<text x="305" y="92" text-anchor="middle" class="s">&#x27;Large Order&#x27;</text>
<text x="378" y="92" class="s m">stop</text>
<path class="lo" d="M190,150H238" marker-end="url(#d184ao)"/>
<text x="214" y="144" text-anchor="middle" class="s ok">yes</text>
<rect class="bxo" x="240" y="134" width="130" height="32" rx="4"/>
<text x="305" y="154" text-anchor="middle" class="s">&#x27;Small Order&#x27;</text>
<text x="378" y="154" class="s m">stop</text>
<path class="lw" d="M190,212H238" marker-end="url(#d184aw)"/>
<rect class="bxw" x="240" y="196" width="130" height="32" rx="4"/>
<text x="305" y="216" text-anchor="middle" class="s">NULL</text>
<path class="ln" d="M105,104V132" marker-end="url(#d184am)"/>
<text x="113" y="124" class="s m">no</text>
<path class="ln" d="M105,166V194" marker-end="url(#d184am)"/>
<text x="113" y="186" class="s m">no</text>
<rect class="bxw" x="132" y="342" width="126" height="18" rx="3"/>
<rect class="ln" x="40" y="252" width="220" height="110" rx="3"/>
<rect class="bxa" x="40" y="252" width="220" height="22" rx="3"/>
<path class="gr" d="M40,296H260"/>
<path class="gr" d="M40,318H260"/>
<path class="gr" d="M40,340H260"/>
<path class="gr" d="M130,252V362"/>
<text x="85" y="267" text-anchor="middle" class="s ac">amount</text>
<text x="195" y="267" text-anchor="middle" class="s ac">result</text>
<text x="85" y="289" text-anchor="middle" class="s">12000</text>
<text x="195" y="289" text-anchor="middle" class="s">Large Order</text>
<text x="85" y="311" text-anchor="middle" class="s">10000</text>
<text x="195" y="311" text-anchor="middle" class="s">Large Order</text>
<text x="85" y="333" text-anchor="middle" class="s">450</text>
<text x="195" y="333" text-anchor="middle" class="s">Small Order</text>
<text x="85" y="355" text-anchor="middle" class="s m">NULL</text>
<text x="195" y="355" text-anchor="middle" class="s m">NULL</text>
<text x="270" y="355" class="s wa">NULL fails both</text>
<text x="270" y="311" class="s m">10000 &gt;= 10000</text>
</svg>
<figcaption>Each row walks the WHEN tests top to bottom and stops at the first true one; a NULL amount passes no test and, with no ELSE, gets NULL.</figcaption>
</figure>

### Source 2: W3Schools — SQL CASE Expression
**URL:** https://www.w3schools.com/sql/sql_case.asp
- The searched CASE: `CASE WHEN condition THEN result ... ELSE result END`.
- The simple CASE: `CASE expression WHEN value THEN result [ELSE result] END`, where the expression is compared to each value.
- A wider set of examples: changing a status column, formatting a value, computing a grade.

<figure class="dg">
<svg viewBox="0 0 440 196" role="img" aria-label="Simple CASE on status: A gives active, P gives paused, X gives other, and NULL also gives other because NULL equals A is not true."><title>Simple CASE on status: A gives active, P gives paused, X gives other, and NULL also gives other because NULL equals A is not true.</title><desc>Simple CASE reads status once and compares it with each WHEN value; X and NULL match nothing and take the ELSE.</desc>
<rect class="bx" x="16" y="16" width="214" height="92" rx="4"/>
<text x="26" y="38" class="s mono">CASE status</text>
<text x="40" y="56" class="s mono">WHEN &#x27;A&#x27; THEN &#x27;active&#x27;</text>
<text x="40" y="74" class="s mono">WHEN &#x27;P&#x27; THEN &#x27;paused&#x27;</text>
<text x="40" y="92" class="s mono">ELSE &#x27;other&#x27; END</text>
<rect class="bxw" x="328" y="114" width="86" height="20" rx="3"/>
<rect class="ln" x="256" y="16" width="160" height="120" rx="3"/>
<rect class="bxa" x="256" y="16" width="160" height="24" rx="3"/>
<path class="gr" d="M256,64H416"/>
<path class="gr" d="M256,88H416"/>
<path class="gr" d="M256,112H416"/>
<path class="gr" d="M326,16V136"/>
<text x="291" y="32" text-anchor="middle" class="s ac">status</text>
<text x="371" y="32" text-anchor="middle" class="s ac">result</text>
<text x="291" y="56" text-anchor="middle" class="s">A</text>
<text x="371" y="56" text-anchor="middle" class="s">active</text>
<text x="291" y="80" text-anchor="middle" class="s">P</text>
<text x="371" y="80" text-anchor="middle" class="s">paused</text>
<text x="291" y="104" text-anchor="middle" class="s">X</text>
<text x="371" y="104" text-anchor="middle" class="s">other</text>
<text x="291" y="128" text-anchor="middle" class="s m">NULL</text>
<text x="371" y="128" text-anchor="middle" class="s">other</text>
<text x="220" y="160" text-anchor="middle" class="s">status is read once, then tested = &#x27;A&#x27;, = &#x27;P&#x27;</text>
<text x="220" y="178" text-anchor="middle" class="s wa">NULL = &#x27;A&#x27; is not true, so NULL takes the ELSE</text>
</svg>
<figcaption>Simple CASE reads status once and compares it with each WHEN value; X and NULL match nothing and take the ELSE.</figcaption>
</figure>

### Source 3: PostgreSQL docs — 9.18. Conditional Expressions
**URL:** https://www.postgresql.org/docs/current/functions-conditional.html
- "The SQL `CASE` expression is a generic conditional expression, similar to if/else statements in other programming languages."
- "If the condition's result is true, the value of the CASE expression is the result that follows the condition, and the remainder of the CASE expression is not processed."
- "If the ELSE clause is omitted and no condition is true, the result is null."
- Companion conditional expressions: COALESCE, NULLIF, GREATEST, LEAST.

<figure class="dg">
<svg viewBox="0 0 460 240" role="img" aria-label="Two CASE orders on scores 95, 70, 30. Testing score &gt;= 50 first labels 95 as pass and never reaches top. Testing score &gt;= 90 first labels 95 as top, 70 as pass, 30 as fail."><title>Two CASE orders on scores 95, 70, 30. Testing score &gt;= 50 first labels 95 as pass and never reaches top. Testing score &gt;= 90 first labels 95 as top, 70 as pass, 30 as fail.</title><desc>CASE stops at the first true WHEN, so the narrow test must come first; in the left order no row can ever get top.</desc>
<text x="120" y="20" text-anchor="middle" class="s wa">wide test first</text>
<rect class="bx" x="15" y="30" width="210" height="62" rx="4"/>
<text x="25" y="50" class="s mono">WHEN score&gt;=50 THEN &#x27;pass&#x27;</text>
<text x="25" y="66" class="s mono">WHEN score&gt;=90 THEN &#x27;top&#x27;</text>
<text x="25" y="82" class="s mono">ELSE &#x27;fail&#x27;</text>
<rect class="bxw" x="112" y="130" width="96" height="20" rx="3"/>
<rect class="ln" x="30" y="104" width="180" height="96" rx="3"/>
<rect class="bxa" x="30" y="104" width="180" height="24" rx="3"/>
<path class="gr" d="M30,152H210"/>
<path class="gr" d="M30,176H210"/>
<path class="gr" d="M110,104V200"/>
<text x="70" y="120" text-anchor="middle" class="s ac">score</text>
<text x="160" y="120" text-anchor="middle" class="s ac">label</text>
<text x="70" y="144" text-anchor="middle" class="s">95</text>
<text x="160" y="144" text-anchor="middle" class="s">pass</text>
<text x="70" y="168" text-anchor="middle" class="s">70</text>
<text x="160" y="168" text-anchor="middle" class="s">pass</text>
<text x="70" y="192" text-anchor="middle" class="s">30</text>
<text x="160" y="192" text-anchor="middle" class="s">fail</text>
<text x="345" y="20" text-anchor="middle" class="s ok">narrow test first</text>
<rect class="bx" x="240" y="30" width="210" height="62" rx="4"/>
<text x="250" y="50" class="s mono">WHEN score&gt;=90 THEN &#x27;top&#x27;</text>
<text x="250" y="66" class="s mono">WHEN score&gt;=50 THEN &#x27;pass&#x27;</text>
<text x="250" y="82" class="s mono">ELSE &#x27;fail&#x27;</text>
<rect class="bxo" x="337" y="130" width="96" height="20" rx="3"/>
<rect class="ln" x="255" y="104" width="180" height="96" rx="3"/>
<rect class="bxa" x="255" y="104" width="180" height="24" rx="3"/>
<path class="gr" d="M255,152H435"/>
<path class="gr" d="M255,176H435"/>
<path class="gr" d="M335,104V200"/>
<text x="295" y="120" text-anchor="middle" class="s ac">score</text>
<text x="385" y="120" text-anchor="middle" class="s ac">label</text>
<text x="295" y="144" text-anchor="middle" class="s">95</text>
<text x="385" y="144" text-anchor="middle" class="s">top</text>
<text x="295" y="168" text-anchor="middle" class="s">70</text>
<text x="385" y="168" text-anchor="middle" class="s">pass</text>
<text x="295" y="192" text-anchor="middle" class="s">30</text>
<text x="385" y="192" text-anchor="middle" class="s">fail</text>
<text x="230" y="226" text-anchor="middle" class="s wa">95 &gt;= 50 is true first, so &#x27;top&#x27; is never reached</text>
</svg>
<figcaption>CASE stops at the first true WHEN, so the narrow test must come first; in the left order no row can ever get top.</figcaption>
</figure>

## The single fact

**A CASE expression is SQL's if/else with two forms — searched CASE (WHEN condition) and simple CASE (CASE expression WHEN value) — that return one result per row by short-circuiting at the first true condition, and return NULL when no condition matches and there is no ELSE.**

## What is still missing

- A full worked example against a real table (lab work, not report text).
- CASE in UPDATE/INSERT/DELETE contexts beyond SELECT.
- The interaction of CASE with window functions and aggregation.
- The next item: feature engineering in SQL.

## Next targets

- Item 186: "Feature engineering in SQL" (feature ideation, selection, creation; flat feature tables)
