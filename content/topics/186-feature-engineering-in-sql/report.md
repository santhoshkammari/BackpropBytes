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

<figure class="dg">
<svg viewBox="0 0 450 350" role="img" aria-label="Customers table with Ana, Ben, Cy and orders table with four orders are joined and grouped into one feature row per customer: Ana 3 orders total 120 band high, Ben 1 order total 250 band high, Cy 0 orders total 0 band low."><title>Customers table with Ana, Ben, Cy and orders table with four orders are joined and grouped into one feature row per customer: Ana 3 orders total 120 band high, Ben 1 order total 250 band high, Cy 0 orders total 0 band low.</title><desc>A LEFT JOIN plus GROUP BY turns two related tables into one flat row per customer; CASE turns the total into a label.</desc>
<defs><marker id="d185am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d185aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="70" y="20" text-anchor="middle" class="s m">customers</text>
<rect class="ln" x="20" y="30" width="100" height="88" rx="3"/>
<rect class="bxa" x="20" y="30" width="100" height="22" rx="3"/>
<path class="gr" d="M20,74H120"/>
<path class="gr" d="M20,96H120"/>
<path class="gr" d="M60,30V118"/>
<text x="40" y="45" text-anchor="middle" class="s ac">cid</text>
<text x="90" y="45" text-anchor="middle" class="s ac">name</text>
<text x="40" y="67" text-anchor="middle" class="s">1</text>
<text x="90" y="67" text-anchor="middle" class="s">Ana</text>
<text x="40" y="89" text-anchor="middle" class="s">2</text>
<text x="90" y="89" text-anchor="middle" class="s">Ben</text>
<text x="40" y="111" text-anchor="middle" class="s">3</text>
<text x="90" y="111" text-anchor="middle" class="s">Cy</text>
<text x="310" y="20" text-anchor="middle" class="s m">orders</text>
<rect class="ln" x="230" y="30" width="160" height="110" rx="3"/>
<rect class="bxa" x="230" y="30" width="160" height="22" rx="3"/>
<path class="gr" d="M230,74H390"/>
<path class="gr" d="M230,96H390"/>
<path class="gr" d="M230,118H390"/>
<path class="gr" d="M280,30V140"/>
<path class="gr" d="M320,30V140"/>
<text x="255" y="45" text-anchor="middle" class="s ac">oid</text>
<text x="300" y="45" text-anchor="middle" class="s ac">cid</text>
<text x="355" y="45" text-anchor="middle" class="s ac">amount</text>
<text x="255" y="67" text-anchor="middle" class="s">101</text>
<text x="300" y="67" text-anchor="middle" class="s">1</text>
<text x="355" y="67" text-anchor="middle" class="s">40</text>
<text x="255" y="89" text-anchor="middle" class="s">102</text>
<text x="300" y="89" text-anchor="middle" class="s">1</text>
<text x="355" y="89" text-anchor="middle" class="s">60</text>
<text x="255" y="111" text-anchor="middle" class="s">103</text>
<text x="300" y="111" text-anchor="middle" class="s">2</text>
<text x="355" y="111" text-anchor="middle" class="s">250</text>
<text x="255" y="133" text-anchor="middle" class="s">104</text>
<text x="300" y="133" text-anchor="middle" class="s">1</text>
<text x="355" y="133" text-anchor="middle" class="s">20</text>
<path class="ln" d="M70,120V158" marker-end="url(#d185am)"/>
<path class="ln" d="M310,142V158" marker-end="url(#d185am)"/>
<rect class="bxa" x="60" y="160" width="330" height="44" rx="4"/>
<text x="225" y="178.5" text-anchor="middle" class="s mono">LEFT JOIN orders USING (cid)</text>
<text x="225" y="193.5" text-anchor="middle" class="s mono">GROUP BY cid; CASE on total</text>
<path class="la" d="M225,204V222" marker-end="url(#d185aa)"/>
<rect class="bxo" x="290" y="248" width="52" height="18" rx="3"/>
<rect class="bxo" x="290" y="270" width="52" height="18" rx="3"/>
<rect class="bxo" x="290" y="292" width="52" height="18" rx="3"/>
<rect class="ln" x="56" y="224" width="288" height="88" rx="3"/>
<rect class="bxa" x="56" y="224" width="288" height="22" rx="3"/>
<path class="gr" d="M56,268H344"/>
<path class="gr" d="M56,290H344"/>
<path class="gr" d="M96,224V312"/>
<path class="gr" d="M152,224V312"/>
<path class="gr" d="M228,224V312"/>
<path class="gr" d="M288,224V312"/>
<text x="76" y="239" text-anchor="middle" class="s ac">cid</text>
<text x="124" y="239" text-anchor="middle" class="s ac">name</text>
<text x="190" y="239" text-anchor="middle" class="s ac">n_orders</text>
<text x="258" y="239" text-anchor="middle" class="s ac">total</text>
<text x="316" y="239" text-anchor="middle" class="s ac">band</text>
<text x="76" y="261" text-anchor="middle" class="s">1</text>
<text x="124" y="261" text-anchor="middle" class="s">Ana</text>
<text x="190" y="261" text-anchor="middle" class="s">3</text>
<text x="258" y="261" text-anchor="middle" class="s">120</text>
<text x="316" y="261" text-anchor="middle" class="s">high</text>
<text x="76" y="283" text-anchor="middle" class="s">2</text>
<text x="124" y="283" text-anchor="middle" class="s">Ben</text>
<text x="190" y="283" text-anchor="middle" class="s">1</text>
<text x="258" y="283" text-anchor="middle" class="s">250</text>
<text x="316" y="283" text-anchor="middle" class="s">high</text>
<text x="76" y="305" text-anchor="middle" class="s">3</text>
<text x="124" y="305" text-anchor="middle" class="s">Cy</text>
<text x="190" y="305" text-anchor="middle" class="s">0</text>
<text x="258" y="305" text-anchor="middle" class="s">0</text>
<text x="316" y="305" text-anchor="middle" class="s">low</text>
<text x="225" y="336" text-anchor="middle" class="s m">band = CASE WHEN total &gt;= 100 THEN high ELSE low</text>
</svg>
<figcaption>A LEFT JOIN plus GROUP BY turns two related tables into one flat row per customer; CASE turns the total into a label.</figcaption>
</figure>

### Source 2: dotData — Practical Guide for Feature Engineering of Time Series Data
**URL:** https://dotdata.com/blog/practical-guide-for-feature-engineering-of-time-series-data
- "Feature engineering ... involves selecting and transforming raw data into meaningful features that can enhance the accuracy of predictive statistical models."
- Three feature types: lagged variables, moving window statistics, and time-based features.
- Four features built: lag, window, time-based, combined; code in pandas and SQL.

### Source 3: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- `lag`/`lead` for lag features; aggregate functions with `OVER` for rolling-window features; `row_number`, `rank`, `dense_rank`, `ntile` for segmentation.

<figure class="dg">
<svg viewBox="0 0 420 290" role="img" aria-label="Daily sales 50, 70, 90, 80 from 2026-10-29 to 2026-11-01 with three feature columns: lag_1 is NULL, 50, 70, 90; avg_3 is 50, 60, 70, 80; dow is 4, 5, 6, 0."><title>Daily sales 50, 70, 90, 80 from 2026-10-29 to 2026-11-01 with three feature columns: lag_1 is NULL, 50, 70, 90; avg_3 is 50, 60, 70, 80; dow is 4, 5, 6, 0.</title><desc>One row per day keeps its raw sales and gains a lag feature, a moving-window feature and a time-based feature.</desc>
<rect class="bx" x="39" y="40" width="342" height="24" rx="0"/>
<rect class="bxa" x="189" y="42" width="56" height="20" rx="3"/>
<rect class="bxa" x="249" y="42" width="60" height="20" rx="3"/>
<rect class="bxa" x="313" y="42" width="66" height="20" rx="3"/>
<rect class="ln" x="39" y="16" width="342" height="144" rx="3"/>
<rect class="bxa" x="39" y="16" width="342" height="24" rx="3"/>
<path class="gr" d="M39,64H381"/>
<path class="gr" d="M39,88H381"/>
<path class="gr" d="M39,112H381"/>
<path class="gr" d="M39,136H381"/>
<path class="gr" d="M131,16V160"/>
<path class="gr" d="M187,16V160"/>
<path class="gr" d="M247,16V160"/>
<path class="gr" d="M311,16V160"/>
<text x="85" y="32" text-anchor="middle" class="s ac">date</text>
<text x="159" y="32" text-anchor="middle" class="s ac">sales</text>
<text x="217" y="32" text-anchor="middle" class="s ac">lag_1</text>
<text x="279" y="32" text-anchor="middle" class="s ac">avg_3</text>
<text x="346" y="32" text-anchor="middle" class="s ac">dow</text>
<text x="85" y="56" text-anchor="middle" class="s m">raw</text>
<text x="159" y="56" text-anchor="middle" class="s m">raw</text>
<text x="217" y="56" text-anchor="middle" class="s ac">lag</text>
<text x="279" y="56" text-anchor="middle" class="s ac">window</text>
<text x="346" y="56" text-anchor="middle" class="s ac">time</text>
<text x="85" y="80" text-anchor="middle" class="s">2026-10-29</text>
<text x="159" y="80" text-anchor="middle" class="s">50</text>
<text x="217" y="80" text-anchor="middle" class="s m">NULL</text>
<text x="279" y="80" text-anchor="middle" class="s">50</text>
<text x="346" y="80" text-anchor="middle" class="s">4</text>
<text x="85" y="104" text-anchor="middle" class="s">2026-10-30</text>
<text x="159" y="104" text-anchor="middle" class="s">70</text>
<text x="217" y="104" text-anchor="middle" class="s">50</text>
<text x="279" y="104" text-anchor="middle" class="s">60</text>
<text x="346" y="104" text-anchor="middle" class="s">5</text>
<text x="85" y="128" text-anchor="middle" class="s">2026-10-31</text>
<text x="159" y="128" text-anchor="middle" class="s">90</text>
<text x="217" y="128" text-anchor="middle" class="s">70</text>
<text x="279" y="128" text-anchor="middle" class="s">70</text>
<text x="346" y="128" text-anchor="middle" class="s">6</text>
<text x="85" y="152" text-anchor="middle" class="s">2026-11-01</text>
<text x="159" y="152" text-anchor="middle" class="s">80</text>
<text x="217" y="152" text-anchor="middle" class="s">90</text>
<text x="279" y="152" text-anchor="middle" class="s">80</text>
<text x="346" y="152" text-anchor="middle" class="s">0</text>
<text x="20" y="184" class="s mono">lag_1 = LAG(sales) OVER (ORDER BY date)</text>
<text x="20" y="204" class="s mono">avg_3 = AVG(sales) OVER (ORDER BY date</text>
<text x="92" y="222" class="s mono">ROWS BETWEEN 2 PRECEDING</text>
<text x="92" y="240" class="s mono">AND CURRENT ROW)</text>
<text x="20" y="260" class="s mono">dow   = EXTRACT(DOW FROM date)</text>
<text x="92" y="278" class="s m">0 = Sunday, 6 = Saturday</text>
</svg>
<figcaption>One row per day keeps its raw sales and gains a lag feature, a moving-window feature and a time-based feature.</figcaption>
</figure>

## The single fact

**Feature engineering in SQL is the creation of a flat feature table by combining related tables with joins, transforming values with CASE, and computing lag, window, and rank-based columns with window functions — the SQL verbs that turn raw transaction data into model-ready features.**

## What is still missing

- A full worked example building a complete flat feature table (lab work, not report text).
- The pandas-side equivalents of each SQL feature (mentioned, not built).
- The next item: date and time features, which are the calendar-derived subset of feature engineering.

## Next targets

- Item 187: "Date and time features" (day of week, month, holidays, lag-by-date)
