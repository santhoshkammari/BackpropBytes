# 187 — Date and time features

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A date/time column is one column that yields many features: day of week, month, whether it is a weekend, whether it is a holiday, the gap since the previous row. The dotData time-series guide is the motivation: "Time-based features such as the day of the week, the month of the year, holiday indicators, seasonality, and other time-related patterns can be valuable for predictions," with the concrete case that "if certain products tend to have higher average sales on weekends, incorporating the day of the week as a feature can improve the accuracy of the forecasting model." The PostgreSQL §9.9 date/time function catalog supplies the verbs: `EXTRACT`/`date_part` pull the components (year, month, day, hour, minute, second, day of week), `date_trunc` and `date_bin` bucket timestamps into windows, and `AT TIME ZONE` makes time-zone-aware day-of-week features. The PostgreSQL §9.22 window-function reference supplies the temporal mechanism: `LAG` and `LEAD` fetch the previous/next row's value within a date-ordered partition, so `ORDER BY event_date` is what makes a lag feature date-aware rather than row-ordered.

## Deep reads

### Source 1: dotData — Practical Guide for Feature Engineering of Time Series Data
**URL:** https://dotdata.com/blog/practical-guide-for-feature-engineering-of-time-series-data
- "Time-based features such as the day of the week, the month of the year, holiday indicators, seasonality, and other time-related patterns can be valuable for predictions."
- "if certain products tend to have higher average sales on weekends, incorporating the day of the week as a feature can improve the accuracy of the forecasting model."
- The time-based feature set: day of week, weekend flags, and holiday indicators from the holidays dataset.

<figure class="dg">
<svg viewBox="0 0 420 236" role="img" aria-label="Four dates expanded into features: 2026-10-30 is dow 5, not weekend; 2026-10-31 is dow 6, weekend; 2026-11-01 is dow 0, weekend; 2026-12-25 is dow 5 and a holiday."><title>Four dates expanded into features: 2026-10-30 is dow 5, not weekend; 2026-10-31 is dow 6, weekend; 2026-11-01 is dow 0, weekend; 2026-12-25 is dow 5 and a holiday.</title><desc>One date column becomes year, month, day of week, a weekend flag and a holiday flag.</desc>
<text x="256" y="18" text-anchor="middle" class="s ac">all derived from date</text>
<path class="la" d="M125,34V28H387V34"/>
<rect class="bxo" x="261" y="90" width="62" height="20" rx="3"/>
<rect class="bxo" x="261" y="114" width="62" height="20" rx="3"/>
<rect class="bxo" x="327" y="138" width="62" height="20" rx="3"/>
<rect class="ln" x="29" y="40" width="362" height="120" rx="3"/>
<rect class="bxa" x="29" y="40" width="362" height="24" rx="3"/>
<path class="gr" d="M29,88H391"/>
<path class="gr" d="M29,112H391"/>
<path class="gr" d="M29,136H391"/>
<path class="gr" d="M121,40V160"/>
<path class="gr" d="M169,40V160"/>
<path class="gr" d="M219,40V160"/>
<path class="gr" d="M259,40V160"/>
<path class="gr" d="M325,40V160"/>
<text x="75" y="56" text-anchor="middle" class="s ac">date</text>
<text x="145" y="56" text-anchor="middle" class="s ac">year</text>
<text x="194" y="56" text-anchor="middle" class="s ac">month</text>
<text x="239" y="56" text-anchor="middle" class="s ac">dow</text>
<text x="292" y="56" text-anchor="middle" class="s ac">weekend</text>
<text x="358" y="56" text-anchor="middle" class="s ac">holiday</text>
<text x="75" y="80" text-anchor="middle" class="s">2026-10-30</text>
<text x="145" y="80" text-anchor="middle" class="s">2026</text>
<text x="194" y="80" text-anchor="middle" class="s">10</text>
<text x="239" y="80" text-anchor="middle" class="s">5</text>
<text x="292" y="80" text-anchor="middle" class="s">0</text>
<text x="358" y="80" text-anchor="middle" class="s">0</text>
<text x="75" y="104" text-anchor="middle" class="s">2026-10-31</text>
<text x="145" y="104" text-anchor="middle" class="s">2026</text>
<text x="194" y="104" text-anchor="middle" class="s">10</text>
<text x="239" y="104" text-anchor="middle" class="s">6</text>
<text x="292" y="104" text-anchor="middle" class="s">1</text>
<text x="358" y="104" text-anchor="middle" class="s">0</text>
<text x="75" y="128" text-anchor="middle" class="s">2026-11-01</text>
<text x="145" y="128" text-anchor="middle" class="s">2026</text>
<text x="194" y="128" text-anchor="middle" class="s">11</text>
<text x="239" y="128" text-anchor="middle" class="s">0</text>
<text x="292" y="128" text-anchor="middle" class="s">1</text>
<text x="358" y="128" text-anchor="middle" class="s">0</text>
<text x="75" y="152" text-anchor="middle" class="s">2026-12-25</text>
<text x="145" y="152" text-anchor="middle" class="s">2026</text>
<text x="194" y="152" text-anchor="middle" class="s">12</text>
<text x="239" y="152" text-anchor="middle" class="s">5</text>
<text x="292" y="152" text-anchor="middle" class="s">0</text>
<text x="358" y="152" text-anchor="middle" class="s">1</text>
<text x="20" y="180" class="s mono">year, month, dow = EXTRACT(... FROM date)</text>
<text x="20" y="198" class="s mono">weekend = CASE WHEN dow IN (0, 6) THEN 1</text>
<text x="20" y="216" class="s mono">holiday = 1 if date is in a holiday table</text>
</svg>
<figcaption>One date column becomes year, month, day of week, a weekend flag and a holiday flag.</figcaption>
</figure>

### Source 2: PostgreSQL docs — 9.9. Date/Time Functions and Operators
**URL:** https://www.postgresql.org/docs/current/functions-datetime.html
- Subsections: `EXTRACT`, `date_part`; `date_trunc`; `date_bin`; `AT TIME ZONE` and `AT LOCAL`; Current Date/Time.
- "date_part" and "EXTRACT" extract components (year, month, day, hour, minute, second, day of week, etc.) from a date or timestamp.
- Date/time arithmetic operators: `date + integer` (add days), `date + interval`, `date - date` (days elapsed), `timestamp + interval`.

### Source 3: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- `lag` (*`value`* [, *`offset`* [, *`default`*]]): "Returns value evaluated at the row that is offset rows before the current row within the partition."
- `lead`: the after-row counterpart.

<figure class="dg">
<svg viewBox="0 0 450 222" role="img" aria-label="Rows stored in the order 03-10, 03-02, 03-15, 03-03 are sorted by event_date for the window. LAG gives the previous date, and the gaps are NULL, 1, 7 and 5 days."><title>Rows stored in the order 03-10, 03-02, 03-15, 03-03 are sorted by event_date for the window. LAG gives the previous date, and the gaps are NULL, 1, 7 and 5 days.</title><desc>The window sorts rows by event_date first, so LAG gives the true previous event and the day gaps make sense.</desc>
<defs><marker id="d186bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="79" y="20" text-anchor="middle" class="s m">as stored</text>
<rect class="ln" x="16" y="32" width="126" height="130" rx="3"/>
<rect class="bxa" x="16" y="32" width="126" height="26" rx="3"/>
<path class="gr" d="M16,84H142"/>
<path class="gr" d="M16,110H142"/>
<path class="gr" d="M16,136H142"/>
<path class="gr" d="M50,32V162"/>
<text x="33" y="49" text-anchor="middle" class="s ac">id</text>
<text x="96" y="49" text-anchor="middle" class="s ac">event_date</text>
<text x="33" y="75" text-anchor="middle" class="s">1</text>
<text x="96" y="75" text-anchor="middle" class="s">2026-03-10</text>
<text x="33" y="101" text-anchor="middle" class="s">2</text>
<text x="96" y="101" text-anchor="middle" class="s">2026-03-02</text>
<text x="33" y="127" text-anchor="middle" class="s">3</text>
<text x="96" y="127" text-anchor="middle" class="s">2026-03-15</text>
<text x="33" y="153" text-anchor="middle" class="s">4</text>
<text x="96" y="153" text-anchor="middle" class="s">2026-03-03</text>
<text x="313" y="20" text-anchor="middle" class="s ac">OVER (ORDER BY event_date)</text>
<rect class="bxo" x="382" y="86" width="46" height="22" rx="3"/>
<rect class="bxo" x="382" y="112" width="46" height="22" rx="3"/>
<rect class="bxo" x="382" y="138" width="46" height="22" rx="3"/>
<rect class="ln" x="196" y="32" width="234" height="130" rx="3"/>
<rect class="bxa" x="196" y="32" width="234" height="26" rx="3"/>
<path class="gr" d="M196,84H430"/>
<path class="gr" d="M196,110H430"/>
<path class="gr" d="M196,136H430"/>
<path class="gr" d="M288,32V162"/>
<path class="gr" d="M380,32V162"/>
<text x="242" y="49" text-anchor="middle" class="s ac">event_date</text>
<text x="334" y="49" text-anchor="middle" class="s ac">prev</text>
<text x="405" y="49" text-anchor="middle" class="s ac">gap</text>
<text x="242" y="75" text-anchor="middle" class="s">2026-03-02</text>
<text x="334" y="75" text-anchor="middle" class="s m">NULL</text>
<text x="405" y="75" text-anchor="middle" class="s m">NULL</text>
<text x="242" y="101" text-anchor="middle" class="s">2026-03-03</text>
<text x="334" y="101" text-anchor="middle" class="s">2026-03-02</text>
<text x="405" y="101" text-anchor="middle" class="s">1</text>
<text x="242" y="127" text-anchor="middle" class="s">2026-03-10</text>
<text x="334" y="127" text-anchor="middle" class="s">2026-03-03</text>
<text x="405" y="127" text-anchor="middle" class="s">7</text>
<text x="242" y="153" text-anchor="middle" class="s">2026-03-15</text>
<text x="334" y="153" text-anchor="middle" class="s">2026-03-10</text>
<text x="405" y="153" text-anchor="middle" class="s">5</text>
<path class="ln" d="M144,71C170,71 170,123 194,123" marker-end="url(#d186bm)"/>
<path class="ln" d="M144,97C170,97 170,71 194,71" marker-end="url(#d186bm)"/>
<path class="ln" d="M144,123C170,123 170,149 194,149" marker-end="url(#d186bm)"/>
<path class="ln" d="M144,149C170,149 170,97 194,97" marker-end="url(#d186bm)"/>
<text x="225" y="186" text-anchor="middle" class="s">prev = LAG(event_date), gap = event_date − prev</text>
<text x="225" y="206" text-anchor="middle" class="s ac">LAG follows the ORDER BY, not the stored order</text>
</svg>
<figcaption>The window sorts rows by event_date first, so LAG gives the true previous event and the day gaps make sense.</figcaption>
</figure>

## The single fact

**Date and time features are built from three SQL verbs: `EXTRACT`/`date_part`/`date_trunc` for calendar components and windows, `AT TIME ZONE` for time-zone-aware values, and `LAG`/`LEAD` over a date-ordered partition for previous/next-row temporal features.**

## What is still missing

- A full worked example producing day-of-week/weekend/holiday columns (lab work, not report text).
- The interaction between date features and the point-in-time join (the next item).
- The next item: point-in-time feature extraction.

## Next targets

- Item 188: "Point-in-time feature extraction" (ASOF LEFT JOIN, label leakage, reproducibility)
