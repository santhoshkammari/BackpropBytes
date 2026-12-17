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

### Source 2: PostgreSQL docs — 9.9. Date/Time Functions and Operators
**URL:** https://www.postgresql.org/docs/current/functions-datetime.html
- Subsections: `EXTRACT`, `date_part`; `date_trunc`; `date_bin`; `AT TIME ZONE` and `AT LOCAL`; Current Date/Time.
- "date_part" and "EXTRACT" extract components (year, month, day, hour, minute, second, day of week, etc.) from a date or timestamp.
- Date/time arithmetic operators: `date + integer` (add days), `date + interval`, `date - date` (days elapsed), `timestamp + interval`.

### Source 3: PostgreSQL docs — 9.22. Window Functions
**URL:** https://www.postgresql.org/docs/current/functions-window.html
- `lag` (*`value`* [, *`offset`* [, *`default`*]]): "Returns value evaluated at the row that is offset rows before the current row within the partition."
- `lead`: the after-row counterpart.

## The single fact

**Date and time features are built from three SQL verbs: `EXTRACT`/`date_part`/`date_trunc` for calendar components and windows, `AT TIME ZONE` for time-zone-aware values, and `LAG`/`LEAD` over a date-ordered partition for previous/next-row temporal features.**

## What is still missing

- A full worked example producing day-of-week/weekend/holiday columns (lab work, not report text).
- The interaction between date features and the point-in-time join (the next item).
- The next item: point-in-time feature extraction.

## Next targets

- Item 188: "Point-in-time feature extraction" (ASOF LEFT JOIN, label leakage, reproducibility)
