# 151 — Data cleanup patterns

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Data cleanup patterns: the first gate every real pipeline must pass. `fillna` replaces missing values with a concrete value — scalar, per-column dict, forward or backward fill, or a statistic (mean/median/mode) — and never loses a row. `dropna` removes rows or columns that carry missing values. `interpolate` estimates the missing numbers from the surrounding ones instead of guessing, which matters for time series and ordered data. Detection comes first: `isna()`/`notna()` find NaN, None, and NaT in a single call. The trade-off is process logic, not API: keep rows with fillna, or drop them when they are few and random.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/missing_data.html
**URL:** https://pandas.pydata.org/docs/user_guide/missing_data.html
- "Values considered missing: pandas uses different sentinel values to represent a missing (also referred to as NA) depending on the data type. numpy.nan for NumPy data types. The disadvantage of using NumPy data types is that the original data type will be coerced to np.float64 or object."
- "NaT for NumPy np.datetime64, np.timedelta64, and PeriodDtype."
- "NA for StringDtype, Int64Dtype (and other bit widths), Float64Dtype (and other bit widths), BooleanDtype and ArrowDtype. These types will maintain the original data type of the data."
- "To detect these missing value, use the isna() or notna() methods."
- "Note: isna() or notna() will also consider None a missing value."
- "Dropping missing data: dropna() drops rows or columns with missing data."
- "Filling by value: fillna() replaces NA values with non-NA data. Replace NA with a scalar value": `df.fillna(0)`. "Replace NA with column-specific values using a dict": `df.fillna({"np": 0, "arrow": 1})`.
- "Fill gaps forward or backward": `df.ffill()` and `df.bfill()`. "Limit the number of NA values filled": `df.ffill(limit=1)`.
- "NA values can be replaced with corresponding value from a Series or DataFrame where the index and column aligns between the original object and the filled object": `dff.fillna(dff.mean())`.
- "Interpolation: DataFrame.interpolate() and Series.interpolate() fills NA values using various interpolation methods."
- "If you have scipy installed, you can pass the name of a 1-d interpolation routine to method... The appropriate interpolation method will depend on the data type."
- "Interpolation limits: interpolate() accepts a limit keyword argument to limit the number of consecutive NaN values filled since the last valid observation."
- "By default, NaN values are filled in a forward direction. Use limit_direction parameter to fill backward or from both directions."
- "Replacing values: Series.replace() and DataFrame.replace() can be used similar to Series.fillna() and DataFrame.fillna() to replace or insert missing values."

### Source 2: https://docs.kanaries.net/topics/Pandas/pandas-fillna
**URL:** https://docs.kanaries.net/topics/Pandas/pandas-fillna
- "Missing values are the silent saboteur of data analysis. A single NaN hiding in a critical column can cause an aggregation to return NaN, a machine learning model to throw an error at training time, or a dashboard chart to render a blank gap where a trend line should be."
- Detection: `df.isna()`, `df.isna().sum()`, `notna()`/`notnull()`; the isna table covers NaN, None, and NaT.
- "Basic fillna() with a Scalar Value": `df.fillna(0)`. Caveat: "filling a price column with 0 is misleading -- it suggests the product is free."
- Full signature: `DataFrame.fillna(value=None, method=None, axis=None, inplace=False, limit=None)`.
- "fillna() with a Dictionary: Different Values per Column" — the recommended production pattern, per-column dict of fill values.
- "Forward Fill (ffill) and Backward Fill (bfill)": "Forward fill carries the last known value forward; backward fill takes the next known value backward." pandas 2.1+ gives `df.ffill()` and `df.bfill()` directly.
- "Limiting Propagation with limit": "critical for time-series data where you want to fill small gaps but flag longer outages for manual review."
- "fillna() with Mean, Median, and Mode": mean for symmetric, median for skewed/outliers, mode for categorical.
- "For machine learning pipelines, consider using sklearn.impute.SimpleImputer which integrates with scikit-learn pipelines."
- "interpolate() for Numerical Data": "When data follows a trend (stock prices, sensor readings, growth metrics), interpolate() estimates missing values based on surrounding data points rather than using a flat fill."
- Decision rule of thumb: "If less than 5% of rows are missing and the data is missing completely at random, dropna() is safe. If you have a meaningful default or can compute a reasonable statistic, use fillna(). If the data is ordered and numerical with a trend, use interpolate()."
- "Modern pandas best practice favors assignment over inplace=True because assignment works naturally in method chains and makes data flow explicit."
- Chaining example: `raw.fillna({'purchase': 0, 'channel': 'unknown'}).drop_duplicates().sort_values().reset_index(drop=True)`.
- Real pipeline example: `sales.assign(date=...) → fillna({...}) → assign(total=...) → sort_values('date') → reset_index(drop=True)`.

### Source 3: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Missing value representation for NumPy types": NA could have been (a) a masked array (data + boolean mask), or (b) a special sentinel value, bit pattern, or set of sentinel values.
- "The special value np.nan (Not-A-Number) was chosen as the NA value for NumPy types, and there are API functions like DataFrame.isna() and DataFrame.notna() which can be used across the dtypes to detect NA values. However, this choice has a downside of coercing missing integer data as float types."
- "NA type promotions for NumPy types": floating — no change; object — no change; integer — cast to float64; boolean — cast to object.
- "Support for integer NA": "In the absence of high performance NA support being built into NumPy from the ground up, the primary casualty is the ability to represent NAs in integer arrays."
- Example: integer Series reindexed → `dtype('float64')`. "This trade-off is made largely for memory and performance reasons, and also so that the resulting Series continues to be 'numeric'."
- "If you need to represent integers with possibly missing values, use one of the nullable-integer extension dtypes provided by pandas or pyarrow: Int8Dtype, Int16Dtype, Int32Dtype, Int64Dtype, ArrowDtype."
- "Why not make NumPy like R?": "Many people have suggested that NumPy should simply emulate the NA support present in the more domain-specific statistical programming language R." Reason: the NumPy type hierarchy. "R NA semantics are now available by using masked NumPy types such as Int64Dtype or PyArrow types (ArrowDtype)."
- "Warning: Equality comparisons between np.nan, NaT, and NA do not act like None: np.nan == np.nan is False; pd.NaT == pd.NaT is False."

## The single fact
**The cleanup pipeline is three steps — detect with isna(), replace with fillna (or the statistic/dict that fits each column), or drop with dropna; interpolate when the data is ordered and trended. Choose the pattern for the data, not the convenience.**

## Source list
1. `pandas-missing-data.md` — the missing-data user guide: dropna, fillna, ffill/bfill, limit, interpolate, replace
2. `pandas-fillna.md` — Kanaries fillna tutorial: scalar/dict/ffill/bfill/limit/mean-median-mode, chaining, the 5%-rule decision table
3. `pandas-gotchas.md` — NaN as the NumPy NA representation, integer-NA coercion, nullable-dtype escape hatch
