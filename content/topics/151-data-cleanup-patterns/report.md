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

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="One series 1, NaN, NaN, NaN, 5 cleaned six ways. fillna(0) gives 1, 0, 0, 0, 5. fillna with the mean gives 1, 3, 3, 3, 5. ffill with limit 1 gives 1, 1, NaN, NaN, 5. bfill gives 1, 5, 5, 5, 5. interpolate gives 1, 2, 3, 4, 5. dropna keeps only 1 and 5."><title>One series 1, NaN, NaN, NaN, 5 cleaned six ways. fillna(0) gives 1, 0, 0, 0, 5. fillna with the mean gives 1, 3, 3, 3, 5. ffill with limit 1 gives 1, 1, NaN, NaN, 5. bfill gives 1, 5, 5, 5, 5. interpolate gives 1, 2, 3, 4, 5. dropna keeps only 1 and 5.</title><desc>Same gap, six answers: a flat value, a statistic, a capped carry, a back-fill, a straight line, or fewer rows.</desc>
<text class="s mono" x="20" y="22">s = [1.0, NaN, NaN, NaN, 5.0]</text>
<text class="s mono m" x="160" y="59" text-anchor="end">s</text>
<rect class="bx" x="170" y="40" width="52" height="28"/>
<text class="s mono" x="196" y="58.32" text-anchor="middle">1</text>
<rect class="bxw" x="222" y="40" width="52" height="28"/>
<text class="s mono wa" x="248" y="58.32" text-anchor="middle">NaN</text>
<rect class="bxw" x="274" y="40" width="52" height="28"/>
<text class="s mono wa" x="300" y="58.32" text-anchor="middle">NaN</text>
<rect class="bxw" x="326" y="40" width="52" height="28"/>
<text class="s mono wa" x="352" y="58.32" text-anchor="middle">NaN</text>
<rect class="bx" x="378" y="40" width="52" height="28"/>
<text class="s mono" x="404" y="58.32" text-anchor="middle">5</text>
<path class="gr" d="M20,74 H460"/>
<text class="s mono" x="160" y="93" text-anchor="end">fillna(0)</text>
<rect class="bx" x="170" y="74" width="52" height="28"/>
<text class="s mono" x="196" y="92.32" text-anchor="middle">1</text>
<rect class="bxa" x="222" y="74" width="52" height="28"/>
<text class="s mono" x="248" y="92.32" text-anchor="middle">0</text>
<rect class="bxa" x="274" y="74" width="52" height="28"/>
<text class="s mono" x="300" y="92.32" text-anchor="middle">0</text>
<rect class="bxa" x="326" y="74" width="52" height="28"/>
<text class="s mono" x="352" y="92.32" text-anchor="middle">0</text>
<rect class="bx" x="378" y="74" width="52" height="28"/>
<text class="s mono" x="404" y="92.32" text-anchor="middle">5</text>
<text class="s mono" x="160" y="127" text-anchor="end">fillna(s.mean())</text>
<rect class="bx" x="170" y="108" width="52" height="28"/>
<text class="s mono" x="196" y="126.32" text-anchor="middle">1</text>
<rect class="bxa" x="222" y="108" width="52" height="28"/>
<text class="s mono" x="248" y="126.32" text-anchor="middle">3</text>
<rect class="bxa" x="274" y="108" width="52" height="28"/>
<text class="s mono" x="300" y="126.32" text-anchor="middle">3</text>
<rect class="bxa" x="326" y="108" width="52" height="28"/>
<text class="s mono" x="352" y="126.32" text-anchor="middle">3</text>
<rect class="bx" x="378" y="108" width="52" height="28"/>
<text class="s mono" x="404" y="126.32" text-anchor="middle">5</text>
<text class="s mono" x="160" y="161" text-anchor="end">ffill(limit=1)</text>
<rect class="bx" x="170" y="142" width="52" height="28"/>
<text class="s mono" x="196" y="160.32" text-anchor="middle">1</text>
<rect class="bxa" x="222" y="142" width="52" height="28"/>
<text class="s mono" x="248" y="160.32" text-anchor="middle">1</text>
<rect class="bxw" x="274" y="142" width="52" height="28"/>
<text class="s mono wa" x="300" y="160.32" text-anchor="middle">NaN</text>
<rect class="bxw" x="326" y="142" width="52" height="28"/>
<text class="s mono wa" x="352" y="160.32" text-anchor="middle">NaN</text>
<rect class="bx" x="378" y="142" width="52" height="28"/>
<text class="s mono" x="404" y="160.32" text-anchor="middle">5</text>
<text class="s mono" x="160" y="195" text-anchor="end">bfill()</text>
<rect class="bx" x="170" y="176" width="52" height="28"/>
<text class="s mono" x="196" y="194.32" text-anchor="middle">1</text>
<rect class="bxa" x="222" y="176" width="52" height="28"/>
<text class="s mono" x="248" y="194.32" text-anchor="middle">5</text>
<rect class="bxa" x="274" y="176" width="52" height="28"/>
<text class="s mono" x="300" y="194.32" text-anchor="middle">5</text>
<rect class="bxa" x="326" y="176" width="52" height="28"/>
<text class="s mono" x="352" y="194.32" text-anchor="middle">5</text>
<rect class="bx" x="378" y="176" width="52" height="28"/>
<text class="s mono" x="404" y="194.32" text-anchor="middle">5</text>
<text class="s mono" x="160" y="229" text-anchor="end">interpolate()</text>
<rect class="bx" x="170" y="210" width="52" height="28"/>
<text class="s mono" x="196" y="228.32" text-anchor="middle">1</text>
<rect class="bxo" x="222" y="210" width="52" height="28"/>
<text class="s mono" x="248" y="228.32" text-anchor="middle">2</text>
<rect class="bxo" x="274" y="210" width="52" height="28"/>
<text class="s mono" x="300" y="228.32" text-anchor="middle">3</text>
<rect class="bxo" x="326" y="210" width="52" height="28"/>
<text class="s mono" x="352" y="228.32" text-anchor="middle">4</text>
<rect class="bx" x="378" y="210" width="52" height="28"/>
<text class="s mono" x="404" y="228.32" text-anchor="middle">5</text>
<text class="s mono" x="160" y="263" text-anchor="end">dropna()</text>
<rect class="bx" x="170" y="244" width="52" height="28"/>
<text class="s mono" x="196" y="262.32" text-anchor="middle">1</text>
<rect class="bx" x="222" y="244" width="52" height="28"/>
<text class="s mono" x="248" y="262.32" text-anchor="middle">5</text>
<text class="s wa" x="304" y="263">2 rows left</text>
<text class="s m" x="300" y="288" text-anchor="middle">highlighted = a filled gap</text>
</svg>
<figcaption>Same gap, six answers: a flat value, a statistic, a capped carry, a back-fill, a straight line, or fewer rows.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="After detecting missing values with isna().sum(), pick by the data. If under 5 percent of rows are missing and missing completely at random, dropna is safe. If there is a meaningful default or statistic, use fillna: mean for symmetric data, median for skewed data or outliers, mode for categories. If the data is ordered and numeric with a trend, use interpolate."><title>After detecting missing values with isna().sum(), pick by the data. If under 5 percent of rows are missing and missing completely at random, dropna is safe. If there is a meaningful default or statistic, use fillna: mean for symmetric data, median for skewed data or outliers, mode for categories. If the data is ordered and numeric with a trend, use interpolate.</title><desc>Pick the tool from the data: few random gaps → drop, a sensible value → fill, an ordered trend → interpolate.</desc>
<defs><marker id="d150bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d150ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="14" width="180" height="34" rx="4"/>
<text class="s mono" x="240" y="36" text-anchor="middle">df.isna().sum()</text>
<path class="ln" d="M240,48 V66 H80 V82" marker-end="url(#d150bn)"/>
<path class="ln" d="M240,66 V82" marker-end="url(#d150bn)"/>
<path class="ln" d="M240,66 H400 V82" marker-end="url(#d150bn)"/>
<rect class="bx" x="14" y="84" width="136" height="60" rx="4"/>
<text class="s" x="82" y="110.5" text-anchor="middle">&lt; 5% missing</text>
<text class="s" x="82" y="127.5" text-anchor="middle">and random</text>
<rect class="bx" x="172" y="84" width="136" height="60" rx="4"/>
<text class="s" x="240" y="102" text-anchor="middle">a sensible</text>
<text class="s" x="240" y="119" text-anchor="middle">default or</text>
<text class="s" x="240" y="136" text-anchor="middle">statistic</text>
<rect class="bx" x="330" y="84" width="136" height="60" rx="4"/>
<text class="s" x="398" y="102" text-anchor="middle">ordered,</text>
<text class="s" x="398" y="119" text-anchor="middle">numeric,</text>
<text class="s" x="398" y="136" text-anchor="middle">with a trend</text>
<path class="la" d="M82,144 V162" marker-end="url(#d150ba)"/>
<path class="la" d="M240,144 V162" marker-end="url(#d150ba)"/>
<path class="la" d="M398,144 V162" marker-end="url(#d150ba)"/>
<rect class="bxw" x="14" y="164" width="136" height="32" rx="4"/>
<text class="mono" x="82" y="185.04" text-anchor="middle">dropna()</text>
<rect class="bxa" x="172" y="164" width="136" height="32" rx="4"/>
<text class="mono" x="240" y="185.04" text-anchor="middle">fillna()</text>
<rect class="bxo" x="330" y="164" width="136" height="32" rx="4"/>
<text class="mono" x="398" y="185.04" text-anchor="middle">interpolate()</text>
<path class="ln" d="M240,196 V212"/>
<path class="ln" d="M140,212 H340"/>
<path class="ln" d="M140,212 V226" marker-end="url(#d150bn)"/>
<rect class="bx" x="94" y="228" width="92" height="50" rx="4"/>
<text class="mono" x="140" y="249.5" text-anchor="middle">mean</text>
<text class="s m" x="140" y="266.5" text-anchor="middle">symmetric</text>
<path class="ln" d="M240,212 V226" marker-end="url(#d150bn)"/>
<rect class="bx" x="194" y="228" width="92" height="50" rx="4"/>
<text class="mono" x="240" y="249.5" text-anchor="middle">median</text>
<text class="s m" x="240" y="266.5" text-anchor="middle">skewed</text>
<path class="ln" d="M340,212 V226" marker-end="url(#d150bn)"/>
<rect class="bx" x="294" y="228" width="92" height="50" rx="4"/>
<text class="mono" x="340" y="249.5" text-anchor="middle">mode</text>
<text class="s m" x="340" y="266.5" text-anchor="middle">categories</text>
<text class="s m" x="240" y="304" text-anchor="middle">or a per-column dict: fillna({col: value})</text>
</svg>
<figcaption>Pick the tool from the data: few random gaps → drop, a sensible value → fill, an ordered trend → interpolate.</figcaption>
</figure>

- "Modern pandas best practice favors assignment over inplace=True because assignment works naturally in method chains and makes data flow explicit."
- Chaining example: `raw.fillna({'purchase': 0, 'channel': 'unknown'}).drop_duplicates().sort_values().reset_index(drop=True)`.
- Real pipeline example: `sales.assign(date=...) → fillna({...}) → assign(total=...) → sort_values('date') → reset_index(drop=True)`.

### Source 3: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Missing value representation for NumPy types": NA could have been (a) a masked array (data + boolean mask), or (b) a special sentinel value, bit pattern, or set of sentinel values.
- "The special value np.nan (Not-A-Number) was chosen as the NA value for NumPy types, and there are API functions like DataFrame.isna() and DataFrame.notna() which can be used across the dtypes to detect NA values. However, this choice has a downside of coercing missing integer data as float types."
- "NA type promotions for NumPy types": floating — no change; object — no change; integer — cast to float64; boolean — cast to object.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="What a missing value does to a NumPy dtype. float64 stays float64. object stays object. int64 values 1, 2 become float64 1.0, 2.0, NaN. bool values True, False become object. The nullable Int64 dtype keeps integers: 1, 2, NA."><title>What a missing value does to a NumPy dtype. float64 stays float64. object stays object. int64 values 1, 2 become float64 1.0, 2.0, NaN. bool values True, False become object. The nullable Int64 dtype keeps integers: 1, 2, NA.</title><desc>A missing value forces int64 to float64 and bool to object; the nullable Int64 keeps its integers.</desc>
<defs><marker id="d150cn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Add one missing value</text>
<rect class="bx" x="20" y="40" width="80" height="32" rx="4"/>
<text class="s mono" x="60" y="60.32" text-anchor="middle">float64</text>
<path class="ln" d="M102,56 H134" marker-end="url(#d150cn)"/>
<rect class="bx" x="136" y="40" width="80" height="32" rx="4"/>
<text class="s mono" x="176" y="60.32" text-anchor="middle">float64</text>
<text class="s m" x="226" y="61">no change</text>
<rect class="bx" x="306" y="42" width="52" height="28"/>
<text class="s mono" x="332" y="60.32" text-anchor="middle">1.5</text>
<rect class="bx" x="358" y="42" width="52" height="28"/>
<text class="s mono" x="384" y="60.32" text-anchor="middle">2.5</text>
<rect class="bx" x="410" y="42" width="52" height="28"/>
<text class="s mono wa" x="436" y="60.32" text-anchor="middle">NaN</text>
<rect class="bx" x="20" y="88" width="80" height="32" rx="4"/>
<text class="s mono" x="60" y="108.32" text-anchor="middle">object</text>
<path class="ln" d="M102,104 H134" marker-end="url(#d150cn)"/>
<rect class="bx" x="136" y="88" width="80" height="32" rx="4"/>
<text class="s mono" x="176" y="108.32" text-anchor="middle">object</text>
<text class="s m" x="226" y="109">no change</text>
<rect class="bx" x="20" y="136" width="80" height="32" rx="4"/>
<text class="s mono" x="60" y="156.32" text-anchor="middle">int64</text>
<path class="ln" d="M102,152 H134" marker-end="url(#d150cn)"/>
<rect class="bxw" x="136" y="136" width="80" height="32" rx="4"/>
<text class="s mono wa" x="176" y="156.32" text-anchor="middle">float64</text>
<text class="s wa" x="226" y="157">cast</text>
<rect class="bx" x="306" y="138" width="52" height="28"/>
<text class="s mono" x="332" y="156.32" text-anchor="middle">1.0</text>
<rect class="bx" x="358" y="138" width="52" height="28"/>
<text class="s mono" x="384" y="156.32" text-anchor="middle">2.0</text>
<rect class="bx" x="410" y="138" width="52" height="28"/>
<text class="s mono wa" x="436" y="156.32" text-anchor="middle">NaN</text>
<rect class="bx" x="20" y="184" width="80" height="32" rx="4"/>
<text class="s mono" x="60" y="204.32" text-anchor="middle">bool</text>
<path class="ln" d="M102,200 H134" marker-end="url(#d150cn)"/>
<rect class="bxw" x="136" y="184" width="80" height="32" rx="4"/>
<text class="s mono wa" x="176" y="204.32" text-anchor="middle">object</text>
<text class="s wa" x="226" y="205">cast</text>
<rect class="bx" x="306" y="186" width="52" height="28"/>
<text class="s mono" x="332" y="204.32" text-anchor="middle">True</text>
<rect class="bx" x="358" y="186" width="52" height="28"/>
<text class="s mono" x="384" y="204.32" text-anchor="middle">False</text>
<rect class="bx" x="410" y="186" width="52" height="28"/>
<text class="s mono wa" x="436" y="204.32" text-anchor="middle">NaN</text>
<path class="gr" d="M20,225 H460"/>
<rect class="bx" x="20" y="232" width="80" height="32" rx="4"/>
<text class="s mono" x="60" y="252.32" text-anchor="middle">Int64</text>
<path class="ln" d="M102,248 H134" marker-end="url(#d150cn)"/>
<rect class="bxo" x="136" y="232" width="80" height="32" rx="4"/>
<text class="s mono ok" x="176" y="252.32" text-anchor="middle">Int64</text>
<text class="s ok" x="226" y="253">kept</text>
<rect class="bx" x="306" y="234" width="52" height="28"/>
<text class="s mono" x="332" y="252.32" text-anchor="middle">1</text>
<rect class="bx" x="358" y="234" width="52" height="28"/>
<text class="s mono" x="384" y="252.32" text-anchor="middle">2</text>
<rect class="bx" x="410" y="234" width="52" height="28"/>
<text class="s mono wa" x="436" y="252.32" text-anchor="middle">&lt;NA&gt;</text>
<text class="s m" x="20" y="290">nullable dtypes: Int8 ... Int64, ArrowDtype</text>
</svg>
<figcaption>A missing value forces int64 to float64 and bool to object; the nullable Int64 keeps its integers.</figcaption>
</figure>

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
