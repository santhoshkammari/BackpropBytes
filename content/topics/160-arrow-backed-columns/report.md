# 160 — Arrow-backed columns

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

What an Arrow-backed column *is* in pandas 2.0+ (a column backed by a `pyarrow.ChunkedArray`, wrapped in `ArrowExtensionArray`, whose `.dtype` is an `ArrowDtype`, on the same numerical/string/datetime/dictionary table as the pandas extension types), how such columns are created (`"float32[pyarrow]"` type strings, `pd.ArrowDtype(pa.string())`, `types_mapper=pd.ArrowDtype`, `dtype_backend="pyarrow"` in readers), which operations are accelerated by PyArrow compute functions (numeric aggregations, arithmetic, rounding, comparison, strings, datetimes), and where the type system is heading — the pandas core team's plan that Arrow-backed columns become the default type system in 3.x–5.x, with NaN/legacy semantics deprecated along the way. The bridge from item 159: `dtype_backend="pyarrow"` in pandas 2.0 was the opt-in that made Arrow-backed columns a real pandas type; item 160 describes that type, its full type table, and where it is going.

## Deep reads

### Source 1: pandas docs — PyArrow Functionality
**URL:** https://pandas.pydata.org/docs/user_guide/pyarrow.html
- "A Series, Index, or the columns of a DataFrame can be directly backed by a `pyarrow.ChunkedArray` which is similar to a NumPy array." Created by passing a type string like `"int64[pyarrow]"` into the `dtype` parameter: `ser = pd.Series([-1.5, 0.2, None], dtype="float32[pyarrow]")` → `dtype: float[pyarrow]`, with `<NA>`. The docs note `"string[pyarrow]"` maps to `pd.StringDtype("pyarrow")`, which is *not* equivalent to `pd.ArrowDtype(pa.string())` — `ser_ad.dtype == ser_sd.dtype` is False, and `str.contains` returns `boolean` vs `bool[pyarrow]`.

<figure class="dg">
<svg viewBox="0 0 460 350" role="img" aria-label="A Series with dtype float32 pyarrow holding -1.5, 0.2 and None. Its .array is an ArrowExtensionArray whose dtype is the ArrowDtype float pyarrow. Under it is a pyarrow ChunkedArray; each chunk has a validity bitmap 1, 1, 0 and a values buffer. Reading gives Python scalars or NA."><title>A Series with dtype float32 pyarrow holding -1.5, 0.2 and None. Its .array is an ArrowExtensionArray whose dtype is the ArrowDtype float pyarrow. Under it is a pyarrow ChunkedArray; each chunk has a validity bitmap 1, 1, 0 and a values buffer. Reading gives Python scalars or NA.</title><desc>The pandas column is a thin wrapper; the data live in Arrow chunks, where a validity bit marks each missing slot.</desc>
<defs><marker id="d159a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d159a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What sits under an Arrow-backed Series</text>
<rect class="bx" x="20" y="36" width="200" height="34" rx="4"/>
<text x="120" y="58" text-anchor="middle">Series</text>
<path class="la" d="M120,70 V88" marker-end="url(#d159a2)"/>
<text class="s mono" x="130" y="84">.array</text>
<rect class="bxa" x="20" y="92" width="200" height="34" rx="4"/>
<text x="120" y="114" text-anchor="middle">ArrowExtensionArray</text>
<path class="ln" d="M220,109 H256" marker-end="url(#d159a1)"/>
<text class="s m" x="260" y="86">.dtype: ArrowDtype</text>
<rect class="bxo" x="260" y="92" width="180" height="34" rx="4"/>
<text class="mono" x="350" y="114" text-anchor="middle">float[pyarrow]</text>
<path class="la" d="M120,126 V144" marker-end="url(#d159a2)"/>
<rect class="bxa" x="20" y="148" width="200" height="34" rx="4"/>
<text x="120" y="170" text-anchor="middle">pyarrow.ChunkedArray</text>
<path class="la" d="M120,182 V200" marker-end="url(#d159a2)"/>
<rect class="bx" x="20" y="204" width="420" height="92" rx="4"/>
<text class="s m" x="30" y="222">chunk: pyarrow array, float32</text>
<text class="s" x="30" y="253">validity</text>
<text class="s" x="30" y="281">values</text>
<rect class="bxa" x="130" y="236" width="60" height="24" rx="0"/>
<text class="s mono" x="160" y="253" text-anchor="middle">1</text>
<rect class="bxa" x="130" y="264" width="60" height="24" rx="0"/>
<text class="s mono" x="160" y="281" text-anchor="middle">-1.5</text>
<rect class="bxa" x="190" y="236" width="60" height="24" rx="0"/>
<text class="s mono" x="220" y="253" text-anchor="middle">1</text>
<rect class="bxa" x="190" y="264" width="60" height="24" rx="0"/>
<text class="s mono" x="220" y="281" text-anchor="middle">0.2</text>
<rect class="bxw" x="250" y="236" width="60" height="24" rx="0"/>
<text class="s mono" x="280" y="253" text-anchor="middle">0</text>
<rect class="bxw" x="250" y="264" width="60" height="24" rx="0"/>
<text class="s mono" x="280" y="281" text-anchor="middle">·</text>
<text class="s m" x="330" y="253">0 = missing</text>
<text class="s m" x="330" y="281">· = unused</text>
<text class="s mono" x="20" y="318">ser[0] → -1.5 (Python float)</text>
<text class="s mono" x="20" y="338">ser[2] → &lt;NA&gt;</text>
</svg>
<figcaption>The pandas column is a thin wrapper; the data live in Arrow chunks, where a validity bit marks each missing slot.</figcaption>
</figure>

- Parameterized Arrow types pass the PyArrow type into `ArrowDtype`: `pd.Series(pd.arrays.ArrowExtensionArray(pa.array([{"1": "2"}, {"10": "20"}, None], type=pa.map_(pa.string(), pa.string()))))` → `map<string, string>[pyarrow]`; `pa.time64("us")` → `time64[us][pyarrow]`; `pa.decimal128(3, scale=2)` → `decimal128[3, 2][pyarrow]`.
- Conversion from Arrow: `pa.array(ser)` returns the underlying ChunkedArray from a Series or Index; `table.to_pandas(types_mapper=pd.ArrowDtype)` converts a `pyarrow.Table` to a DataFrame with columns `int64[pyarrow]` etc.
- Operations: "supported functionality exists where this interface is integrated within the pandas API" and "is accelerated with PyArrow compute functions where available" — "Numeric aggregations, Numeric arithmetic, Numeric rounding, Logical and comparison functions, String functionality, Datetime functionality": `ser.mean()`, `ser + ser`, `ser > (ser + 1)`, `ser.dropna()`, `ser.isna()`, `ser.fillna(0)`, `ser_str.str.startswith("a")`, `ser_dt.dt.strftime("%Y-%m")`.
- I/O: `read_csv`, `read_feather`, `read_json`, `read_orc`, `read_parquet`, `read_table` get `engine="pyarrow"`; all IO readers return PyArrow-backed data with `dtype_backend="pyarrow"`: `a int64[pyarrow], b double[pyarrow], c bool[pyarrow], d string[pyarrow], e int64[pyarrow], f double[pyarrow], g bool[pyarrow], h string[pyarrow], i null[pyarrow]`. Non-IO readers `to_numeric`, `convert_dtypes` also accept `dtype_backend="pyarrow"`.

### Source 2: pandas docs — arrays, scalars, and data types (the arrow type table)
**URL:** https://pandas.pydata.org/docs/reference/arrays.html
- The types table lists ArrowDtype in the "Objects" table ("PyArrow | ArrowDtype | Python Scalars or NA | PyArrow"). `ArrowExtensionArray` "is backed by a `pyarrow.ChunkedArray` with a `pyarrow.DataType` instead of a NumPy array; the `.dtype` of a `ArrowExtensionArray` is an `ArrowDtype`." PyArrow gives "similar array and data type support as NumPy including first-class nullability support for all data types, immutability and more."
- The pyarrow→pandas→numpy type table (30+ rows): `pyarrow.bool_()` → `BooleanDtype` → `np.bool_`; `pyarrow.int8()` .. `pyarrow.int64()` → `Int8Dtype` .. `Int64Dtype`; `pyarrow.uint8()` .. `pyarrow.uint64()` → `UInt8Dtype` .. `UInt64Dtype`; `pyarrow.float32()` → `Float32Dtype`; `pyarrow.float64()` → `Float64Dtype`; `pyarrow.timestamp()` → `DatetimeTZDtype`; `pyarrow.duration()` → `np.timedelta64`; `pyarrow.string()` → `StringDtype`; `pyarrow.decimal128()` → (none); `pyarrow.list_()` → (none); `pyarrow.map_()` → (none); `pyarrow.binary()` → (none); `pyarrow.dictionary()` → `CategoricalDtype`.
- "While individual values in an `ArrowExtensionArray` are stored as a PyArrow objects, scalars are returned as Python scalars corresponding to the data type, e.g. a PyArrow int64 will be returned as Python int, or `NA` for missing values."
- The string-point note: `"string[pyarrow]`" → `pd.StringDtype("pyarrow")` per the string section; `pd.ArrowDtype(pa.string())` "generally has better interoperability with ArrowDtype of different types."

<figure class="dg">
<svg viewBox="0 0 460 256" role="img" aria-label="Left: the type string string pyarrow means pd.StringDtype pyarrow, and str.contains returns boolean. Right: pd.ArrowDtype of pa.string, and str.contains returns bool pyarrow. The two dtypes compare as not equal."><title>Left: the type string string pyarrow means pd.StringDtype pyarrow, and str.contains returns boolean. Right: pd.ArrowDtype of pa.string, and str.contains returns bool pyarrow. The two dtypes compare as not equal.</title><desc>Both store strings in Arrow, but they are different dtypes and give different result types.</desc>
<defs><marker id="d159b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two string dtypes, not equal</text>
<rect class="bxa" x="20" y="40" width="200" height="50" rx="4"/>
<text class="s mono" x="120" y="60" text-anchor="middle">dtype=&#x27;string[pyarrow]&#x27;</text>
<text class="s m mono" x="120" y="78" text-anchor="middle">pd.StringDtype(&#x27;pyarrow&#x27;)</text>
<rect class="bxa" x="240" y="40" width="200" height="50" rx="4"/>
<text class="s mono" x="340" y="60" text-anchor="middle">pd.ArrowDtype(pa.string())</text>
<text class="s m" x="340" y="78" text-anchor="middle">an ArrowDtype</text>
<path class="ln" d="M120,90 V132" marker-end="url(#d159b)"/>
<path class="ln" d="M340,90 V132" marker-end="url(#d159b)"/>
<text class="s mono" x="230" y="116" text-anchor="middle">.str.contains(…)</text>
<rect class="bxo" x="20" y="136" width="200" height="40" rx="4"/>
<text class="mono" x="120" y="161" text-anchor="middle">boolean</text>
<rect class="bxo" x="240" y="136" width="200" height="40" rx="4"/>
<text class="mono" x="340" y="161" text-anchor="middle">bool[pyarrow]</text>
<text class="s m" x="20" y="196">pandas nullable result</text>
<text class="s m" x="240" y="196">works better with other</text>
<text class="s m" x="240" y="212">ArrowDtype columns</text>
<text class="s wa" x="230" y="244" text-anchor="middle">ser_ad.dtype == ser_sd.dtype → False</text>
</svg>
<figcaption>Both store strings in Arrow, but they are different dtypes and give different result types.</figcaption>
</figure>

- Warning: "This feature is experimental, and the API can change in a future release without warning."

### Source 3: GitHub issue #61618 — Moving to PyArrow dtypes by default
**URL:** https://github.com/pandas-dev/pandas/issues/61618
- datapythonista (June 9, 2025): "If we were starting pandas today, we would only use Arrow as storage for DataFrame columns / Series." He proposes a flag `pandas.options.mode.use_arrow = False` to keep the old default while the community matures.
- jbrockmendel: "There's a path to making it feasible to use PyArrow types by default, but that path probably takes multiple major release cycles. Doing it for 3.0 would be, frankly, insane." — delayed by issue #32265 (missing-value semantics).
- mroeschke (PDEP-10): "I would like a world where the Arrow type system with NA semantics would be the only pandas type system." His roadmap: *3.x* — deprecate NumPy nullable types, deprecate NaN as a missing value for Arrow types, deprecate mixing Arrow/NumPy types, add `set_option("type_system", "legacy" | "pyarrow")` (default `"legacy"`); *4.x* — enforce; *5.x* — enforce `"pyarrow"` as new default.

<figure class="dg">
<svg viewBox="0 0 460 290" role="img" aria-label="Proposed roadmap from issue 61618: in 2.0 ArrowDtype is opt-in via dtype_backend pyarrow. In 3.x, deprecate NumPy nullable types, NaN as missing in Arrow types, and mixing Arrow and NumPy types, and add a type_system option defaulting to legacy. 4.x enforces. 5.x makes pyarrow the default."><title>Proposed roadmap from issue 61618: in 2.0 ArrowDtype is opt-in via dtype_backend pyarrow. In 3.x, deprecate NumPy nullable types, NaN as missing in Arrow types, and mixing Arrow and NumPy types, and add a type_system option defaulting to legacy. 4.x enforces. 5.x makes pyarrow the default.</title><desc>The proposal moves Arrow from opt-in to default over three major versions, deprecating the old NaN rules on the way.</desc>
<text class="h" x="20" y="22">Proposed road to Arrow by default</text>
<text class="s m" x="20" y="42">a proposal in issue #61618, not a shipped plan</text>
<path class="la" d="M60,66 V270"/>
<circle class="fa" cx="60" cy="72" r="5"/>
<text class="mono" x="46" y="77" text-anchor="end">2.0</text>
<circle class="fa" cx="60" cy="130" r="5"/>
<text class="mono" x="46" y="135" text-anchor="end">3.x</text>
<circle class="fa" cx="60" cy="232" r="5"/>
<text class="mono" x="46" y="237" text-anchor="end">4.x</text>
<circle class="fa" cx="60" cy="270" r="5"/>
<text class="mono" x="46" y="275" text-anchor="end">5.x</text>
<text x="80" y="77">ArrowDtype is opt-in</text>
<text class="s mono m" x="80" y="95">dtype_backend=&quot;pyarrow&quot;</text>
<text x="80" y="135">deprecate, add a switch</text>
<text class="s wa" x="80" y="153">NumPy nullable types</text>
<text class="s wa" x="80" y="169">NaN as missing in Arrow types</text>
<text class="s wa" x="80" y="185">mixing Arrow and NumPy types</text>
<text class="s mono m" x="80" y="203">type_system=&quot;legacy&quot; (default)</text>
<text x="80" y="237">enforce the deprecations</text>
<text class="ok" x="80" y="275">&quot;pyarrow&quot; is the default</text>
</svg>
<figcaption>The proposal moves Arrow from opt-in to default over three major versions, deprecating the old NaN rules on the way.</figcaption>
</figure>

- simonjayhawkins: `ArrowExtensionArray` is a "true extension array" using the ExtensionArray interface, and "does not rely on any Cython code"; the current ArrowDtypes are experimental ("no PDEP and no roadmap item, for the purpose of evaluating PyArrow types in pandas").
- WillAyd: "The goal of this and PDEP-13 were pretty aligned; prefer PyArrow to build out our default type system where applicable, and fill in the gaps using whatever we have as a fallback."
- jorisvandenbossche: with Arrow/NA default and NumPy/NaN optional, newcomers wouldn't have to think about two type systems; he could live with numpy remaining opt-in.
- Issue closed May 17, 2026 ("Agree, closing"), favoring issue #61620.

## The single fact

**An Arrow-backed column is a `pyarrow.ChunkedArray` inside `ArrowExtensionArray` with `.dtype` = `ArrowDtype`, created via `"int64[pyarrow]"`/`pd.ArrowDtype(pa.string())`/`dtype_backend="pyarrow"`, with a 30-row pyarrow→pandas→numpy type table that shows nullability across every type, and the core team's plan to move it from optional (2.0) to default (3.x–5.x).**

## What is still missing

- Benchmark numbers: PyArrow compute vs NumPy scalar ops (no timings in any source)
- The actual NA-vs-NaN ruleset in #32265 and its resolution
- Whether `set_option("type_system", "legacy" | "pyarrow")` was ever implemented (issue #61620 holds the follow-up)
- Storage layout details of Arrow memory (columnar, zero-copy slices) not covered here

## Next targets

- Read issue #61620 (the NA/NaN ruleset follow-up)
- A timed comparison of `pd.Series(..., dtype="int64[pyarrow]").mean()` vs `float64`
- The zero-copy pandas↔polars interchange via `from_arrow`
