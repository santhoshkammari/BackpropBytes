# 154 — Memory — Where the Bytes Go

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Where memory lives inside a DataFrame, and how to measure it honestly. `info()` shows the total, including the index, with a display option `display.memory_usage` (default on). The reporter is `memory_usage()`, which returns a Series of per-column byte counts, and `df.memory_usage(index=False)` excludes the index. The + symbol in `info()` means "the true usage could be higher" because pandas does not count values in `dtype=object` columns. `memory_usage="deep"` counts the object values. Where the bytes really go is the underlying array (`.array`, always an ExtensionArray) or `to_numpy()` (always a NumPy array, possibly a copy for extension dtypes). If the DataFrame is homogeneous, the ndarray can be modified in place, and the changes reflect back; heterogeneous frames cannot. Categorical columns prove the numbers: a 2000-item string column costs 22000 bytes as object, 30000 as object with unique values, or 34250 as category (high cardinality is not a win).

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "The memory usage of a DataFrame (including the index) is shown when calling the info(). A configuration option, display.memory_usage (see the list of options), specifies if the DataFrame memory usage will be displayed when invoking the info() method."
- Example: `df.info()` → "memory usage: 284.1+ KB" — "The + symbol indicates that the true memory usage could be higher, because pandas does not count the memory used by values in columns with dtype=object."
- "Passing memory_usage='deep' will enable a more accurate memory usage report, accounting for the full usage of the contained objects."
- `df.info(memory_usage="deep")` → "memory usage: 420.8 KB."
- "The memory usage of each column can be found by calling the memory_usage() method. This returns a Series with an index represented by column names and memory usage of each column shown in bytes."
- `df.memory_usage()` → Index 132, int64 40000, float64 40000, datetime64[ns] 40000, timedelta64[ns] 40000, complex128 80000, object 40000, bool 5000, categorical 5800; `df.memory_usage().sum()` → 290932.
- `df.memory_usage(index=False)` → excludes the index.
- "The memory usage displayed by the info() method utilizes the memory_usage() method to determine the memory usage of a DataFrame while also formatting the output in human-readable units (base-2 representation; i.e. 1KB = 1024 bytes)."

<figure class="dg">
<svg viewBox="0 0 460 342" role="img" aria-label="Bar chart of df.memory_usage() for 5000 rows: index 132 bytes, int64, float64, datetime64 and timedelta64 40000 each, complex128 80000, object 40000 for pointers only, bool 5000, categorical 5800. info() shows 284.1+ KB; with memory_usage deep it is 420.8 KB."><title>Bar chart of df.memory_usage() for 5000 rows: index 132 bytes, int64, float64, datetime64 and timedelta64 40000 each, complex128 80000, object 40000 for pointers only, bool 5000, categorical 5800. info() shows 284.1+ KB; with memory_usage deep it is 420.8 KB.</title><desc>Each fixed-width column costs rows × bytes per item; the object column counts only its pointers, so deep adds the hidden cell cost.</desc>
<text class="h" x="20" y="22">memory_usage(): bytes per column</text>
<text class="s m" x="20" y="40">5000 rows (totals: own scale)</text>
<text class="s mono" x="20" y="64">Index</text>
<rect class="bx" x="140" y="53" width="2" height="14" rx="2"/>
<text class="s" x="148" y="64">132</text>
<text class="s mono" x="20" y="86">int64</text>
<rect class="bxa" x="140" y="75" width="120" height="14" rx="2"/>
<text class="s" x="266" y="86">40000</text>
<text class="s mono" x="20" y="108">float64</text>
<rect class="bxa" x="140" y="97" width="120" height="14" rx="2"/>
<text class="s" x="266" y="108">40000</text>
<text class="s mono" x="20" y="130">datetime64[ns]</text>
<rect class="bxa" x="140" y="119" width="120" height="14" rx="2"/>
<text class="s" x="266" y="130">40000</text>
<text class="s mono" x="20" y="152">timedelta64[ns]</text>
<rect class="bxa" x="140" y="141" width="120" height="14" rx="2"/>
<text class="s" x="266" y="152">40000</text>
<text class="s mono" x="20" y="174">complex128</text>
<rect class="bxa" x="140" y="163" width="240" height="14" rx="2"/>
<text class="s" x="386" y="174">80000</text>
<text class="s mono" x="20" y="196">object</text>
<rect class="bxw" x="140" y="185" width="120" height="14" rx="2"/>
<text class="s wa" x="266" y="196">40000 (pointers)</text>
<text class="s mono" x="20" y="218">bool</text>
<rect class="bxa" x="140" y="207" width="15" height="14" rx="2"/>
<text class="s" x="161" y="218">5000</text>
<text class="s mono" x="20" y="240">categorical</text>
<rect class="bxa" x="140" y="229" width="17.4" height="14" rx="2"/>
<text class="s" x="163.4" y="240">5800</text>
<line class="gr" x1="20" y1="256" x2="440" y2="256"/>
<text class="s mono" x="20" y="278">info()</text>
<rect class="bxw" x="140" y="267" width="162.034" height="14" rx="2"/>
<text class="s" x="308.034" y="278">284.1+ KB</text>
<text class="s mono" x="20" y="302">deep</text>
<rect class="bxo" x="140" y="291" width="240" height="14" rx="2"/>
<text class="s ok" x="386" y="302">420.8 KB</text>
<text class="s m" x="20" y="330">sum 290,932 B = 284.1 KB; + = object cells not counted</text>
</svg>
<figcaption>Each fixed-width column costs rows × bytes per item; the object column counts only its pointers, so deep adds the hidden cell cost.</figcaption>
</figure>

- "Storing lists inside a DataFrame or Series": "a column containing lists has object dtype: each cell holds a reference to a separate Python object, so the column uses far more memory than a native-dtype column and no operation on it can use pandas' vectorized code paths. Because lists are not hashable, such a column also cannot be used as a group or merge key..."

### Source 2: https://pandas.pydata.org/docs/user_guide/basics.html
**URL:** https://pandas.pydata.org/docs/user_guide/basics.html
- "pandas objects (Index, Series, DataFrame) can be thought of as containers for arrays, which hold the actual data and do the actual computation. For many types, the underlying array is a numpy.ndarray."
- "To get the actual data inside a Index or Series, use the .array property. array will always be an ExtensionArray."
- "If you know you need a NumPy array, use to_numpy() or numpy.asarray()."
- "When the Series or Index is backed by an ExtensionArray, to_numpy() may involve copying data and coercing values."
- "When your DataFrame contains homogeneous data, the ndarray can actually be modified in-place, and the changes will be reflected in the data structure. For heterogeneous data (e.g. some of the DataFrame's columns are not all the same dtype), this will not be the case."
- "DataFrame.values ... When your DataFrame contains a mixture of data types, DataFrame.values may involve copying data and coercing values to a common dtype, a relatively expensive operation. DataFrame.to_numpy(), being a method, makes it clearer that the returned NumPy array may not be a view on the same data in the DataFrame."
- Warning: "Series.values may return a NumPy array or the extension array."

<figure class="dg">
<svg viewBox="0 0 460 384" role="img" aria-label="Series.array returns the ExtensionArray without a copy; to_numpy returns a NumPy array and may copy. A DataFrame with one dtype gives a view on the same memory, read-only in pandas 3; a frame with int64 and float64 columns gives a copy coerced to float64."><title>Series.array returns the ExtensionArray without a copy; to_numpy returns a NumPy array and may copy. A DataFrame with one dtype gives a view on the same memory, read-only in pandas 3; a frame with int64 and float64 columns gives a copy coerced to float64.</title><desc>.array never copies; to_numpy() gives a view only when all columns share one dtype, otherwise a coerced copy.</desc>
<defs><marker id="d153b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d153b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Getting the data out of a Series</text>
<rect class="bx" x="20" y="52" width="100" height="36" rx="4"/>
<text x="70" y="75" text-anchor="middle">Series</text>
<rect class="bxa" x="262" y="34" width="178" height="42" rx="4"/>
<text x="351" y="52" text-anchor="middle">ExtensionArray</text>
<text class="s ok" x="351" y="68" text-anchor="middle">always, no copy</text>
<rect class="bxw" x="262" y="98" width="178" height="42" rx="4"/>
<text x="351" y="116" text-anchor="middle">numpy.ndarray</text>
<text class="s wa" x="351" y="132" text-anchor="middle">may copy + coerce</text>
<path class="la" d="M120,62 L258,55" marker-end="url(#d153b2)"/>
<text class="s mono" x="150" y="50">.array</text>
<path class="ln" d="M120,80 L258,117" marker-end="url(#d153b1)"/>
<text class="s mono" x="126" y="120">to_numpy()</text>
<line class="gr" x1="20" y1="160" x2="440" y2="160"/>
<text class="h" x="20" y="186">DataFrame.to_numpy()</text>
<text class="s m" x="20" y="208">same dtype</text>
<rect class="bxa" x="20" y="216" width="60" height="50" rx="0"/>
<rect class="bxa" x="80" y="216" width="60" height="50" rx="0"/>
<text class="s" x="50" y="245" text-anchor="middle">int64</text>
<text class="s" x="110" y="245" text-anchor="middle">int64</text>
<path class="la" d="M80,266 V296" marker-end="url(#d153b2)"/>
<rect class="bxo" x="20" y="298" width="120" height="34" rx="4"/>
<text x="80" y="320" text-anchor="middle">ndarray</text>
<text class="s ok" x="20" y="352">view: same memory</text>
<text class="s m" x="20" y="370">read-only in pandas 3</text>
<text class="s m" x="250" y="208">mixed dtypes</text>
<rect class="bx" x="250" y="216" width="80" height="50" rx="0"/>
<rect class="bx" x="336" y="216" width="90" height="50" rx="0"/>
<text class="s" x="290" y="245" text-anchor="middle">int64</text>
<text class="s" x="381" y="245" text-anchor="middle">float64</text>
<path class="ln" d="M290,266 L318,296" marker-end="url(#d153b1)"/>
<path class="ln" d="M381,266 L356,296" marker-end="url(#d153b1)"/>
<rect class="bxw" x="250" y="298" width="176" height="34" rx="4"/>
<text x="338" y="320" text-anchor="middle">float64 ndarray</text>
<text class="s wa" x="250" y="352">copy, coerced to float64</text>
<text class="s m" x="250" y="370">edits do not reach df</text>
</svg>
<figcaption>.array never copies; to_numpy() gives a view only when all columns share one dtype, otherwise a coerced copy.</figcaption>
</figure>


### Source 3: https://pandas.pydata.org/docs/user_guide/categorical.html
**URL:** https://pandas.pydata.org/docs/user_guide/categorical.html
- "The memory usage of a Categorical is proportional to the number of categories plus the length of the data."
- Low cardinality: `s = pd.Series(["foo", "bar"] * 1000)` → "object dtype: s.nbytes" → 22000; "category dtype: s.astype('category').nbytes" → 2023. 22000 → 2023 bytes.
- High cardinality: `s = pd.Series(["foo%04d" % i for i in range(2000)])` → "object dtype: s.nbytes" → 30000; "category dtype: s.astype('category').nbytes" → 34250. 30000 → 34250, the categorical is bigger.
- "All values of categorical data are either in categories or np.nan. Order is defined by the order of categories, not lexical order of the values."

<figure class="dg">
<svg viewBox="0 0 460 234" role="img" aria-label="Bytes for 2000 strings. Two unique values: 22000 plain, 2023 as category. 2000 unique values: 30000 plain, 34250 as category."><title>Bytes for 2000 strings. Two unique values: 22000 plain, 2023 as category. 2000 unique values: 30000 plain, 34250 as category.</title><desc>With 2 unique values the category is about 11 times smaller; with 2000 unique values it is bigger than the plain column.</desc>
<text class="h" x="20" y="22">2000 strings: plain vs category</text>
<text class="s mono" x="20" y="52">[&#x27;foo&#x27;,&#x27;bar&#x27;] * 1000</text>
<text class="s" x="20" y="73">plain</text>
<rect class="bx" x="100" y="60" width="167.007" height="18" rx="2"/>
<text class="s" x="273.007" y="73">22000</text>
<text class="s" x="20" y="97">category</text>
<rect class="bxo" x="100" y="84" width="15.3571" height="18" rx="2"/>
<text class="s ok" x="121.357" y="97">2023</text>
<text class="s ok" x="100" y="122">2000 × 1-byte codes + 2 categories</text>
<text class="s mono" x="20" y="152">&#x27;foo%04d&#x27; % i, 2000 unique</text>
<text class="s" x="20" y="173">plain</text>
<rect class="bx" x="100" y="160" width="227.737" height="18" rx="2"/>
<text class="s" x="333.737" y="173">30000</text>
<text class="s" x="20" y="197">category</text>
<rect class="bxw" x="100" y="184" width="260" height="18" rx="2"/>
<text class="s wa" x="366" y="197">34250</text>
<text class="s wa" x="100" y="222">2000 × 2-byte codes + 2000 categories</text>
</svg>
<figcaption>With 2 unique values the category is about 11 times smaller; with 2000 unique values it is bigger than the plain column.</figcaption>
</figure>


## The single fact
**info() (+), memory_usage() per-column, memory_usage="deep" for object columns, .array for the ExtensionArray, to_numpy() for NumPy; a small unique set wins as category, a big one loses.**

## Source list
1. `gotchas.md` — info(), memory_usage(), the + symbol, deep, memory_usage() per column, storing lists
2. `basics.md` — underlying arrays, .array vs to_numpy(), views and copies, homogeneous vs heterogeneous
3. `categorical.md` — categorical memory: 22000 → 2023 low, 30000 → 34250 high cardinality
