# 155 — Categorical, string columns, memory profiling

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Categorical dtypes are the low-cardinality memory trick: codes — 8-bit, 16-bit, or 32-bit ints — point into a categories list of unique values. Memory = length-of-data × cost-of-code + size of categories. So a 2000-item column of two unique strings costs 22000 bytes as object but 2023 as category — nearly 10x. But it is not universal: a 2000-item column of unique "foo%04d" strings costs 30000 as object and 34250 as category — the categorical is bigger. Profiling uses `df.info(memory_usage="deep")`, `df.memory_usage()`, and `df.memory_usage(index=False)`. The + symbol in info() warns that object-dtype cell values are not counted in the base number, because each cell is a reference to a separate Python object (which is why lists inside cells "use far more memory... and no operation on it can use pandas' vectorized code paths" and cannot be a group or merge key). The rule: low cardinality wins, high cardinality loses, and automation of the decision is up to the user.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/categorical.html
**URL:** https://pandas.pydata.org/docs/user_guide/categorical.html
- "The memory usage of a Categorical is proportional to the number of categories plus the length of the data."
- Low cardinality: `pd.Series(["foo", "bar"] * 1000)` → object 22000, category 2023.
- High cardinality: `pd.Series(["foo%04d" % i for i in range(2000)])` → object 30000, category 34250.
- "Internally, the data structure consists of a categories array and an integer array of codes which point to the real value in the categories array."

<figure class="dg">
<svg viewBox="0 0 470 320" role="img" aria-label="The values foo, bar, foo, bar repeat. As a category they become int8 codes 1, 0, 1, 0 that point into a categories array holding bar at 0 and foo at 1. Two thousand codes of one byte plus the categories give 2023 bytes."><title>The values foo, bar, foo, bar repeat. As a category they become int8 codes 1, 0, 1, 0 that point into a categories array holding bar at 0 and foo at 1. Two thousand codes of one byte plus the categories give 2023 bytes.</title><desc>Each value becomes a small integer code that points into one short list of unique strings.</desc>
<defs><marker id="d154a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d154a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Categorical = codes + categories</text>
<text class="s m" x="20" y="56">values</text>
<rect class="bx" x="100" y="36" width="52" height="30" rx="0"/>
<text class="mono" x="126" y="56" text-anchor="middle">foo</text>
<rect class="bx" x="152" y="36" width="52" height="30" rx="0"/>
<text class="mono" x="178" y="56" text-anchor="middle">bar</text>
<rect class="bx" x="204" y="36" width="52" height="30" rx="0"/>
<text class="mono" x="230" y="56" text-anchor="middle">foo</text>
<rect class="bx" x="256" y="36" width="52" height="30" rx="0"/>
<text class="mono" x="282" y="56" text-anchor="middle">bar</text>
<rect class="bx" x="308" y="36" width="52" height="30" rx="0"/>
<text class="mono" x="334" y="56" text-anchor="middle">foo</text>
<rect class="bx" x="360" y="36" width="52" height="30" rx="0"/>
<text class="mono" x="386" y="56" text-anchor="middle">bar</text>
<text class="m" x="424" y="56">…</text>
<path class="ln" d="M256,68 V100" marker-end="url(#d154a1)"/>
<text class="s mono" x="268" y="90">.astype(&#x27;category&#x27;)</text>
<text class="s m" x="20" y="122">codes</text>
<text class="s m" x="20" y="138">int8</text>
<rect class="bxa" x="100" y="104" width="52" height="30" rx="0"/>
<text class="mono" x="126" y="124" text-anchor="middle">1</text>
<rect class="bxa" x="152" y="104" width="52" height="30" rx="0"/>
<text class="mono" x="178" y="124" text-anchor="middle">0</text>
<rect class="bxa" x="204" y="104" width="52" height="30" rx="0"/>
<text class="mono" x="230" y="124" text-anchor="middle">1</text>
<rect class="bxa" x="256" y="104" width="52" height="30" rx="0"/>
<text class="mono" x="282" y="124" text-anchor="middle">0</text>
<rect class="bxa" x="308" y="104" width="52" height="30" rx="0"/>
<text class="mono" x="334" y="124" text-anchor="middle">1</text>
<rect class="bxa" x="360" y="104" width="52" height="30" rx="0"/>
<text class="mono" x="386" y="124" text-anchor="middle">0</text>
<text class="m" x="424" y="124">…</text>
<text class="s m" x="20" y="222">categories</text>
<text class="s m" x="186" y="194">0</text>
<text class="s m" x="276" y="194">1</text>
<rect class="bxo" x="180" y="200" width="90" height="34" rx="0"/>
<text class="mono" x="225" y="222" text-anchor="middle">bar</text>
<rect class="bxo" x="270" y="200" width="90" height="34" rx="0"/>
<text class="mono" x="315" y="222" text-anchor="middle">foo</text>
<path class="la" d="M178,136 L222,196" marker-end="url(#d154a2)"/>
<path class="la" d="M230,136 L310,196" marker-end="url(#d154a2)"/>
<text class="s ok" x="20" y="266">2000 codes × 1 B + categories = 2023 B</text>
<text class="s wa" x="20" y="290">2000 unique: int16 codes + 2000 categories</text>
<text class="s wa" x="20" y="308">= 34250 B, more than the 30000 plain</text>
</svg>
<figcaption>Each value becomes a small integer code that points into one short list of unique strings.</figcaption>
</figure>

- "A categorical variable takes on a limited, and usually fixed, number of possible values (categories; levels in R)."
- "To control those behaviors, instead of passing 'category', use an instance of CategoricalDtype."
- "In contrast to R's factor function, categorical data is not converting input values to strings; categories will end up the same data type as the original values."

### Source 2: https://pandas.pydata.org/docs/user_guide/gotchas.html
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "The memory usage of a DataFrame (including the index) is shown when calling the info(). A configuration option, display.memory_usage, specifies if the DataFrame memory usage will be displayed when invoking the info() method."
- Example `df.info()` → "memory usage: 284.1+ KB"; "The + symbol indicates that the true memory usage could be higher, because pandas does not count the memory used by values in columns with dtype=object."
- "Passing memory_usage='deep' will enable a more accurate memory usage report."
- `df.info(memory_usage="deep")` → "memory usage: 420.8 KB."
- `df.memory_usage()` → int64 40000, float64 40000, datetime64[ns] 40000, timedelta64[ns] 40000, complex128 80000, object 40000, bool 5000, categorical 5800; sum 290932.
- "Storing lists inside a DataFrame or Series: ... a column containing lists has object dtype: each cell holds a reference to a separate Python object, so the column uses far more memory than a native-dtype column and no operation on it can use pandas' vectorized code paths. Because lists are not hashable, such a column also cannot be used as a group or merge key..."

<figure class="dg">
<svg viewBox="0 0 460 330" role="img" aria-label="An object column is an array of 8-byte pointers, which info counts as 40000 bytes for 5000 rows. Each pointer leads to a separate Python object such as a string or a list, which is counted only with memory_usage deep: 284.1+ KB versus 420.8 KB."><title>An object column is an array of 8-byte pointers, which info counts as 40000 bytes for 5000 rows. Each pointer leads to a separate Python object such as a string or a list, which is counted only with memory_usage deep: 284.1+ KB versus 420.8 KB.</title><desc>info() counts only the 8-byte pointers of an object column; the objects they point to need memory_usage='deep'.</desc>
<defs><marker id="d154b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What the + in info() hides</text>
<text class="s m" x="20" y="46">object column</text>
<text class="s m" x="250" y="46">separate Python objects</text>
<rect class="bx" x="20" y="56" width="110" height="28" rx="0"/>
<text class="s" x="75" y="75" text-anchor="middle">8 B pointer</text>
<rect class="bx" x="20" y="86" width="110" height="28" rx="0"/>
<text class="s" x="75" y="105" text-anchor="middle">8 B pointer</text>
<rect class="bx" x="20" y="116" width="110" height="28" rx="0"/>
<text class="s" x="75" y="135" text-anchor="middle">8 B pointer</text>
<rect class="bx" x="20" y="146" width="110" height="28" rx="0"/>
<text class="s" x="75" y="165" text-anchor="middle">8 B pointer</text>
<text class="m" x="75" y="186" text-anchor="middle">…</text>
<rect class="bxw" x="260" y="58" width="90" height="30" rx="4"/>
<text class="mono" x="305" y="78" text-anchor="middle">&#x27;abc&#x27;</text>
<path class="ln" d="M130,70 L257,73" marker-end="url(#d154b)"/>
<rect class="bxw" x="330" y="104" width="90" height="30" rx="4"/>
<text class="mono" x="375" y="124" text-anchor="middle">[1, 2]</text>
<path class="ln" d="M130,100 L327,119" marker-end="url(#d154b)"/>
<rect class="bxw" x="250" y="150" width="90" height="30" rx="4"/>
<text class="mono" x="295" y="170" text-anchor="middle">&#x27;xyz&#x27;</text>
<path class="ln" d="M130,130 L247,165" marker-end="url(#d154b)"/>
<rect class="bxw" x="340" y="196" width="90" height="30" rx="4"/>
<text class="mono" x="385" y="216" text-anchor="middle">[3]</text>
<path class="ln" d="M130,160 L337,211" marker-end="url(#d154b)"/>
<text class="s ok" x="20" y="214">counted: 5000 × 8 B = 40000</text>
<text class="s wa" x="250" y="244">not counted unless deep</text>
<text class="s mono" x="20" y="270">info()</text>
<text class="s" x="250" y="270">284.1+ KB</text>
<text class="s mono" x="20" y="290">info(memory_usage=&#x27;deep&#x27;)</text>
<text class="s ok" x="250" y="290">420.8 KB</text>
<text class="s m" x="20" y="318">lists are not hashable: no group or merge key</text>
</svg>
<figcaption>info() counts only the 8-byte pointers of an object column; the objects they point to need memory_usage=&#x27;deep&#x27;.</figcaption>
</figure>


### Source 3: https://pandas.pydata.org/docs/user_guide/categorical.html
**URL:** https://pandas.pydata.org/docs/user_guide/categorical.html
- "A categorical variable takes on a limited, and usually fixed, number of possible values (categories; levels in R)."
- "Use as categorical if a string variable consists of only a few different values. Converting such a string variable to a categorical variable will save some memory."
- "The lexical order of a variable is not the same as the logical order ('one', 'two', 'three'). By converting to a categorical and specifying an order on the categories, sorting and min/max will use the logical order instead of the lexical order."

<figure class="dg">
<svg viewBox="0 0 440 222" role="img" aria-label="Sorting the strings one, two, three gives one, three, two in lexical order. As an ordered category with categories one, two, three, sorting gives one, two, three."><title>Sorting the strings one, two, three gives one, three, two in lexical order. As an ordered category with categories one, two, three, sorting gives one, two, three.</title><desc>Strings sort by letters; an ordered category sorts by the order you gave its categories.</desc>
<text class="h" x="20" y="22">Sort: lexical vs ordered category</text>
<text class="s m" x="20" y="48">str: lexical</text>
<text class="s m" x="240" y="48">category, ordered=True</text>
<rect class="bx" x="20" y="58" width="140" height="30" rx="4"/>
<text class="mono" x="90" y="78" text-anchor="middle">one</text>
<rect class="bxo" x="240" y="58" width="140" height="30" rx="4"/>
<text class="mono" x="310" y="78" text-anchor="middle">one</text>
<rect class="bxw" x="20" y="92" width="140" height="30" rx="4"/>
<text class="mono" x="90" y="112" text-anchor="middle">three</text>
<rect class="bxo" x="240" y="92" width="140" height="30" rx="4"/>
<text class="mono" x="310" y="112" text-anchor="middle">two</text>
<rect class="bxw" x="20" y="126" width="140" height="30" rx="4"/>
<text class="mono" x="90" y="146" text-anchor="middle">two</text>
<rect class="bxo" x="240" y="126" width="140" height="30" rx="4"/>
<text class="mono" x="310" y="146" text-anchor="middle">three</text>
<text class="s wa" x="20" y="182">three before two</text>
<text class="s ok" x="240" y="182">logical order</text>
<text class="s mono" x="20" y="210">categories=[&#x27;one&#x27;,&#x27;two&#x27;,&#x27;three&#x27;], ordered=True</text>
</svg>
<figcaption>Strings sort by letters; an ordered category sorts by the order you gave its categories.</figcaption>
</figure>

- "As a signal to other Python libraries that this column should be treated as a categorical variable."
- `c1.codes` → array with dtype int8 for 2 categories ("b" coded to 0) — codes are 8-bit when categories fit.
- "Note: New categorical data are not automatically ordered. You must explicitly pass ordered=True."

## The single fact
**Codes point at unique values: two unique strings x1000 = 22000 bytes object / 2023 bytes category; 2000 unique "foo%04d" = 30000 / 34250. Low cardinality wins, high cardinality loses.**

## Source list
1. `categorical.md` — the two numeric byte-count examples, memory proportional to categories + length
2. `gotchas.md` — info(memory_usage="deep"), memory_usage(), the + symbol, object-cell cost of lists
3. `cat-struct.md` — codes/categories structure, int8 codes, logical order, signal-to-other-libraries
