# 144 — What a DataFrame Actually Is

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Before you open the internals, the DataFrame is a concept: pandas defines it as a 2-dimensional labeled data structure with columns of potentially different types. You can think of it like a spreadsheet or SQL table, or a dict of Series objects. It is not a 2D NumPy ndarray: unlike ndarray, the DataFrame's rows and columns are labeled, and — critically — data alignment is intrinsic, meaning operations between two DataFrames (or a Series and a DataFrame) automatically align on both the index and the columns, with the result carrying the union of the labels. A DataFrame can be created from a dict of 1D ndarrays, lists, dicts, or Series, a 2-D numpy.ndarray, a structured or record ndarray, a Series, or another DataFrame, with optional index and columns arguments. It is generally the most commonly used pandas object. When you need its raw values, `Series.to_numpy()` / `np.asarray(df)` converts it to an ndarray — labels discarded.

<figure class="dg">
<svg viewBox="0 0 510 330" role="img" aria-label="A DataFrame drawn as a table: an index of row labels 0 to 2 on the left, six named columns A to F, each with its own dtype. np.asarray turns it into a plain grid with no labels."><title>A DataFrame drawn as a table: an index of row labels 0 to 2 on the left, six named columns A to F, each with its own dtype. np.asarray turns it into a plain grid with no labels.</title><desc>Each column keeps its own dtype and every row has a label; np.asarray(df) keeps only the raw grid.</desc>
<defs><marker id="d143an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">DataFrame: labels + typed columns</text>
<rect class="bx" x="12" y="40" width="48" height="24" rx="4"/>
<text class="s m" x="36" y="56.32" text-anchor="middle">index</text>
<rect class="bxa" x="60" y="40" width="62" height="24" rx="4"/>
<text class="ac" x="91" y="57.04" text-anchor="middle">A</text>
<rect class="bx" x="60" y="64" width="62" height="34"/>
<text class="s m" x="91" y="85" text-anchor="middle">float64</text>
<rect class="bxa" x="122" y="40" width="80" height="24" rx="4"/>
<text class="ac" x="162" y="57.04" text-anchor="middle">B</text>
<rect class="bx" x="122" y="64" width="80" height="34"/>
<text class="s m" x="162" y="78" text-anchor="middle">datetime64</text>
<text class="s m" x="162" y="92" text-anchor="middle">[us]</text>
<rect class="bxa" x="202" y="40" width="62" height="24" rx="4"/>
<text class="ac" x="233" y="57.04" text-anchor="middle">C</text>
<rect class="bx" x="202" y="64" width="62" height="34"/>
<text class="s m" x="233" y="85" text-anchor="middle">float32</text>
<rect class="bxa" x="264" y="40" width="62" height="24" rx="4"/>
<text class="ac" x="295" y="57.04" text-anchor="middle">D</text>
<rect class="bx" x="264" y="64" width="62" height="34"/>
<text class="s m" x="295" y="85" text-anchor="middle">int32</text>
<rect class="bxa" x="326" y="40" width="70" height="24" rx="4"/>
<text class="ac" x="361" y="57.04" text-anchor="middle">E</text>
<rect class="bx" x="326" y="64" width="70" height="34"/>
<text class="s m" x="361" y="85" text-anchor="middle">category</text>
<rect class="bxa" x="396" y="40" width="50" height="24" rx="4"/>
<text class="ac" x="421" y="57.04" text-anchor="middle">F</text>
<rect class="bx" x="396" y="64" width="50" height="34"/>
<text class="s m" x="421" y="85" text-anchor="middle">str</text>
<rect class="bx" x="12" y="64" width="48" height="34"/>
<text class="s m" x="36" y="85" text-anchor="middle">dtype</text>
<rect class="bxa" x="12" y="98" width="48" height="24"/>
<text class="ac" x="36" y="115.04" text-anchor="middle">0</text>
<rect class="bx" x="60" y="98" width="386" height="24"/>
<rect class="bxa" x="12" y="122" width="48" height="24"/>
<text class="ac" x="36" y="139.04" text-anchor="middle">1</text>
<rect class="bx" x="60" y="122" width="386" height="24"/>
<rect class="bxa" x="12" y="146" width="48" height="24"/>
<text class="ac" x="36" y="163.04" text-anchor="middle">2</text>
<rect class="bx" x="60" y="146" width="386" height="24"/>
<path class="gr" d="M122,64 V170"/>
<path class="gr" d="M202,64 V170"/>
<path class="gr" d="M264,64 V170"/>
<path class="gr" d="M326,64 V170"/>
<path class="gr" d="M396,64 V170"/>
<text class="s m" x="454" y="113">row</text>
<text class="s m" x="454" y="127">labels</text>
<text class="s m" x="454" y="52">column</text>
<text class="s m" x="454" y="66">labels</text>
<path class="ln" d="M250,178 V206" marker-end="url(#d143an)"/>
<text class="s mono" x="260" y="197">np.asarray(df)</text>
<rect class="bxw" x="60" y="214" width="386" height="72"/>
<path class="gr" d="M60,238 H446"/>
<path class="gr" d="M60,262 H446"/>
<path class="gr" d="M122,214 V286"/>
<path class="gr" d="M202,214 V286"/>
<path class="gr" d="M264,214 V286"/>
<path class="gr" d="M326,214 V286"/>
<path class="gr" d="M396,214 V286"/>
<text class="s wa" x="253" y="306" text-anchor="middle">no row labels, no column names</text>
<text class="s wa" x="253" y="322" text-anchor="middle">one dtype for the whole grid</text>
</svg>
<figcaption>Each column keeps its own dtype and every row has a label; np.asarray(df) keeps only the raw grid.</figcaption>
</figure>

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/dsintro.html — Intro to data structures (pandas docs)
**URL:** https://pandas.pydata.org/docs/user_guide/dsintro.html
- "Series is a one-dimensional labeled array capable of holding any data type (integers, strings, floating point numbers, Python objects, etc.). The axis labels are collectively referred to as the index."
- "Fundamentally, data alignment is intrinsic. The link between labels and data will not be broken unless done so explicitly by you."
- "DataFrame is a 2-dimensional labeled data structure with columns of potentially different types. You can think of it like a spreadsheet or SQL table, or a dict of Series objects. It is generally the most commonly used pandas object."
- "Like Series, DataFrame accepts many different kinds of input: Dict of 1D ndarrays, lists, dicts, or Series. 2-D numpy.ndarray. Structured or record ndarray. A Series. Another DataFrame."
- "DataFrame is not intended to work exactly like a 2-dimensional NumPy ndarray."
- "You can treat a DataFrame semantically like a dict of like-indexed Series objects."
- "Data alignment between DataFrame objects automatically align on both the columns and the index (row labels). Again, the resulting object will have the union of the column and row labels."

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="df1 has rows a, b, c and column x. df2 has rows b, c, d and columns x and y. Their sum has rows a to d and columns x and y; only b and c in column x get numbers, every other cell is NaN."><title>df1 has rows a, b, c and column x. df2 has rows b, c, d and columns x and y. Their sum has rows a to d and columns x and y; only b and c in column x get numbers, every other cell is NaN.</title><desc>Addition matches rows and columns by label; the result has the union of both, and cells with no partner become NaN.</desc>
<text class="h" x="20" y="22">df1 + df2 aligns on labels</text>
<text class="s mono" x="66" y="52" text-anchor="middle">df1</text>
<rect class="bxa" x="44" y="60" width="44" height="22" rx="4"/>
<text class="ac s" x="66" y="75.32" text-anchor="middle">x</text>
<rect class="bxa" x="20" y="84" width="24" height="26"/>
<text class="ac s" x="32" y="101.32" text-anchor="middle">a</text>
<rect class="bx" x="44" y="84" width="44" height="26"/>
<text class="s" x="66" y="101.32" text-anchor="middle">1</text>
<rect class="bxa" x="20" y="114" width="24" height="26"/>
<text class="ac s" x="32" y="131.32" text-anchor="middle">b</text>
<rect class="bx" x="44" y="114" width="44" height="26"/>
<text class="s" x="66" y="131.32" text-anchor="middle">2</text>
<rect class="bxa" x="20" y="144" width="24" height="26"/>
<text class="ac s" x="32" y="161.32" text-anchor="middle">c</text>
<rect class="bx" x="44" y="144" width="44" height="26"/>
<text class="s" x="66" y="161.32" text-anchor="middle">3</text>
<text class="l" x="104" y="140" text-anchor="middle">+</text>
<text class="s mono" x="194" y="52" text-anchor="middle">df2</text>
<rect class="bxa" x="150" y="60" width="44" height="22" rx="4"/>
<text class="ac s" x="172" y="75.32" text-anchor="middle">x</text>
<rect class="bxa" x="194" y="60" width="44" height="22" rx="4"/>
<text class="ac s" x="216" y="75.32" text-anchor="middle">y</text>
<rect class="bxa" x="126" y="114" width="24" height="26"/>
<text class="ac s" x="138" y="131.32" text-anchor="middle">b</text>
<rect class="bx" x="150" y="114" width="44" height="26"/>
<text class="s" x="172" y="131.32" text-anchor="middle">10</text>
<rect class="bx" x="194" y="114" width="44" height="26"/>
<text class="s" x="216" y="131.32" text-anchor="middle">5</text>
<rect class="bxa" x="126" y="144" width="24" height="26"/>
<text class="ac s" x="138" y="161.32" text-anchor="middle">c</text>
<rect class="bx" x="150" y="144" width="44" height="26"/>
<text class="s" x="172" y="161.32" text-anchor="middle">20</text>
<rect class="bx" x="194" y="144" width="44" height="26"/>
<text class="s" x="216" y="161.32" text-anchor="middle">6</text>
<rect class="bxa" x="126" y="174" width="24" height="26"/>
<text class="ac s" x="138" y="191.32" text-anchor="middle">d</text>
<rect class="bx" x="150" y="174" width="44" height="26"/>
<text class="s" x="172" y="191.32" text-anchor="middle">30</text>
<rect class="bx" x="194" y="174" width="44" height="26"/>
<text class="s" x="216" y="191.32" text-anchor="middle">7</text>
<text class="l" x="256" y="140" text-anchor="middle">=</text>
<text class="s mono" x="358" y="52" text-anchor="middle">df1 + df2</text>
<rect class="bxa" x="306" y="60" width="52" height="22" rx="4"/>
<text class="ac s" x="332" y="75.32" text-anchor="middle">x</text>
<rect class="bxa" x="358" y="60" width="52" height="22" rx="4"/>
<text class="ac s" x="384" y="75.32" text-anchor="middle">y</text>
<rect class="bxa" x="282" y="84" width="24" height="26"/>
<text class="ac s" x="294" y="101.32" text-anchor="middle">a</text>
<rect class="bxw" x="306" y="84" width="52" height="26"/>
<text class="s wa" x="332" y="101.32" text-anchor="middle">NaN</text>
<rect class="bxw" x="358" y="84" width="52" height="26"/>
<text class="s wa" x="384" y="101.32" text-anchor="middle">NaN</text>
<rect class="bxa" x="282" y="114" width="24" height="26"/>
<text class="ac s" x="294" y="131.32" text-anchor="middle">b</text>
<rect class="bxo" x="306" y="114" width="52" height="26"/>
<text class="s" x="332" y="131.32" text-anchor="middle">12.0</text>
<rect class="bxw" x="358" y="114" width="52" height="26"/>
<text class="s wa" x="384" y="131.32" text-anchor="middle">NaN</text>
<rect class="bxa" x="282" y="144" width="24" height="26"/>
<text class="ac s" x="294" y="161.32" text-anchor="middle">c</text>
<rect class="bxo" x="306" y="144" width="52" height="26"/>
<text class="s" x="332" y="161.32" text-anchor="middle">23.0</text>
<rect class="bxw" x="358" y="144" width="52" height="26"/>
<text class="s wa" x="384" y="161.32" text-anchor="middle">NaN</text>
<rect class="bxa" x="282" y="174" width="24" height="26"/>
<text class="ac s" x="294" y="191.32" text-anchor="middle">d</text>
<rect class="bxw" x="306" y="174" width="52" height="26"/>
<text class="s wa" x="332" y="191.32" text-anchor="middle">NaN</text>
<rect class="bxw" x="358" y="174" width="52" height="26"/>
<text class="s wa" x="384" y="191.32" text-anchor="middle">NaN</text>
<text class="s" x="20" y="222">rows:    {a,b,c} ∪ {b,c,d} = {a,b,c,d}</text>
<text class="s" x="20" y="242">columns: {x} ∪ {x,y} = {x,y}</text>
<text class="s wa" x="20" y="262">a label with no partner gives NaN</text>
</svg>
<figcaption>Addition matches rows and columns by label; the result has the union of both, and cells with no partner become NaN.</figcaption>
</figure>

- "When a binary ufunc is applied to a Series and Index, the Series implementation takes precedence and a Series is returned... As usual, the union of the two indices is taken, and non-overlapping values are filled with missing values."

### Source 2: https://www.databricks.com/blog/what-is-pandas-dataframe — What is a Pandas Dataframe?
**URL:** https://www.databricks.com/blog/what-is-pandas-dataframe
- "Python pandas' primary two-dimensional labeled data structure with typed columns, offering powerful data manipulation, indexing, and analysis capabilities."
- "pandas uses data such as CSV or TSV files or a SQL (Structured Query Language) database and turns them into a Python object with rows and columns known as a DataFrame."
- "Similar to the way Excel works, pandas DataFrames allow you to store and manipulate tabular data in rows of observations and columns of variables."

### Source 3: https://pandas.pydata.org/docs/user_guide/10min.html — 10 minutes to pandas (pandas docs)
**URL:** https://pandas.pydata.org/docs/user_guide/10min.html
- "In this section we will give a brief overview of the most important data structures implemented in pandas... Series: a one-dimensional labeled array holding data of any type."
- "DataFrame: a two-dimensional data structure that holds data like a two-dimension array or a table with rows and columns."
- "The columns of the resulting DataFrame have different dtypes: A float64, B datetime64[us], C float32, D int32, E category, F str."

## The single fact
**A DataFrame is a 2D labeled table with typed columns — you think of it as a spreadsheet, SQL table, or dict of Series — and unlike NumPy, its labels force every operation to align automatically, with the union of labels as the result.**

## Source list
1. `pandas-dsintro.md` — The official DataFrame definition: 2D labeled, typed columns, dict of Series, alignment
2. `databricks-df.md` — The table/spreadsheet view: rows of observations, columns of variables, typed columns
3. `pandas-10min.md` — The quick-start model: a table with rows and columns, different column dtypes
