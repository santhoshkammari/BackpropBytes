# 144 — What a DataFrame Actually Is

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Before you open the internals, the DataFrame is a concept: pandas defines it as a 2-dimensional labeled data structure with columns of potentially different types. You can think of it like a spreadsheet or SQL table, or a dict of Series objects. It is not a 2D NumPy ndarray: unlike ndarray, the DataFrame's rows and columns are labeled, and — critically — data alignment is intrinsic, meaning operations between two DataFrames (or a Series and a DataFrame) automatically align on both the index and the columns, with the result carrying the union of the labels. A DataFrame can be created from a dict of 1D ndarrays, lists, dicts, or Series, a 2-D numpy.ndarray, a structured or record ndarray, a Series, or another DataFrame, with optional index and columns arguments. It is generally the most commonly used pandas object. When you need its raw values, `Series.to_numpy()` / `np.asarray(df)` converts it to an ndarray — labels discarded.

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
