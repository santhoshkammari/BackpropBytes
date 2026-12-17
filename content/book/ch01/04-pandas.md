# Pandas

## Idea
Pandas puts labels on NumPy arrays and groups same-dtype columns into blocks. When you know this engine, the silent NaNs, slow `apply()`, `transform` vs `agg` and exploding merges all make sense.

## Picture
```mermaid
flowchart LR
  A["DataFrame"] --> B["BlockManager<br/>same-dtype blocks"]
  A --> C["Index<br/>loc vs iloc"]
  C --> D["Alignment<br/>silent NaN"]
  A --> E["Method chaining"]
  E --> F["GroupBy<br/>split, apply, combine"]
  F --> G["agg: one row per group"]
  F --> H["transform: every row"]
  A --> I["Merge<br/>validate keys"]
  B --> J["Memory: category, Arrow"]
  J --> K["Copy-on-Write, Polars"]
```

**TL;DR:** Pandas wraps NumPy arrays with labels and dtype awareness. **BlockManager** groups same-type columns into contiguous memory blocks. Know this engine. Then index alignment producing NaN, `apply()` running much slower than vectorized ops, `transform` driving feature engineering, `agg` summarizing groups, and unvalidated merges doubling row count all make sense. See engine underneath. Pandas patterns stop feeling memorized.

Pandas breaks in quiet ways. Arithmetic adds silent NaN. Merge doubles DataFrame size. `SettingWithCopyWarning` appears and gets suppressed. Need mental model. This chapter opens hood.

Pandas handles tabular data in Python. Use it for rows, columns, cleaning, transforming, exploring, preparing data for modeling. It sits on NumPy and adds labels. Rows get index. Columns get names. That labeling system is Pandas' biggest strength and biggest trap.

## What a DataFrame Actually Is

Start small. Track three employees at small company:

```python
import pandas as pd

df = pd.DataFrame({
    "name": ["Alice", "Bob", "Carol"],
    "department": ["Engineering", "Sales", "Engineering"],
    "salary": [95000, 72000, 88000],
})
print(df)
```

You see table: three rows, three columns. Pandas sees internal layout. Under hood, DataFrame uses internal object called **BlockManager**. It does not store columns one by one. It groups same-dtype columns into contiguous memory blocks, each block a NumPy array. Tiny DataFrame above has two blocks: integer column `salary`, object columns `name` and `department`.

Think filing cabinet. Financial docs in one drawer. Legal docs in another. **BlockManager** does same with dtypes. All `int64` columns sit in one contiguous NumPy array, all `float64` columns in another, all `object` columns in third. This grouping makes vectorized ops fast. Compute `df["salary"] * 1.1`. Pandas skips Python loop over integers. It hands whole block to NumPy, which works over contiguous C-level memory in one pass.

Can peek at this machinery:

```python
print(df._data)  # the BlockManager
for block in df._data.blocks:
    print(type(block).__name__, block.shape, block.dtype)
```

Went long time not knowing this existed. Then many Pandas quirks made sense. New column with different dtype costs extra because new block gets created. Same-type column ops run fast because they share contiguous NumPy array. Mixed-type ops run slower because data lives in separate blocks.

**Series** comes from pulling one column out of DataFrame. One-dimensional labeled array: values plus index. DataFrame-to-Series relationship looks like spreadsheet to one column in spreadsheet. Column keeps row labels.

Labeling system — index — gets interesting. Dangerous too.

## The Index Trap — loc, iloc, and Alignment

Every DataFrame has index, even if you never set one. Default is `0, 1, 2, ...`, a **RangeIndex**. First trap lives here. Pandas has two selectors: `.loc[]` picks by *label*. `.iloc[]` picks by *position*. With default 0-based index, labels and positions match, so things feel same. Once they diverge — after filter leaving index `[0, 2, 5]` — results diverge too.

```python
filtered = df[df["salary"] > 75000]
print(filtered.index)  # Int64Index([0, 2]) — positions 0 and 2 from the original

print(filtered.loc[2])   # row with LABEL 2 (Carol) — works
print(filtered.iloc[1])  # row at POSITION 1 (also Carol) — works
print(filtered.loc[1])   # KeyError! There is no label 1 in this index
```

`.loc[0:2]` returns labels 0 through 2 *inclusive*. Label slicing works that way. `.iloc[0:2]` returns positions 0 and 1, excluding 2. Standard Python slicing. Inclusive vs exclusive bites everyone once.

Default move: use `.loc`. Use `.query()` for complex filters. Use `.iloc` when you need positions. Unsure about index? Call `.reset_index(drop=True)` and get clean 0-based sequence.

But index not finished causing trouble. Worst behavior is not selection.

## The Silent NaN Factory

This bug cost me day of debugging on real project. Want you to avoid same hit. Pandas aligns arithmetic on index labels. Not position. Watch:

```python
s1 = pd.Series([10, 20, 30], index=["A", "B", "C"])
s2 = pd.Series([1, 2, 3], index=["B", "C", "D"])

result = s1 + s2
print(result)
# A     NaN
# B    21.0
# C    32.0
# D     NaN
```

Asked for sum of two three-element Series. Got four elements, two NaN. No error. No warning. Pandas matched labels `"B"` with `"B"` and `"C"` with `"C"`. Labels appearing in only one Series — `"A"` and `"D"` — became NaN.

In notebook, you notice fast. In production pipeline, these Series hide inside intermediate steps. Then you get wrong numbers that *look* plausible. Output shape looks right. Values look close enough. Downstream aggregations, model training, reports all run. Data is wrong.

Defense is simple. Before arithmetic between Series or DataFrames, make sure indexes match or reset them:

```python
# Option 1: assert alignment
assert s1.index.equals(s2.index), "Index mismatch — will produce NaN"

# Option 2: reset both to positional
result = s1.values + s2.values  # pure NumPy, no alignment
```

Once you know this, you see it everywhere. Mismatched indexes in `pd.concat([df1, df2], axis=1)` fill columns with NaN. Assigning filtered Series back into DataFrame works sometimes and fails sometimes for same reason. Index always mediates, silently.

Enough danger. Build something pleasant.

## Method Chaining as an Assembly Line

Back to small company. Data grew. Now CSV has employee records — names, departments, salaries, hire dates, performance scores. Old style looks like this:

```python
# Assume df has columns: name, department, salary, hire_date, performance
df2 = df[df["salary"] > 50000]
df2 = df2.copy()
df2["tenure_years"] = (pd.Timestamp.now() - df2["hire_date"]).dt.days / 365
grouped = df2.groupby("department")
result = grouped.agg(avg_score=("performance", "mean"))
result = result.sort_values("avg_score", ascending=False)
```

Five intermediate variables. Each is DataFrame snapshot used once by next line. Insert step — like filtering contractors — and you renumber downstream logic. Remove step, same mess. Like assembly line where each worker drops output on separate table and next worker walks over to grab it.

Method chaining keeps assembly line but adds conveyor belt. Each step takes previous DataFrame, transforms it, passes it along:

```python
result = (
    df
    .query("salary > 50000")
    .assign(tenure_years=lambda d: (pd.Timestamp.now() - d["hire_date"]).dt.days / 365)
    .groupby("department")
    .agg(avg_score=("performance", "mean"))
    .sort_values("avg_score", ascending=False)
)
```

Same result. Reads top to bottom. Add step by inserting line. Remove step by deleting line. Nothing else changes.

Three methods keep conveyor belt moving. `.assign()` creates new columns mid-chain. `lambda d:` sees DataFrame as it exists *at that point* in chain, not some variable from three lines back. `.query()` filters rows with string expression. More readable than `&` / `|` /parentheses-heavy boolean indexing, and for large numeric DataFrames it can use numexpr for 2-10x speedups. `.pipe()` plugs custom functions into chain. Each function takes DataFrame, returns DataFrame, becomes named testable pipeline step:

```python
def remove_outliers(df, col, n_std=3):
    mean, std = df[col].mean(), df[col].std()
    return df.query(f"{col} > {mean - n_std * std} and {col} < {mean + n_std * std}")

def add_tenure(df):
    return df.assign(
        tenure_years=lambda d: (pd.Timestamp.now() - d["hire_date"]).dt.days / 365,
        is_senior=lambda d: ((pd.Timestamp.now() - d["hire_date"]).dt.days / 365) > 5,
    )

features = (
    df
    .pipe(remove_outliers, "salary")
    .pipe(add_tenure)
    .drop(columns=["hire_date", "employee_id"])
)
```

Use `.pipe()` instead of nested calls because `add_tenure(remove_outliers(df, "salary"))` reads inside-out and turns ugly after two functions. Assembly line rule: keep stations in order, left to right. Not nested like Russian dolls.

Chaining looks elegant, but it handles one DataFrame moving one way. What if you need work *within groups* of rows? Real work starts there.

## GroupBy — Split, Apply, Combine from Scratch

Back to employee DataFrame. Now five people across three departments:

```python
df = pd.DataFrame({
    "name": ["Alice", "Bob", "Carol", "Dave", "Eve"],
    "department": ["Eng", "Sales", "Eng", "Sales", "Eng"],
    "salary": [95000, 72000, 88000, 68000, 102000],
})
```

Need average salary per department. Mental model has three steps. First, **split** rows into groups — Eng rows in one pile, Sales rows in another. Second, **apply** operation to each pile — compute mean salary. Third, **combine** results into new DataFrame. That split-apply-combine pattern powers `groupby`.

```python
df.groupby("department")["salary"].mean()
# department
# Eng      95000.0
# Sales    70000.0
```

Under hood, Pandas builds mapping from each unique grouping value to row positions where that value appears. For categorical columns, mapping is almost free because category codes already are integer positions. For string columns, Pandas must hash every value to group rows. That is why `groupby` on categorical column can run meaningfully faster than on string column. Hashing step gets skipped.

Modern aggregation uses **named aggregation**. Each keyword argument becomes output column name:

```python
summary = (
    df.groupby("department")
    .agg(
        avg_salary=("salary", "mean"),
        headcount=("name", "count"),
        max_salary=("salary", "max"),
    )
)
```

Result gets clean column names instead of MultiIndex you flatten right away. In production code, named aggregation is style you want.

But aggregation shrinks each group to one row. What if you need result *back on every original row*?

## transform vs agg — The Distinction That Matters

This concept separates knowing Pandas from being productive in Pandas. Both work on groups. Both accept functions. But return shapes differ completely. Pick wrong one and you get error or hour of confused debugging.

`agg` reduces each group to one row. Put in DataFrame with 5 rows across 2 groups, get 2 rows out. Summary. `transform` returns value for *every row in original DataFrame*, broadcasting group result back to each row in that group. Same row count in. Same row count out.

```python
# agg: 5 rows in → 2 rows out (one per department)
df.groupby("department")["salary"].agg("mean")

# transform: 5 rows in → 5 rows out (group mean repeated for each member)
df["dept_avg"] = df.groupby("department")["salary"].transform("mean")
print(df)
#     name department  salary  dept_avg
# 0  Alice        Eng   95000   95000.0
# 1    Bob      Sales   72000   70000.0
# 2  Carol        Eng   88000   95000.0
# 3   Dave      Sales   68000   70000.0
# 4    Eve        Eng  102000   95000.0
```

See it? Every Eng employee got 95000 as `dept_avg`. Every Sales employee got 70000. Group result broadcast back. This drives feature engineering in ML. Need "this row relative to its group"? Use `transform`.

Z-score inside each department? `transform`:

```python
df["salary_zscore"] = (
    df.groupby("department")["salary"]
    .transform(lambda x: (x - x.mean()) / x.std())
)
```

Fill missing ages with group median instead of global median? `transform`:

```python
df["age"] = df.groupby("department")["age"].transform(lambda x: x.fillna(x.median()))
```

Rank employees inside department? `transform`:

```python
df["salary_rank"] = df.groupby("department")["salary"].transform("rank", ascending=False)
```

I still reach for `apply` first sometimes, then stop myself. `apply` is escape hatch. It runs Python function on each group, so you pay Python overhead per group, lose vectorization, and GIL keeps work on one thread. Before using `apply`, ask if `agg`, `transform`, or vectorized ops can do job. Almost always yes. Save `apply` for truly custom group logic, like "top 3 rows per group by score" — and even there, clever sorting plus `.head()` often beats `nlargest` inside `apply`.

So far, one DataFrame. Real data lives in multiple tables. Combining them gets treacherous.

## Merge — Hash Joins, Row Explosions, and Defensive Coding

Add second table to running example — department budget lookup:

```python
budgets = pd.DataFrame({
    "department": ["Eng", "Sales", "Marketing"],
    "budget": [500000, 300000, 200000],
})
```

We want each employee row to carry department budget. That means merge — specifically left join, because we want all employees even if department has no budget row:

```python
merged = pd.merge(df, budgets, on="department", how="left")
```

Under hood, Pandas often builds hash table from join keys in one table — usually smaller one — then scans other table and looks up each key. That is O(N), fast for unsorted data. If both sides are already sorted on join key, Pandas can use sort-merge join instead — walk both tables together and match keys on way through. You do not pick algorithm. Pandas picks from data.

Mechanics stay straightforward for one-to-one and many-to-one joins. Nightmare starts with many-to-many.

| **Merge Type** | **Keeps** | **SQL Equivalent** | **Typical Use** |
|---|---|---|---|
| `inner` | Only matching keys in both | `INNER JOIN` | Safest default |
| `left` | All left rows, matched right | `LEFT JOIN` | Enrich a main table with lookup data |
| `outer` | All rows from both | `FULL OUTER JOIN` | Complete picture (expect NaNs) |

#### 🚨 The Row Explosion

If left table has 3 rows with key `"Eng"` and right table has 4 rows with key `"Eng"`, result gets 12 rows for that key alone. Cartesian product. Many-to-many join. DataFrame can silently quadruple in size. Downstream numbers still look reasonable. Model still trains. But data is duplicated and corrupted. Seen this hide in production for weeks.

Defense is one parameter:

```python
# This will raise MergeError if the right side has duplicate keys
merged = pd.merge(df, budgets, on="department", validate="many_to_one")

# indicator=True adds a _merge column showing which rows matched
merged = pd.merge(df, budgets, on="department", how="outer", indicator=True)
print(merged["_merge"].value_counts())
# both          5
# right_only    1   ← Marketing had no employees — investigate or ignore
```

For stacking rows — appending DataFrames with same columns — use `pd.concat([df1, df2], ignore_index=True)`. Always pass `ignore_index=True`. Without it, duplicate index values remain, and later index-aligned operations produce wrong results. Silent NaN factory again.

## Memory — Where the Bytes Go

Remember filing cabinet analogy — **BlockManager** grouping columns by dtype? That architecture directly shapes memory use. DataFrame memory footprint equals sum of its blocks, and each block size depends on column dtypes inside it.

Biggest memory waste in most Pandas code: string columns stored as `object`. Then each cell is full Python object — pointer to Python string on heap, string itself, plus Python object overhead. For column like `"department"` with 3 unique values across million rows, that means million separate Python string objects, mostly duplicates.

**category** dtype fixes this. It stores dictionary of unique values — categories — plus array of integer codes pointing into dictionary. Three unique values means three stored strings plus million tiny integers. Often saves 90%+ memory:

```python
print(df["department"].memory_usage(deep=True))  # e.g., 320 bytes as object
df["department"] = df["department"].astype("category")
print(df["department"].memory_usage(deep=True))  # e.g., 179 bytes as category — small data, small savings
# On 1M rows: object ~60MB → category ~2MB. That's where it matters.
```

Numeric columns have same story. Pandas defaults to `int64` — 8 bytes per value. If column holds ages 0-120, `int8` — 1 byte — is enough. That cuts 87% per column. `pd.to_numeric(df["age"], downcast="integer")` picks smallest integer type that fits data range.

For string-heavy DataFrames in pandas 2.0+, stronger option exists: **PyArrow backend**. Strings stop being Python objects. They use Apache Arrow native format — contiguous, immutable, operable from C++ without Python overhead. Memory drops 2-5x. String ops like `.str.contains()` can run 2-10x faster:

```python
df = pd.read_csv("data.csv", dtype_backend="pyarrow")  # all columns use Arrow types
# or selectively:
df["name"] = df["name"].astype("string[pyarrow]")
```

Arrow backend also enables zero-copy interchange with Polars, Spark, and other Arrow-native tools — no serialization, no copies. If pipelines move DataFrames between systems, this is future.

Check total memory with `df.memory_usage(deep=True).sum() / 1e6` for megabytes. If 100K-row DataFrame eats 500MB, problem is not Pandas. Problem is dtype.

## Performance — Why apply() Is a Python Loop in Disguise

Almost every Pandas performance problem I have seen in production comes from one root cause: Python-level row iteration. Assembly-line analogy helps. Vectorized operation is machine stamping every piece on conveyor in one pass — one call to C-level NumPy code, millions of ops. `apply(axis=1)` is worker pulling each piece off belt, handling it by hand, then putting it back. Worker is Python interpreter. Machine is thousands of times faster.

```python
# SLOW: apply with axis=1 — Python loop over every row
df["full_name"] = df.apply(lambda r: r["first"] + " " + r["last"], axis=1)

# FAST: vectorized string concatenation — single C-level pass
df["full_name"] = df["first"] + " " + df["last"]

# SLOW: apply for string cleaning
df["clean"] = df["name"].apply(lambda x: x.strip().lower())

# FAST: .str accessor methods — vectorized
df["clean"] = df["name"].str.strip().str.lower()
```

`.str` and `.dt` are Pandas vectorized interfaces for string and datetime work. Whenever you see `.apply(lambda x: x.some_string_method())`, there is almost certainly matching `.str` version running 5-50x faster. Same story for datetime work with `.dt`.

For complex numeric expressions across columns, `.eval()` and `.query()` use **numexpr**. It compiles expressions to bytecode and runs them in multi-threaded C on cache-friendly chunks. On million-row DataFrames, this can be 2-10x faster than equivalent Python expressions. Tradeoff: numexpr handles numeric and boolean ops, not string manipulation or custom Python functions.

When you truly must iterate — rare — use `df.itertuples()` over `df.iterrows()`. `iterrows()` builds new Series for every row. That is Python object allocation overhead multiplied by row count. `itertuples()` returns lightweight namedtuples, 5-10x faster. But if you want either one, pause and ask whether vectorized approach exists. Usually it does.

## Missing Data — The Kind That Looks Like Data

Missing values trick you because they join computations without errors. `NaN + 5` gives `NaN`. `NaN > 3` gives `False`. Mean over column with NaNs silently skips them by default. Data does not shout "broken." It whispers.

Before `fillna()`, ask most important question: *why* is value missing? Null `treatment_end_date` may mean patient still in treatment — structural missingness. Filling date there would lie. Null `age` in survey may be random because person skipped question. These cases need different strategies. Pandas will not tell you which.

Gotcha that bites everyone once: `NaN != NaN` in IEEE 754 floating point. Do not check missing values with `==`:

```python
import numpy as np
print(np.nan == np.nan)  # False — by definition

# Wrong:
df[df["col"] == np.nan]  # returns empty DataFrame, always

# Right:
df[df["col"].isna()]  # finds the actual missing values
```

#### 🚨 fillna Leakage in ML

When imputing missing values in machine learning pipeline, never compute fill statistics on full dataset. Median from all data includes test-set information, and using it on training data creates leakage. Compute on train. Apply to both: `median_val = X_train["age"].median()`, then `X_train["age"].fillna(median_val)` and `X_test["age"].fillna(median_val)`.

## Copy-on-Write and the Future

For years, nobody fully knew when Pandas returned view versus copy. Not just beginners. Experienced engineers too. Rules were inconsistent. Single-dtype slice might be view, so edits changed original. Multi-dtype slice might be copy, so edits changed nothing. Chained indexing like `df[mask]["col"] = value` might update DataFrame or silently do nothing, depending on internal details that could change across Pandas versions. `SettingWithCopyWarning` existed because library itself could not guarantee outcome.

Starting in pandas 3.0, **Copy-on-Write** (CoW) becomes default. Rule gets clean. Write `df2 = df1`, both point to same underlying data. Modify either one, and only modified object gets its own private copy of affected data. Until write happens, memory is not wasted on duplication.

This kills whole class of view-vs-copy bugs. Chained assignment becomes predictable. Intermediate DataFrames in method chain share memory until mutation. Read-only ops — filtering, selecting, passing DataFrames between functions — become almost free in memory terms. First write pays copy cost, but you would pay that cost anyway.

If you're on pandas 2.x, opt in early with `pd.set_option("mode.copy_on_write", True)`. For new projects, no reason to skip it.

## When Pandas Isn't Enough

Pandas uses eager execution. Every filter, `groupby`, merge runs immediately and materializes full intermediate result in memory. At 100MB dataset, fine. At 10GB, intermediates pile up fast. RAM runs out not because final result is huge, but because three intermediate DataFrames sit in memory at same time.

**Polars** tackles this most directly. Written in Rust. Supports eager and lazy execution. In lazy mode, you describe chain of ops, and Polars builds query plan, then optimizes before execution. It can fuse filters with aggregations, drop unused columns, and parallelize across all CPU cores. Benchmarks often show 1.5-20x speedups over Pandas, depending on workload, with lower memory use.

Practical rule: prototype in Pandas because ecosystem integration is deeper — scikit-learn, statsmodels, most ML libraries expect Pandas DataFrames or NumPy arrays. When data outgrows comfortable RAM or pipeline step taking seconds turns into minutes, try Polars. API is similar enough that migration is often one day of work, not rewrite. If pipeline moves data between systems — Spark, DuckDB, other Python processes — Arrow backend in both Pandas and Polars gives zero-copy interchange, no serialization overhead.

Broader trend: Apache Arrow is becoming lingua franca of in-memory columnar data. Pandas, Polars, DuckDB, Spark, and many other tools speak it. Thinking in Arrow-backed dtypes and columnar operations positions you well no matter which library wins next benchmark fight.

## Recall
1. What does the BlockManager do with a DataFrame's columns?
2. What is the difference between `.loc[0:2]` and `.iloc[0:2]`?
3. Why does `s1 + s2` give NaN for some rows with no error?
4. When do you use `transform` instead of `agg`?
5. How can a merge silently multiply your row count, and which parameter defends against it?
6. Why is `df[df["col"] == np.nan]` always empty?
7. What rule does Copy-on-Write give for `df2 = df1`?

<details><summary>Answers</summary>

1. It groups same-dtype columns into contiguous memory blocks, each block a NumPy array.
2. `.loc[0:2]` picks labels 0 to 2 inclusive. `.iloc[0:2]` picks positions 0 and 1 (standard Python slicing, 2 excluded).
3. Pandas aligns arithmetic on index labels, not positions. Labels that appear in only one Series become NaN.
4. When you need the group result back on every original row (for example group mean, z-score, rank inside the group). `agg` reduces each group to one row.
5. A many-to-many join makes a Cartesian product (3 left rows times 4 right rows give 12 rows for that key). `validate="many_to_one"` raises `MergeError` if the right side has duplicate keys.
6. `NaN != NaN` in IEEE 754, so the comparison is always False. Use `.isna()`.
7. Both point to the same data. Only the object that you modify gets its own private copy of the affected data, at the time of the write.

</details>

## Related on BackpropBytes
- [The DataFrame model](../learn/30-the-dataframe-model.html)
- [Workflow](../learn/31-workflow.html)
- [Missing data](../learn/32-missing-data.html)
- [Memory and performance](../learn/33-memory-and-performance.html)
- [Lineage: pandas internals and beyond](../learn/34-lineage-pandas-internals-and-beyond.html)
- [150 — Merge — Hash Joins, Row Explosions, and Defensive Coding](../topics/150-merge-hash-joins-row-explosions-and-defensive-coding.html)
