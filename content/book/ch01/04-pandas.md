# Pandas

## Idea
Pandas puts labels on NumPy arrays and groups same-dtype columns into blocks. When you know this engine, the silent NaNs, slow `apply()`, `transform` vs `agg` and exploding merges all make sense.

## Picture
```mermaid
flowchart LR
    accTitle: Pandas
    accDescr: Flowchart: DataFrame; BlockManager same-dtype blocks; Index loc vs iloc; Alignment silent NaN; Method chaining; GroupBy split, apply, combine; ...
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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="The df table with columns name, department and salary is stored as two blocks: an object block holding name and department, and an int64 block holding salary as one NumPy array."><title>The df table with columns name, department and salary is stored as two blocks: an object block holding name and department, and an int64 block holding salary as one NumPy array.</title><desc>Columns of the same dtype share one block, so a salary operation is one NumPy call on one array.</desc>
<defs><marker id="b0104aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0104ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="20">df as you see it</text>
<rect class="bx" x="16" y="28" width="64" height="26"/>
<text class="s" x="48" y="45.2" text-anchor="middle">name</text>
<rect class="bx" x="16" y="54" width="64" height="26"/>
<text class="s mono" x="48" y="71.2" text-anchor="middle">Alice</text>
<rect class="bx" x="16" y="80" width="64" height="26"/>
<text class="s mono" x="48" y="97.2" text-anchor="middle">Bob</text>
<rect class="bx" x="16" y="106" width="64" height="26"/>
<text class="s mono" x="48" y="123.2" text-anchor="middle">Carol</text>
<rect class="bx" x="80" y="28" width="110" height="26"/>
<text class="s" x="135" y="45.2" text-anchor="middle">department</text>
<rect class="bx" x="80" y="54" width="110" height="26"/>
<text class="s mono" x="135" y="71.2" text-anchor="middle">Engineering</text>
<rect class="bx" x="80" y="80" width="110" height="26"/>
<text class="s mono" x="135" y="97.2" text-anchor="middle">Sales</text>
<rect class="bx" x="80" y="106" width="110" height="26"/>
<text class="s mono" x="135" y="123.2" text-anchor="middle">Engineering</text>
<rect class="bx" x="190" y="28" width="70" height="26"/>
<text class="s" x="225" y="45.2" text-anchor="middle">salary</text>
<rect class="bxa" x="190" y="54" width="70" height="26"/>
<text class="s mono" x="225" y="71.2" text-anchor="middle">95000</text>
<rect class="bxa" x="190" y="80" width="70" height="26"/>
<text class="s mono" x="225" y="97.2" text-anchor="middle">72000</text>
<rect class="bxa" x="190" y="106" width="70" height="26"/>
<text class="s mono" x="225" y="123.2" text-anchor="middle">88000</text>
<text class="s m" x="276" y="60">BlockManager groups</text>
<text class="s m" x="276" y="78">columns by dtype</text>
<rect class="bx" x="16" y="180" width="210" height="70" rx="5"/>
<text class="s" x="121" y="199.2" text-anchor="middle">object block</text>
<text class="s" x="121" y="219.2" text-anchor="middle">name · department</text>
<text class="s" x="121" y="239.2" text-anchor="middle">(pointers to str)</text>
<rect class="bxa" x="260" y="180" width="200" height="70" rx="5"/>
<text class="s" x="360" y="199.2" text-anchor="middle">int64 block</text>
<text class="s" x="360" y="219.2" text-anchor="middle">salary</text>
<text class="s" x="360" y="239.2" text-anchor="middle">one NumPy array</text>
<path class="ln" d="M48,132 V178" marker-end="url(#b0104aa)"/>
<path class="ln" d="M135,132 V178" marker-end="url(#b0104aa)"/>
<path class="la" d="M225,132 L330,178" marker-end="url(#b0104ab)"/>
<text class="s ok" x="16" y="278">df["salary"] * 1.1 → one NumPy pass on the block</text>
</svg>
<figcaption>Columns of the same dtype share one block, so a salary operation is one NumPy call on one array.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="filtered keeps labels 0 and 2 at positions 0 and 1. iloc 1 uses position 1 and gives Carol. loc 2 uses label 2 and gives Carol. loc 1 finds no label 1 and raises KeyError. On df with labels 0, 1, 2, loc 0 to 2 includes 2, iloc 0 to 2 stops before 2."><title>filtered keeps labels 0 and 2 at positions 0 and 1. iloc 1 uses position 1 and gives Carol. loc 2 uses label 2 and gives Carol. loc 1 finds no label 1 and raises KeyError. On df with labels 0, 1, 2, loc 0 to 2 includes 2, iloc 0 to 2 stops before 2.</title><desc>.iloc counts positions, .loc looks up labels; label slices include the end, position slices do not.</desc>
<defs><marker id="b0104ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="16" y="20">filtered = df[salary &gt; 75000]</text>
<rect class="bx" x="16" y="30" width="90" height="26"/>
<text class="s m" x="61" y="47.2" text-anchor="middle">position</text>
<rect class="bx" x="106" y="30" width="80" height="26"/>
<text class="s m" x="146" y="47.2" text-anchor="middle">label</text>
<rect class="bx" x="186" y="30" width="70" height="26"/>
<text class="s m" x="221" y="47.2" text-anchor="middle">name</text>
<rect class="bx" x="16" y="56" width="90" height="26"/>
<text class="s mono" x="61" y="73.2" text-anchor="middle">0</text>
<rect class="bx" x="106" y="56" width="80" height="26"/>
<text class="s mono" x="146" y="73.2" text-anchor="middle">0</text>
<rect class="bx" x="186" y="56" width="70" height="26"/>
<text class="s" x="221" y="73.2" text-anchor="middle">Alice</text>
<rect class="bxa" x="16" y="82" width="90" height="26"/>
<text class="s mono" x="61" y="99.2" text-anchor="middle">1</text>
<rect class="bxa" x="106" y="82" width="80" height="26"/>
<text class="s mono" x="146" y="99.2" text-anchor="middle">2</text>
<rect class="bxo" x="186" y="82" width="70" height="26"/>
<text class="s" x="221" y="99.2" text-anchor="middle">Carol</text>
<rect class="bxa" x="25" y="140" width="72" height="28" rx="5"/>
<text class="s mono" x="61" y="158.2" text-anchor="middle">.iloc[1]</text>
<rect class="bxa" x="110" y="140" width="72" height="28" rx="5"/>
<text class="s mono" x="146" y="158.2" text-anchor="middle">.loc[2]</text>
<rect class="bxw" x="186" y="140" width="72" height="28" rx="5"/>
<text class="s mono" x="222" y="158.2" text-anchor="middle">.loc[1]</text>
<path class="la" d="M61,140 V110" marker-end="url(#b0104ba)"/>
<path class="la" d="M146,140 V110" marker-end="url(#b0104ba)"/>
<text class="s ok" x="61" y="190" text-anchor="middle">Carol</text>
<text class="s ok" x="146" y="190" text-anchor="middle">Carol</text>
<text class="s wa" x="222" y="190" text-anchor="middle">KeyError</text>
<text class="s m" x="16" y="214">iloc: position · loc: label</text>
<line class="gr" x1="272" y1="8" x2="272" y2="218"/>
<text class="s m" x="284" y="20">slices on df (0, 1, 2)</text>
<text class="s mono" x="284" y="64">.loc[0:2]</text>
<rect class="bxo" x="372" y="46" width="28" height="26"/>
<text class="s mono" x="386" y="63.2" text-anchor="middle">0</text>
<rect class="bxo" x="400" y="46" width="28" height="26"/>
<text class="s mono" x="414" y="63.2" text-anchor="middle">1</text>
<rect class="bxo" x="428" y="46" width="28" height="26"/>
<text class="s mono" x="442" y="63.2" text-anchor="middle">2</text>
<text class="s ok" x="284" y="92">end 2 included</text>
<text class="s mono" x="284" y="134">.iloc[0:2]</text>
<rect class="bxo" x="372" y="116" width="28" height="26"/>
<text class="s mono" x="386" y="133.2" text-anchor="middle">0</text>
<rect class="bxo" x="400" y="116" width="28" height="26"/>
<text class="s mono" x="414" y="133.2" text-anchor="middle">1</text>
<rect class="bx" x="428" y="116" width="28" height="26"/>
<text class="s mono" x="442" y="133.2" text-anchor="middle">2</text>
<text class="s m" x="284" y="162">stops before 2</text>
</svg>
<figcaption>.iloc counts positions, .loc looks up labels; label slices include the end, position slices do not.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="s1 has labels A, B, C with 10, 20, 30. s2 has labels B, C, D with 1, 2, 3. Adding lines them up by label: A gives NaN, B gives 21, C gives 32, D gives NaN."><title>s1 has labels A, B, C with 10, 20, 30. s2 has labels B, C, D with 1, 2, 3. Adding lines them up by label: A gives NaN, B gives 21, C gives 32, D gives NaN.</title><desc>Pandas lines values up by label; a label found on one side only becomes NaN, with no error.</desc>
<text class="h" x="16" y="26">s1</text>
<text class="h" x="170" y="26">s2</text>
<text class="h" x="320" y="26">s1 + s2</text>
<rect class="bx" x="16" y="40" width="30" height="30"/>
<text class="mono" x="31" y="59.9" text-anchor="middle">A</text>
<rect class="bx" x="46" y="40" width="60" height="30"/>
<text class="mono" x="76" y="59.9" text-anchor="middle">10</text>
<rect class="bx dash" x="170" y="40" width="90" height="30"/>
<text class="s m" x="215" y="59.2" text-anchor="middle">none</text>
<rect class="bx" x="320" y="40" width="30" height="30"/>
<text class="mono" x="335" y="59.9" text-anchor="middle">A</text>
<rect class="bxw" x="350" y="40" width="80" height="30"/>
<text class="mono wa" x="390" y="59.9" text-anchor="middle">NaN</text>
<rect class="bx" x="16" y="76" width="30" height="30"/>
<text class="mono" x="31" y="95.9" text-anchor="middle">B</text>
<rect class="bx" x="46" y="76" width="60" height="30"/>
<text class="mono" x="76" y="95.9" text-anchor="middle">20</text>
<rect class="bx" x="170" y="76" width="30" height="30"/>
<text class="mono" x="185" y="95.9" text-anchor="middle">B</text>
<rect class="bx" x="200" y="76" width="60" height="30"/>
<text class="mono" x="230" y="95.9" text-anchor="middle">1</text>
<rect class="bx" x="320" y="76" width="30" height="30"/>
<text class="mono" x="335" y="95.9" text-anchor="middle">B</text>
<rect class="bxo" x="350" y="76" width="80" height="30"/>
<text class="mono ok" x="390" y="95.9" text-anchor="middle">21.0</text>
<rect class="bx" x="16" y="112" width="30" height="30"/>
<text class="mono" x="31" y="131.9" text-anchor="middle">C</text>
<rect class="bx" x="46" y="112" width="60" height="30"/>
<text class="mono" x="76" y="131.9" text-anchor="middle">30</text>
<rect class="bx" x="170" y="112" width="30" height="30"/>
<text class="mono" x="185" y="131.9" text-anchor="middle">C</text>
<rect class="bx" x="200" y="112" width="60" height="30"/>
<text class="mono" x="230" y="131.9" text-anchor="middle">2</text>
<rect class="bx" x="320" y="112" width="30" height="30"/>
<text class="mono" x="335" y="131.9" text-anchor="middle">C</text>
<rect class="bxo" x="350" y="112" width="80" height="30"/>
<text class="mono ok" x="390" y="131.9" text-anchor="middle">32.0</text>
<rect class="bx dash" x="16" y="148" width="90" height="30"/>
<text class="s m" x="61" y="167.2" text-anchor="middle">none</text>
<rect class="bx" x="170" y="148" width="30" height="30"/>
<text class="mono" x="185" y="167.9" text-anchor="middle">D</text>
<rect class="bx" x="200" y="148" width="60" height="30"/>
<text class="mono" x="230" y="167.9" text-anchor="middle">3</text>
<rect class="bx" x="320" y="148" width="30" height="30"/>
<text class="mono" x="335" y="167.9" text-anchor="middle">D</text>
<rect class="bxw" x="350" y="148" width="80" height="30"/>
<text class="mono wa" x="390" y="167.9" text-anchor="middle">NaN</text>
<text class="l" x="138" y="115" text-anchor="middle">+</text>
<text class="l" x="290" y="115" text-anchor="middle">=</text>
<text class="s" x="16" y="204">Matched by label, not by position.</text>
<text class="s wa" x="16" y="224">A and D have no partner → NaN, no error.</text>
</svg>
<figcaption>Pandas lines values up by label; a label found on one side only becomes NaN, with no error.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Five rows split by department: Eng gets 95000, 88000 and 102000; Sales gets 72000 and 68000. The mean of each pile is 95000 and 70000, combined into one result with one row per department."><title>Five rows split by department: Eng gets 95000, 88000 and 102000; Sales gets 72000 and 68000. The mean of each pile is 95000 and 70000, combined into one result with one row per department.</title><desc>Split rows into piles by key, take the mean of each pile, then combine the results.</desc>
<defs><marker id="b0104da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0104db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="12" y="22">df</text>
<text class="h" x="184" y="22">split</text>
<text class="h" x="336" y="22">apply + combine</text>
<rect class="bxa" x="12" y="36" width="146" height="26" rx="2"/>
<text class="s mono" x="85" y="53.2" text-anchor="middle">Alice Eng 95000</text>
<rect class="bx" x="12" y="64" width="146" height="26" rx="2"/>
<text class="s mono" x="85" y="81.2" text-anchor="middle">Bob Sales 72000</text>
<rect class="bxa" x="12" y="92" width="146" height="26" rx="2"/>
<text class="s mono" x="85" y="109.2" text-anchor="middle">Carol Eng 88000</text>
<rect class="bx" x="12" y="120" width="146" height="26" rx="2"/>
<text class="s mono" x="85" y="137.2" text-anchor="middle">Dave Sales 68000</text>
<rect class="bxa" x="12" y="148" width="146" height="26" rx="2"/>
<text class="s mono" x="85" y="165.2" text-anchor="middle">Eve Eng 102000</text>
<rect class="bxa" x="184" y="34" width="112" height="86" rx="5"/>
<text class="s mono" x="240" y="54.2" text-anchor="middle">Eng</text>
<text class="s mono" x="240" y="72.2" text-anchor="middle">95000</text>
<text class="s mono" x="240" y="90.2" text-anchor="middle">88000</text>
<text class="s mono" x="240" y="108.2" text-anchor="middle">102000</text>
<rect class="bx" x="184" y="134" width="112" height="62" rx="5"/>
<text class="s mono" x="240" y="151.2" text-anchor="middle">Sales</text>
<text class="s mono" x="240" y="169.2" text-anchor="middle">72000</text>
<text class="s mono" x="240" y="187.2" text-anchor="middle">68000</text>
<path class="la" d="M158,49 L182,52" marker-end="url(#b0104da)"/>
<path class="ln" d="M158,77 L182,152" marker-end="url(#b0104db)"/>
<path class="la" d="M158,105 L182,77" marker-end="url(#b0104da)"/>
<path class="ln" d="M158,133 L182,178" marker-end="url(#b0104db)"/>
<path class="la" d="M158,161 L182,102" marker-end="url(#b0104da)"/>
<rect class="bx" x="340" y="60" width="52" height="32"/>
<text class="s mono" x="366" y="80.2" text-anchor="middle">Eng</text>
<rect class="bxo" x="392" y="60" width="76" height="32"/>
<text class="s mono" x="430" y="80.2" text-anchor="middle">95000.0</text>
<rect class="bx" x="340" y="132" width="52" height="32"/>
<text class="s mono" x="366" y="152.2" text-anchor="middle">Sales</text>
<rect class="bxo" x="392" y="132" width="76" height="32"/>
<text class="s mono" x="430" y="152.2" text-anchor="middle">70000.0</text>
<path class="la" d="M296,77 H338" marker-end="url(#b0104da)"/>
<path class="ln" d="M296,148 H338" marker-end="url(#b0104db)"/>
<text class="s m" x="317" y="70" text-anchor="middle">mean</text>
<text class="s m" x="317" y="141" text-anchor="middle">mean</text>
<text class="s m" x="12" y="228">groupby maps each key to the rows that have it</text>
</svg>
<figcaption>Split rows into piles by key, take the mean of each pile, then combine the results.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="Left: agg turns 5 rows into 2, one per department, 95000 and 70000. Right: transform keeps 5 rows and puts the group mean on each row: 95000, 70000, 95000, 70000, 95000."><title>Left: agg turns 5 rows into 2, one per department, 95000 and 70000. Right: transform keeps 5 rows and puts the group mean on each row: 95000, 70000, 95000, 70000, 95000.</title><desc>agg returns one row per group; transform returns the group value on every original row.</desc>
<defs><marker id="b0104ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0104eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">agg: 5 → 2 rows</text>
<text class="h" x="256" y="22">transform: 5 → 5</text>
<rect class="bxa" x="16" y="36" width="64" height="24" rx="2"/>
<text class="s mono" x="48" y="52.2" text-anchor="middle">Eng</text>
<path class="la" d="M80,48 L126,70" marker-end="url(#b0104ea)"/>
<rect class="bxa" x="256" y="36" width="64" height="24" rx="2"/>
<text class="s mono" x="288" y="52.2" text-anchor="middle">Eng</text>
<path class="la" d="M320,48 H360" marker-end="url(#b0104ea)"/>
<rect class="bxo" x="362" y="36" width="96" height="24" rx="2"/>
<text class="s mono" x="410" y="52.2" text-anchor="middle">95000.0</text>
<rect class="bx" x="16" y="64" width="64" height="24" rx="2"/>
<text class="s mono" x="48" y="80.2" text-anchor="middle">Sales</text>
<path class="ln" d="M80,76 L126,138" marker-end="url(#b0104eb)"/>
<rect class="bx" x="256" y="64" width="64" height="24" rx="2"/>
<text class="s mono" x="288" y="80.2" text-anchor="middle">Sales</text>
<path class="ln" d="M320,76 H360" marker-end="url(#b0104eb)"/>
<rect class="bxo" x="362" y="64" width="96" height="24" rx="2"/>
<text class="s mono" x="410" y="80.2" text-anchor="middle">70000.0</text>
<rect class="bxa" x="16" y="92" width="64" height="24" rx="2"/>
<text class="s mono" x="48" y="108.2" text-anchor="middle">Eng</text>
<path class="la" d="M80,104 L126,70" marker-end="url(#b0104ea)"/>
<rect class="bxa" x="256" y="92" width="64" height="24" rx="2"/>
<text class="s mono" x="288" y="108.2" text-anchor="middle">Eng</text>
<path class="la" d="M320,104 H360" marker-end="url(#b0104ea)"/>
<rect class="bxo" x="362" y="92" width="96" height="24" rx="2"/>
<text class="s mono" x="410" y="108.2" text-anchor="middle">95000.0</text>
<rect class="bx" x="16" y="120" width="64" height="24" rx="2"/>
<text class="s mono" x="48" y="136.2" text-anchor="middle">Sales</text>
<path class="ln" d="M80,132 L126,138" marker-end="url(#b0104eb)"/>
<rect class="bx" x="256" y="120" width="64" height="24" rx="2"/>
<text class="s mono" x="288" y="136.2" text-anchor="middle">Sales</text>
<path class="ln" d="M320,132 H360" marker-end="url(#b0104eb)"/>
<rect class="bxo" x="362" y="120" width="96" height="24" rx="2"/>
<text class="s mono" x="410" y="136.2" text-anchor="middle">70000.0</text>
<rect class="bxa" x="16" y="148" width="64" height="24" rx="2"/>
<text class="s mono" x="48" y="164.2" text-anchor="middle">Eng</text>
<path class="la" d="M80,160 L126,70" marker-end="url(#b0104ea)"/>
<rect class="bxa" x="256" y="148" width="64" height="24" rx="2"/>
<text class="s mono" x="288" y="164.2" text-anchor="middle">Eng</text>
<path class="la" d="M320,160 H360" marker-end="url(#b0104ea)"/>
<rect class="bxo" x="362" y="148" width="96" height="24" rx="2"/>
<text class="s mono" x="410" y="164.2" text-anchor="middle">95000.0</text>
<rect class="bxo" x="128" y="56" width="96" height="28" rx="2"/>
<text class="s mono" x="176" y="74.2" text-anchor="middle">Eng 95000</text>
<rect class="bxo" x="128" y="124" width="96" height="28" rx="2"/>
<text class="s mono" x="176" y="142.2" text-anchor="middle">Sales 70000</text>
<line class="gr" x1="240" y1="8" x2="240" y2="214"/>
<text class="s m" x="16" y="194">a summary table</text>
<text class="s ok" x="256" y="194">dept_avg on every row</text>
<text class="s m" x="256" y="212">→ row vs its group</text>
</svg>
<figcaption>agg returns one row per group; transform returns the group value on every original row.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 228" role="img" aria-label="Three left rows with key Eng and four right rows with key Eng pair up every way: 3 times 4 gives 12 result rows for that key."><title>Three left rows with key Eng and four right rows with key Eng pair up every way: 3 times 4 gives 12 result rows for that key.</title><desc>Every left Eng row meets every right Eng row: 3 × 4 = 12 rows from one key.</desc>
<text class="s m" x="16" y="20">left Eng rows × right Eng rows</text>
<rect class="bxa" x="120" y="30" width="56" height="28" rx="5"/>
<text class="s mono" x="148" y="48.2" text-anchor="middle">R1</text>
<rect class="bxa" x="180" y="30" width="56" height="28" rx="5"/>
<text class="s mono" x="208" y="48.2" text-anchor="middle">R2</text>
<rect class="bxa" x="240" y="30" width="56" height="28" rx="5"/>
<text class="s mono" x="268" y="48.2" text-anchor="middle">R3</text>
<rect class="bxa" x="300" y="30" width="56" height="28" rx="5"/>
<text class="s mono" x="328" y="48.2" text-anchor="middle">R4</text>
<rect class="bxa" x="16" y="66" width="90" height="32" rx="5"/>
<text class="s mono" x="61" y="86.2" text-anchor="middle">L1 Eng</text>
<rect class="bxw" x="120" y="66" width="56" height="32"/>
<text class="s mono" x="148" y="86.2" text-anchor="middle">L1·R1</text>
<rect class="bxw" x="180" y="66" width="56" height="32"/>
<text class="s mono" x="208" y="86.2" text-anchor="middle">L1·R2</text>
<rect class="bxw" x="240" y="66" width="56" height="32"/>
<text class="s mono" x="268" y="86.2" text-anchor="middle">L1·R3</text>
<rect class="bxw" x="300" y="66" width="56" height="32"/>
<text class="s mono" x="328" y="86.2" text-anchor="middle">L1·R4</text>
<rect class="bxa" x="16" y="102" width="90" height="32" rx="5"/>
<text class="s mono" x="61" y="122.2" text-anchor="middle">L2 Eng</text>
<rect class="bxw" x="120" y="102" width="56" height="32"/>
<text class="s mono" x="148" y="122.2" text-anchor="middle">L2·R1</text>
<rect class="bxw" x="180" y="102" width="56" height="32"/>
<text class="s mono" x="208" y="122.2" text-anchor="middle">L2·R2</text>
<rect class="bxw" x="240" y="102" width="56" height="32"/>
<text class="s mono" x="268" y="122.2" text-anchor="middle">L2·R3</text>
<rect class="bxw" x="300" y="102" width="56" height="32"/>
<text class="s mono" x="328" y="122.2" text-anchor="middle">L2·R4</text>
<rect class="bxa" x="16" y="138" width="90" height="32" rx="5"/>
<text class="s mono" x="61" y="158.2" text-anchor="middle">L3 Eng</text>
<rect class="bxw" x="120" y="138" width="56" height="32"/>
<text class="s mono" x="148" y="158.2" text-anchor="middle">L3·R1</text>
<rect class="bxw" x="180" y="138" width="56" height="32"/>
<text class="s mono" x="208" y="158.2" text-anchor="middle">L3·R2</text>
<rect class="bxw" x="240" y="138" width="56" height="32"/>
<text class="s mono" x="268" y="158.2" text-anchor="middle">L3·R3</text>
<rect class="bxw" x="300" y="138" width="56" height="32"/>
<text class="s mono" x="328" y="158.2" text-anchor="middle">L3·R4</text>
<text class="l" x="376" y="112">3 × 4</text>
<text class="s wa" x="376" y="134">= 12 rows</text>
<text class="s ok" x="16" y="196">validate='many_to_one' → MergeError</text>
<text class="s ok" x="16" y="216">if the right side repeats a key</text>
</svg>
<figcaption>Every left Eng row meets every right Eng row: 3 × 4 = 12 rows from one key.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: an object column keeps one pointer per row to a separate Python string, with many duplicates. Right: a category column keeps small integer codes and one table of the 3 unique strings. On 1 million rows, about 60 MB as object against about 2 MB as category."><title>Left: an object column keeps one pointer per row to a separate Python string, with many duplicates. Right: a category column keeps small integer codes and one table of the 3 unique strings. On 1 million rows, about 60 MB as object against about 2 MB as category.</title><desc>category stores each unique string once plus one small code per row.</desc>
<defs><marker id="b0104ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0104gb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">object: one str per row</text>
<rect class="bx" x="16" y="32" width="36" height="22"/>
<text class="s m" x="34" y="47.2" text-anchor="middle">ptr</text>
<path class="ln" d="M52,43 H78" marker-end="url(#b0104ga)"/>
<rect class="bxw" x="80" y="32" width="96" height="22" rx="2"/>
<text class="s mono" x="128" y="47.2" text-anchor="middle">Eng</text>
<rect class="bxa" x="248" y="32" width="36" height="22"/>
<text class="s mono" x="266" y="47.2" text-anchor="middle">0</text>
<rect class="bx" x="16" y="58" width="36" height="22"/>
<text class="s m" x="34" y="73.2" text-anchor="middle">ptr</text>
<path class="ln" d="M52,69 H78" marker-end="url(#b0104ga)"/>
<rect class="bxw" x="80" y="58" width="96" height="22" rx="2"/>
<text class="s mono" x="128" y="73.2" text-anchor="middle">Sales</text>
<rect class="bxa" x="248" y="58" width="36" height="22"/>
<text class="s mono" x="266" y="73.2" text-anchor="middle">1</text>
<rect class="bx" x="16" y="84" width="36" height="22"/>
<text class="s m" x="34" y="99.2" text-anchor="middle">ptr</text>
<path class="ln" d="M52,95 H78" marker-end="url(#b0104ga)"/>
<rect class="bxw" x="80" y="84" width="96" height="22" rx="2"/>
<text class="s mono" x="128" y="99.2" text-anchor="middle">Eng</text>
<rect class="bxa" x="248" y="84" width="36" height="22"/>
<text class="s mono" x="266" y="99.2" text-anchor="middle">0</text>
<rect class="bx" x="16" y="110" width="36" height="22"/>
<text class="s m" x="34" y="125.2" text-anchor="middle">ptr</text>
<path class="ln" d="M52,121 H78" marker-end="url(#b0104ga)"/>
<rect class="bxw" x="80" y="110" width="96" height="22" rx="2"/>
<text class="s mono" x="128" y="125.2" text-anchor="middle">Marketing</text>
<rect class="bxa" x="248" y="110" width="36" height="22"/>
<text class="s mono" x="266" y="125.2" text-anchor="middle">2</text>
<rect class="bx" x="16" y="136" width="36" height="22"/>
<text class="s m" x="34" y="151.2" text-anchor="middle">ptr</text>
<path class="ln" d="M52,147 H78" marker-end="url(#b0104ga)"/>
<rect class="bxw" x="80" y="136" width="96" height="22" rx="2"/>
<text class="s mono" x="128" y="151.2" text-anchor="middle">Eng</text>
<rect class="bxa" x="248" y="136" width="36" height="22"/>
<text class="s mono" x="266" y="151.2" text-anchor="middle">0</text>
<rect class="bx" x="16" y="162" width="36" height="22"/>
<text class="s m" x="34" y="177.2" text-anchor="middle">ptr</text>
<path class="ln" d="M52,173 H78" marker-end="url(#b0104ga)"/>
<rect class="bxw" x="80" y="162" width="96" height="22" rx="2"/>
<text class="s mono" x="128" y="177.2" text-anchor="middle">Sales</text>
<rect class="bxa" x="248" y="162" width="36" height="22"/>
<text class="s mono" x="266" y="177.2" text-anchor="middle">1</text>
<line class="gr" x1="230" y1="8" x2="230" y2="206"/>
<text class="h" x="244" y="20">category: codes + table</text>
<rect class="bxo" x="330" y="46" width="130" height="26" rx="2"/>
<text class="s mono" x="395" y="63.2" text-anchor="middle">0 → Eng</text>
<rect class="bxo" x="330" y="76" width="130" height="26" rx="2"/>
<text class="s mono" x="395" y="93.2" text-anchor="middle">1 → Sales</text>
<rect class="bxo" x="330" y="106" width="130" height="26" rx="2"/>
<text class="s mono" x="395" y="123.2" text-anchor="middle">2 → Marketing</text>
<path class="la" d="M284,43 H328" marker-end="url(#b0104gb)"/>
<text class="s wa" x="16" y="204">full Python str objects</text>
<text class="s ok" x="248" y="204">int8 codes · 3 strings once</text>
<text class="s m" x="16" y="232">1M rows</text>
<text class="s" x="16" y="256">object</text>
<rect class="bxw" x="100" y="243" width="340" height="18"/>
<text class="s wa" x="270" y="256.2" text-anchor="middle">~60 MB</text>
<text class="s" x="16" y="282">category</text>
<rect class="bxo" x="100" y="269" width="11" height="18"/>
<text class="s ok" x="118" y="282">~2 MB</text>
</svg>
<figcaption>category stores each unique string once plus one small code per row.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Top: after df2 equals df1, both names point to the same data block and nothing is copied. Bottom: after a write to df2, df2 gets its own private copy of the changed data and df1 keeps the original."><title>Top: after df2 equals df1, both names point to the same data block and nothing is copied. Bottom: after a write to df2, df2 gets its own private copy of the changed data and df1 keeps the original.</title><desc>With Copy-on-Write, sharing is free; the first write makes a private copy for the object that changed.</desc>
<defs><marker id="b0104ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0104hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">df2 = df1</text>
<rect class="bx" x="16" y="36" width="70" height="30" rx="5"/>
<text class="mono" x="51" y="55.9" text-anchor="middle">df1</text>
<rect class="bx" x="16" y="84" width="70" height="30" rx="5"/>
<text class="mono" x="51" y="103.9" text-anchor="middle">df2</text>
<rect class="bxa" x="180" y="50" width="150" height="46" rx="5"/>
<text class="s" x="255" y="77.2" text-anchor="middle">salary data</text>
<path class="la" d="M86,51 L178,66" marker-end="url(#b0104ha)"/>
<path class="la" d="M86,99 L178,82" marker-end="url(#b0104ha)"/>
<text class="s ok" x="346" y="70">shared,</text>
<text class="s ok" x="346" y="88">no copy yet</text>
<line class="gr" x1="16" y1="136" x2="464" y2="136"/>
<text class="h" x="16" y="162">after df2 changes a value</text>
<rect class="bx" x="16" y="178" width="70" height="30" rx="5"/>
<text class="mono" x="51" y="197.9" text-anchor="middle">df1</text>
<rect class="bx" x="16" y="234" width="70" height="30" rx="5"/>
<text class="mono" x="51" y="253.9" text-anchor="middle">df2</text>
<rect class="bxa" x="180" y="174" width="150" height="40" rx="5"/>
<text class="s" x="255" y="198.2" text-anchor="middle">salary data</text>
<rect class="bxo" x="180" y="230" width="150" height="40" rx="5"/>
<text class="s" x="255" y="254.2" text-anchor="middle">private copy</text>
<path class="la" d="M86,193 H178" marker-end="url(#b0104ha)"/>
<path class="lo" d="M86,249 H178" marker-end="url(#b0104hb)"/>
<text class="s" x="346" y="198">df1 unchanged</text>
<text class="s ok" x="346" y="254">copy made at</text>
<text class="s ok" x="346" y="272">the first write</text>
</svg>
<figcaption>With Copy-on-Write, sharing is free; the first write makes a private copy for the object that changed.</figcaption>
</figure>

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
