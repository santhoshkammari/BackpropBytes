# 148 — GroupBy — Split, Apply, Combine from Scratch

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
GroupBy from scratch: the three steps — Splitting the data into groups based on some criteria; Applying a function to each group independently; Combining the results into a data structure. The four flavors of the apply step: aggregation (one summary statistic per group), transformation (same-indexed group-specific result), filtration (drop some groups), and the catch-all `apply`. A GroupBy object is created as syntactic sugar (`df.groupby('A')` is just `df.groupby(df['A'])`), it always operates along axis 0, and the crucial from-scratch safety rule: your UDF must be pure or copy first, because pandas is iterating the group chunk you receive.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/groupby.html — Group by: split-apply-combine (definitions)
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html
- "By 'group by' we are referring to a process involving one or more of the following steps: Splitting the data into groups based on some criteria; Applying a function to each group independently; Combining the results into a data structure."
- "In the apply step, we might wish to do one of the following: **Aggregation**: compute a summary statistic (or statistics) for each group. **Transformation**: perform some group-specific computations and return a like-indexed object. **Filtration**: discard some groups, according to a group-wise computation that evaluates to True or False."
- "It is possible that a given operation does not fall into one of these categories... it may be possible to compute the operation using GroupBy's `apply` method."
- "The name GroupBy should be quite familiar to those who have used a SQL-based tool (or `itertools`)... SELECT Column1, Column2, mean(Column3), sum(Column4) FROM SomeTable GROUP BY Column1, Column2."

### Source 2: https://pandas.pydata.org/docs/user_guide/groupby.html — built-in aggregation methods and the agg API
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html
- "An aggregation is a GroupBy operation that reduces the dimension of the grouping object. The result of an aggregation is, or at least is treated as, a scalar value for each column in a group."
- "In the result, the keys of the groups appear in the index by default. They can be instead included in the columns by passing `as_index=False`."
- Table of built-ins: `any`, `count`, `first`, `idxmin`, `last`, `max`, `mean`, `median`, `min`, `nunique`, `prod`, `quantile`, `sem`, `size`, `skew`, `std`, `sum`, `var`.
- Named aggregation: "The keywords are the output column names. The values are tuples whose first element is the column to select and the second element is the aggregation to apply to that column."
- "`grouped.agg({'C': 'sum', 'D': lambda x: np.std(x, ddof=1)})` — specifying a different aggregation per column."
- "`grouped['C'].agg(['sum', 'mean', 'std'])` — applying multiple functions at once, outputting a DataFrame."

### Source 3: https://pandas.pydata.org/docs/user_guide/gotchas.html — Mutating with User Defined Function (UDF) methods
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "This section applies to pandas methods that take a UDF. In particular, the methods `DataFrame.apply()`, `DataFrame.aggregate()`, `DataFrame.transform()`, and `DataFrame.filter()`."
- "One probably would have expected that the result would be `[1, 3, 5]`" for a mutation-in-iteration example. "When using a pandas method that takes a UDF, internally pandas is often iterating over the DataFrame or other pandas object. Therefore, if the UDF mutates (changes) the DataFrame, unexpected behavior can arise."
- "To resolve this issue, one can make a copy so that the mutation does not apply to the container being iterated over."

## The single fact
**GroupBy is three steps (split, apply, combine) with four apply flavors (aggregate/transform/filter/apply); your UDF must not mutate the chunk it receives.**

## Source list
1. `pandas-groupby-split-apply.md` — split-apply-combine definition and taxonomy
2. `pandas-groupby-agg.md` — built-in aggregation methods and the agg API
3. `pandas-gotchas-udf.md` — mutating with UDF methods
