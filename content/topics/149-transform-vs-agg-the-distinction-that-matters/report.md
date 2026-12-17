# 149 — transform vs agg — The Distinction That Matters

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
The distinction lives in the output structure: aggregation reduces the dimension of the grouped object — one scalar per group, group keys become the new index (or stay as a column with `as_index=False`). Transformation keeps the result indexed the same as the input — each row gets the group value broadcast back to it, so `cumsum`, `diff`, `rank`, and `shift` all stay row-shaped, and `as_index`/`sort` have no effect. The soft spot: `transform()` also accepts agg method names and broadcasts their reductions across the group — the same computation as an agg, delivered on the same index, which is why the API is subtle.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/groupby.html — transformation (same-indexed result)
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html
- "A transformation is a GroupBy operation whose result is indexed the same as the one being grouped. Common examples include `cumsum()` and `diff()`."
- "Unlike aggregations, the groupings that are used to split the original object are not included in the result."
- "Note: Since transformations do not include the groupings that are used to split the result, the arguments `as_index` and `sort` in `DataFrame.groupby()` and `Series.groupby()` have no effect."
- Built-in transformations: bfill, cumcount, cummax, cummin, cumprod, cumsum, diff, ffill, pct_change, rank, shift.
- "A common use of a transformation is to add the result back into the original DataFrame: `result['cumsum'] = grouped.cumsum()`."

### Source 2: https://pandas.pydata.org/docs/user_guide/groupby.html — the transform() method
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html
- "Similar to the aggregation method, the `transform()` method can accept string aliases to the built-in transformation methods. It can *also* accept string aliases to the built-in aggregation methods. When an aggregation method is provided, the result will be broadcast across the group."
- "`grouped.transform('sum')`" on speeds gives each row the class sum (413.0, 138.2) instead of the reduced group total.
- "In addition, passing any built-in aggregation method as a string to `transform()`... will broadcast the result across the group, producing a transformed result."
- "If the aggregation method has an efficient implementation, this will be performant as well."

### Source 3: https://pandas.pydata.org/docs/user_guide/groupby.html — aggregation (group-level reduction)
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html
- "An aggregation is a GroupBy operation that reduces the dimension of the grouping object. The result of an aggregation is, or at least is treated as, a scalar value for each column in a group."
- "In the result, the keys of the groups appear in the index by default. They can be instead included in the columns by passing `as_index=False`."
- "`df.groupby(['A','B'])` → `grouped.agg('sum')` produces the group names as the new index, MultiIndex by default for multiple keys."
- "`df.groupby("A", as_index=False)[["C", "D"]].agg("sum")` — passing `as_index=False` will return the groups as named columns."
- "Aggregation functions will not return the groups that you are aggregating over as named columns when `as_index=True`, the default."

## The single fact
**agg reduces to one scalar per group (keys on the index); transform keeps the same index and broadcasts group values back; transform() also carries agg names and broadcasts them.**

## Source list
1. `pandas-groupby-transform.md` — transformation section (same-indexed result)
2. `pandas-groupby-transform-method.md` — the transform() method (broadcasting)
3. `pandas-groupby-aggregate.md` — aggregation section (group-level reduction)
