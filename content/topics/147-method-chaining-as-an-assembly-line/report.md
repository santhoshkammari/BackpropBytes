# 147 — Method Chaining as an Assembly Line

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Method chaining: every pandas method returns the object, so steps compose into a line. `pipe` injects your own Python functions into that same line by feeding the DataFrame as the first positional argument, which keeps the code reading top-to-bottom as steps rather than nested calls. GroupBy operations chain too — `.groupby` + `.pipe` + named aggregation — and the doc strongly prefers built-in GroupBy operations over UDF `apply` for speed.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/basics.html — Essential basic functionality
**URL:** https://pandas.pydata.org/docs/user_guide/basics.html
- "pandas encourages the second style, which is known as method chaining. `pipe` makes it easy to use your own or another library's functions in method chains, alongside pandas' methods."
- "`df_p.pipe(extract_city_name).pipe(add_country_name, country_name='US')`" is equivalent to the nested call but reads as a sequence of steps.
- "The function you pass to `DataFrame.pipe()` can use vectorized operations, row-wise UDFs, or any other logic; `DataFrame.pipe()` is agnostic."
- ".pipe will route the `DataFrame` to the argument specified in the tuple" — the swath where data is the second argument, e.g. `(sm.ols, 'data')`.

### Source 2: https://pandas.pydata.org/docs/user_guide/user_defined_functions.html — User-Defined Functions (UDFs)
**URL:** https://pandas.pydata.org/docs/user_guide/user_defined_functions.html
- "`DataFrame.pipe()` doesn't improve performance directly, but it enables cleaner method chaining by passing the entire object into a function."
- "The main advantage of using `pipe` is readability. It allows method chaining and clearer code when calling multiple functions."
- Example: "df = (df.query("one > 0").pipe(add_ratio_column).dropna())".

### Source 3: https://pandas.pydata.org/docs/user_guide/groupby.html — Group by: split-apply-combine
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html
- "An operation that is split into multiple steps using built-in GroupBy operations will be more efficient than using the `apply` method with a user-defined Python function."
- "functions that take `GroupBy` objects can be chained together using a `pipe` method to allow for a cleaner, more readable syntax. Combining `.groupby` and `.pipe` is often useful when you need to reuse GroupBy objects."
- Chained named aggregation: "(grouped['C'].agg([('foo', 'sum'), ('bar', 'mean'), ('baz', 'std')]))".

## The single fact
**Chaining = every method returns the object; `pipe` makes your functions join the same line; built-ins stay ahead of `apply` for speed.**

## Source list
1. `pandas-basics-chain.md` — method chaining + pipe
2. `pandas-udf-pipe.md` — pipe for chained UDFs
3. `pandas-groupby-chain.md` — GroupBy + pipe chaining and named aggregation
