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

### Source 3: https://pandas.pydata.org/docs/user_guide/categorical.html
**URL:** https://pandas.pydata.org/docs/user_guide/categorical.html
- "A categorical variable takes on a limited, and usually fixed, number of possible values (categories; levels in R)."
- "Use as categorical if a string variable consists of only a few different values. Converting such a string variable to a categorical variable will save some memory."
- "The lexical order of a variable is not the same as the logical order ('one', 'two', 'three'). By converting to a categorical and specifying an order on the categories, sorting and min/max will use the logical order instead of the lexical order."
- "As a signal to other Python libraries that this column should be treated as a categorical variable."
- `c1.codes` → array with dtype int8 for 2 categories ("b" coded to 0) — codes are 8-bit when categories fit.
- "Note: New categorical data are not automatically ordered. You must explicitly pass ordered=True."

## The single fact
**Codes point at unique values: two unique strings x1000 = 22000 bytes object / 2023 bytes category; 2000 unique "foo%04d" = 30000 / 34250. Low cardinality wins, high cardinality loses.**

## Source list
1. `categorical.md` — the two numeric byte-count examples, memory proportional to categories + length
2. `gotchas.md` — info(memory_usage="deep"), memory_usage(), the + symbol, object-cell cost of lists
3. `cat-struct.md` — codes/categories structure, int8 codes, logical order, signal-to-other-libraries
