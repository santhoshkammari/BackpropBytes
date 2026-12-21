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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Five rows with key A equal to foo, bar, foo, bar, foo and C equal to 1 to 5. Split makes a foo group with 1, 3, 5 and a bar group with 2, 4. Apply sum gives 9 and 6. Combine builds a table indexed by A: bar 6, foo 9."><title>Five rows with key A equal to foo, bar, foo, bar, foo and C equal to 1 to 5. Split makes a foo group with 1, 3, 5 and a bar group with 2, 4. Apply sum gives 9 and 6. Combine builds a table indexed by A: bar 6, foo 9.</title><desc>Rows are split by key, each group is summed on its own, and the results are glued into one table keyed by group.</desc>
<defs><marker id="d147an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="60" y="24" text-anchor="middle">input</text>
<text class="h" x="190" y="24" text-anchor="middle">split</text>
<text class="h" x="300" y="24" text-anchor="middle">apply sum</text>
<text class="h" x="418" y="24" text-anchor="middle">combine</text>
<rect class="bxa" x="20" y="40" width="48" height="24"/>
<text class="s ac" x="44" y="56.32" text-anchor="middle">A</text>
<rect class="bxa" x="68" y="40" width="36" height="24"/>
<text class="s ac" x="86" y="56.32" text-anchor="middle">C</text>
<rect class="bxa" x="20" y="64" width="48" height="26"/>
<text class="s mono" x="44" y="81.32" text-anchor="middle">foo</text>
<rect class="bxa" x="68" y="64" width="36" height="26"/>
<text class="s mono" x="86" y="81.32" text-anchor="middle">1</text>
<rect class="bx" x="20" y="90" width="48" height="26"/>
<text class="s mono" x="44" y="107.32" text-anchor="middle">bar</text>
<rect class="bx" x="68" y="90" width="36" height="26"/>
<text class="s mono" x="86" y="107.32" text-anchor="middle">2</text>
<rect class="bxa" x="20" y="116" width="48" height="26"/>
<text class="s mono" x="44" y="133.32" text-anchor="middle">foo</text>
<rect class="bxa" x="68" y="116" width="36" height="26"/>
<text class="s mono" x="86" y="133.32" text-anchor="middle">3</text>
<rect class="bx" x="20" y="142" width="48" height="26"/>
<text class="s mono" x="44" y="159.32" text-anchor="middle">bar</text>
<rect class="bx" x="68" y="142" width="36" height="26"/>
<text class="s mono" x="86" y="159.32" text-anchor="middle">4</text>
<rect class="bxa" x="20" y="168" width="48" height="26"/>
<text class="s mono" x="44" y="185.32" text-anchor="middle">foo</text>
<rect class="bxa" x="68" y="168" width="36" height="26"/>
<text class="s mono" x="86" y="185.32" text-anchor="middle">5</text>
<rect class="bxa" x="150" y="44" width="48" height="26"/>
<text class="s mono" x="174" y="61.32" text-anchor="middle">foo</text>
<rect class="bxa" x="198" y="44" width="36" height="26"/>
<text class="s mono" x="216" y="61.32" text-anchor="middle">1</text>
<path class="la" d="M106,77 C126,77 128,57 148,57"/>
<rect class="bx" x="150" y="146" width="48" height="26"/>
<text class="s mono" x="174" y="163.32" text-anchor="middle">bar</text>
<rect class="bx" x="198" y="146" width="36" height="26"/>
<text class="s mono" x="216" y="163.32" text-anchor="middle">2</text>
<path class="ln" d="M106,103 C126,103 128,159 148,159"/>
<rect class="bxa" x="150" y="70" width="48" height="26"/>
<text class="s mono" x="174" y="87.32" text-anchor="middle">foo</text>
<rect class="bxa" x="198" y="70" width="36" height="26"/>
<text class="s mono" x="216" y="87.32" text-anchor="middle">3</text>
<path class="la" d="M106,129 C126,129 128,83 148,83"/>
<rect class="bx" x="150" y="172" width="48" height="26"/>
<text class="s mono" x="174" y="189.32" text-anchor="middle">bar</text>
<rect class="bx" x="198" y="172" width="36" height="26"/>
<text class="s mono" x="216" y="189.32" text-anchor="middle">4</text>
<path class="ln" d="M106,155 C126,155 128,185 148,185"/>
<rect class="bxa" x="150" y="96" width="48" height="26"/>
<text class="s mono" x="174" y="113.32" text-anchor="middle">foo</text>
<rect class="bxa" x="198" y="96" width="36" height="26"/>
<text class="s mono" x="216" y="113.32" text-anchor="middle">5</text>
<path class="la" d="M106,181 C126,181 128,109 148,109"/>
<path class="ln" d="M238,83 H262" marker-end="url(#d147an)"/>
<rect class="bxa" x="264" y="68" width="72" height="30" rx="4"/>
<text class="s mono" x="300" y="87.32" text-anchor="middle">1+3+5=9</text>
<path class="ln" d="M238,172 H262" marker-end="url(#d147an)"/>
<rect class="bx" x="264" y="157" width="72" height="30" rx="4"/>
<text class="s mono" x="300" y="176.32" text-anchor="middle">2+4=6</text>
<rect class="bxa" x="380" y="92" width="40" height="24"/>
<text class="s ac" x="400" y="108.32" text-anchor="middle">A</text>
<rect class="bxa" x="420" y="92" width="40" height="24"/>
<text class="s ac" x="440" y="108.32" text-anchor="middle">C</text>
<rect class="bxo" x="380" y="116" width="40" height="26"/>
<text class="s mono" x="400" y="133.32" text-anchor="middle">bar</text>
<rect class="bxo" x="420" y="116" width="40" height="26"/>
<text class="s mono" x="440" y="133.32" text-anchor="middle">6</text>
<rect class="bxo" x="380" y="142" width="40" height="26"/>
<text class="s mono" x="400" y="159.32" text-anchor="middle">foo</text>
<rect class="bxo" x="420" y="142" width="40" height="26"/>
<text class="s mono" x="440" y="159.32" text-anchor="middle">9</text>
<path class="ln" d="M338,83 C356,83 356,155 376,155" marker-end="url(#d147an)"/>
<path class="ln" d="M338,172 C356,172 356,129 376,129" marker-end="url(#d147an)"/>
<text class="s m" x="420" y="186" text-anchor="middle">keys → index</text>
<text class="s mono" x="240" y="236" text-anchor="middle">df.groupby('A')['C'].sum()</text>
</svg>
<figcaption>Rows are split by key, each group is summed on its own, and the results are glued into one table keyed by group.</figcaption>
</figure>

- "In the apply step, we might wish to do one of the following: **Aggregation**: compute a summary statistic (or statistics) for each group. **Transformation**: perform some group-specific computations and return a like-indexed object. **Filtration**: discard some groups, according to a group-wise computation that evaluates to True or False."
- "It is possible that a given operation does not fall into one of these categories... it may be possible to compute the operation using GroupBy's `apply` method."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The same five rows go through four apply flavors. Aggregation sum returns 2 rows, one per group: bar 6, foo 9. Transform sum returns 5 rows with the original index 0 to 4: 9, 6, 9, 6, 9. Filter with group sum above 7 keeps rows 0, 2, 4 of group foo unchanged. apply returns any shape."><title>The same five rows go through four apply flavors. Aggregation sum returns 2 rows, one per group: bar 6, foo 9. Transform sum returns 5 rows with the original index 0 to 4: 9, 6, 9, 6, 9. Filter with group sum above 7 keeps rows 0, 2, 4 of group foo unchanged. apply returns any shape.</title><desc>Aggregation shrinks to one row per group, transform keeps every row, filter drops whole groups, apply can return any shape.</desc>
<text class="h" x="20" y="22">Same groups, four result shapes</text>
<text class="s m" x="20" y="42">input: A = foo,bar,foo,bar,foo   C = 1..5</text>
<text class="h" x="68" y="72" text-anchor="middle">agg</text>
<text class="s mono m" x="68" y="90" text-anchor="middle">'sum'</text>
<rect class="bx" x="28" y="102" width="40" height="22"/>
<text class="s m" x="48" y="117.32" text-anchor="middle">idx</text>
<rect class="bx" x="68" y="102" width="40" height="22"/>
<text class="s m" x="88" y="117.32" text-anchor="middle">C</text>
<rect class="bxo" x="28" y="124" width="40" height="24"/>
<text class="s mono" x="48" y="140.32" text-anchor="middle">bar</text>
<rect class="bxo" x="68" y="124" width="40" height="24"/>
<text class="s mono" x="88" y="140.32" text-anchor="middle">6</text>
<rect class="bxo" x="28" y="148" width="40" height="24"/>
<text class="s mono" x="48" y="164.32" text-anchor="middle">foo</text>
<rect class="bxo" x="68" y="148" width="40" height="24"/>
<text class="s mono" x="88" y="164.32" text-anchor="middle">9</text>
<text class="s ok" x="68" y="272" text-anchor="middle">2 rows</text>
<text class="h" x="183" y="72" text-anchor="middle">transform</text>
<text class="s mono m" x="183" y="90" text-anchor="middle">'sum'</text>
<rect class="bx" x="143" y="102" width="40" height="22"/>
<text class="s m" x="163" y="117.32" text-anchor="middle">idx</text>
<rect class="bx" x="183" y="102" width="40" height="22"/>
<text class="s m" x="203" y="117.32" text-anchor="middle">C</text>
<rect class="bxa" x="143" y="124" width="40" height="24"/>
<text class="s mono" x="163" y="140.32" text-anchor="middle">0</text>
<rect class="bxa" x="183" y="124" width="40" height="24"/>
<text class="s mono" x="203" y="140.32" text-anchor="middle">9</text>
<rect class="bxa" x="143" y="148" width="40" height="24"/>
<text class="s mono" x="163" y="164.32" text-anchor="middle">1</text>
<rect class="bxa" x="183" y="148" width="40" height="24"/>
<text class="s mono" x="203" y="164.32" text-anchor="middle">6</text>
<rect class="bxa" x="143" y="172" width="40" height="24"/>
<text class="s mono" x="163" y="188.32" text-anchor="middle">2</text>
<rect class="bxa" x="183" y="172" width="40" height="24"/>
<text class="s mono" x="203" y="188.32" text-anchor="middle">9</text>
<rect class="bxa" x="143" y="196" width="40" height="24"/>
<text class="s mono" x="163" y="212.32" text-anchor="middle">3</text>
<rect class="bxa" x="183" y="196" width="40" height="24"/>
<text class="s mono" x="203" y="212.32" text-anchor="middle">6</text>
<rect class="bxa" x="143" y="220" width="40" height="24"/>
<text class="s mono" x="163" y="236.32" text-anchor="middle">4</text>
<rect class="bxa" x="183" y="220" width="40" height="24"/>
<text class="s mono" x="203" y="236.32" text-anchor="middle">9</text>
<text class="s" x="183" y="272" text-anchor="middle">5 rows</text>
<text class="h" x="298" y="72" text-anchor="middle">filter</text>
<text class="s mono m" x="298" y="90" text-anchor="middle">sum &gt; 7</text>
<rect class="bx" x="258" y="102" width="40" height="22"/>
<text class="s m" x="278" y="117.32" text-anchor="middle">idx</text>
<rect class="bx" x="298" y="102" width="40" height="22"/>
<text class="s m" x="318" y="117.32" text-anchor="middle">C</text>
<rect class="bxw" x="258" y="124" width="40" height="24"/>
<text class="s mono" x="278" y="140.32" text-anchor="middle">0</text>
<rect class="bxw" x="298" y="124" width="40" height="24"/>
<text class="s mono" x="318" y="140.32" text-anchor="middle">1</text>
<rect class="bxw" x="258" y="148" width="40" height="24"/>
<text class="s mono" x="278" y="164.32" text-anchor="middle">2</text>
<rect class="bxw" x="298" y="148" width="40" height="24"/>
<text class="s mono" x="318" y="164.32" text-anchor="middle">3</text>
<rect class="bxw" x="258" y="172" width="40" height="24"/>
<text class="s mono" x="278" y="188.32" text-anchor="middle">4</text>
<rect class="bxw" x="298" y="172" width="40" height="24"/>
<text class="s mono" x="318" y="188.32" text-anchor="middle">5</text>
<text class="s" x="298" y="272" text-anchor="middle">3 rows</text>
<text class="h" x="413" y="72" text-anchor="middle">apply</text>
<text class="s mono m" x="413" y="90" text-anchor="middle">udf</text>
<rect class="bx dash" x="373" y="102" width="80" height="142" rx="6"/>
<text class="l m" x="413" y="170" text-anchor="middle">?</text>
<text class="s" x="413" y="272" text-anchor="middle">any shape</text>
<text class="s m" x="20" y="292">agg: keys become the index; others keep 0..4</text>
</svg>
<figcaption>Aggregation shrinks to one row per group, transform keeps every row, filter drops whole groups, apply can return any shape.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A loop over the list 0 to 5 that adds 1 to even values and deletes odd ones, while it deletes from the same list. Each delete shifts the later items left, so the loop skips value 2 and deletes the wrong items; the result is 1, 4, 5 instead of 1, 3, 5. Looping over a copy gives 1, 3, 5."><title>A loop over the list 0 to 5 that adds 1 to even values and deletes odd ones, while it deletes from the same list. Each delete shifts the later items left, so the loop skips value 2 and deletes the wrong items; the result is 1, 4, 5 instead of 1, 3, 5. Looping over a copy gives 1, 3, 5.</title><desc>Deleting from the list being looped over shifts items under the loop, so some are skipped; looping over a copy fixes it.</desc>
<text class="h" x="20" y="22">Mutating what you iterate</text>
<text class="s m" x="20" y="42">rule: even → +1, odd → delete</text>
<text class="s mono" x="20" y="78">k=0</text>
<rect class="bxa" x="64" y="58" width="30" height="28"/>
<text class="s mono" x="79" y="76.32" text-anchor="middle">0</text>
<rect class="bx" x="94" y="58" width="30" height="28"/>
<text class="s mono" x="109" y="76.32" text-anchor="middle">1</text>
<rect class="bx" x="124" y="58" width="30" height="28"/>
<text class="s mono" x="139" y="76.32" text-anchor="middle">2</text>
<rect class="bx" x="154" y="58" width="30" height="28"/>
<text class="s mono" x="169" y="76.32" text-anchor="middle">3</text>
<rect class="bx" x="184" y="58" width="30" height="28"/>
<text class="s mono" x="199" y="76.32" text-anchor="middle">4</text>
<rect class="bx" x="214" y="58" width="30" height="28"/>
<text class="s mono" x="229" y="76.32" text-anchor="middle">5</text>
<text class="s" x="258" y="77">reads 0: +1</text>
<text class="s mono" x="20" y="124">k=1</text>
<rect class="bx" x="64" y="104" width="30" height="28"/>
<text class="s mono" x="79" y="122.32" text-anchor="middle">1</text>
<rect class="bxa" x="94" y="104" width="30" height="28"/>
<text class="s mono" x="109" y="122.32" text-anchor="middle">1</text>
<rect class="bx" x="124" y="104" width="30" height="28"/>
<text class="s mono" x="139" y="122.32" text-anchor="middle">2</text>
<rect class="bx" x="154" y="104" width="30" height="28"/>
<text class="s mono" x="169" y="122.32" text-anchor="middle">3</text>
<rect class="bx" x="184" y="104" width="30" height="28"/>
<text class="s mono" x="199" y="122.32" text-anchor="middle">4</text>
<rect class="bx" x="214" y="104" width="30" height="28"/>
<text class="s mono" x="229" y="122.32" text-anchor="middle">5</text>
<text class="s" x="258" y="123">reads 1: delete</text>
<text class="s mono" x="20" y="170">k=2</text>
<rect class="bx" x="64" y="150" width="30" height="28"/>
<text class="s mono" x="79" y="168.32" text-anchor="middle">1</text>
<rect class="bxw" x="94" y="150" width="30" height="28"/>
<text class="s mono" x="109" y="168.32" text-anchor="middle">2</text>
<rect class="bxa" x="124" y="150" width="30" height="28"/>
<text class="s mono" x="139" y="168.32" text-anchor="middle">3</text>
<rect class="bx" x="154" y="150" width="30" height="28"/>
<text class="s mono" x="169" y="168.32" text-anchor="middle">4</text>
<rect class="bx" x="184" y="150" width="30" height="28"/>
<text class="s mono" x="199" y="168.32" text-anchor="middle">5</text>
<text class="s wa" x="258" y="169">reads 3: deletes 2</text>
<text class="s mono" x="20" y="216">k=3</text>
<rect class="bx" x="64" y="196" width="30" height="28"/>
<text class="s mono" x="79" y="214.32" text-anchor="middle">1</text>
<rect class="bxw" x="94" y="196" width="30" height="28"/>
<text class="s mono" x="109" y="214.32" text-anchor="middle">3</text>
<rect class="bx" x="124" y="196" width="30" height="28"/>
<text class="s mono" x="139" y="214.32" text-anchor="middle">4</text>
<rect class="bxa" x="154" y="196" width="30" height="28"/>
<text class="s mono" x="169" y="214.32" text-anchor="middle">5</text>
<text class="s wa" x="258" y="215">reads 5: deletes 3</text>
<text class="s ac" x="20" y="252">loop position (highlighted) moves on</text>
<text class="s ac" x="20" y="268">while the list shrinks under it</text>
<text class="mono wa" x="20" y="296">got [1, 4, 5]</text>
<text class="mono ok" x="200" y="296">expected [1, 3, 5]</text>
<text class="s ok" x="20" y="320">loop over values.copy() → [1, 3, 5]</text>
</svg>
<figcaption>Deleting from the list being looped over shifts items under the loop, so some are skipped; looping over a copy fixes it.</figcaption>
</figure>

## The single fact
**GroupBy is three steps (split, apply, combine) with four apply flavors (aggregate/transform/filter/apply); your UDF must not mutate the chunk it receives.**

## Source list
1. `pandas-groupby-split-apply.md` — split-apply-combine definition and taxonomy
2. `pandas-groupby-agg.md` — built-in aggregation methods and the agg API
3. `pandas-gotchas-udf.md` — mutating with UDF methods
