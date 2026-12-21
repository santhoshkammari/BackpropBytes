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

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Five animals: falcon and parrot are birds with speeds 389.0 and 24.0; lion, monkey and leopard are mammals with 80.2, NaN and 58.0. transform sum gives each row its class total, 413.0 or 138.2, on the same five rows. cumsum gives a running total per class. agg sum gives only two rows: bird 413.0 and mammal 138.2."><title>Five animals: falcon and parrot are birds with speeds 389.0 and 24.0; lion, monkey and leopard are mammals with 80.2, NaN and 58.0. transform sum gives each row its class total, 413.0 or 138.2, on the same five rows. cumsum gives a running total per class. agg sum gives only two rows: bird 413.0 and mammal 138.2.</title><desc>transform and cumsum keep all five rows and their index; agg sum shrinks to one row per class.</desc>
<defs><marker id="d148an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">groupby('class')['max_speed']</text>
<rect class="bx" x="20" y="60" width="66" height="26"/>
<text class="s mono m" x="53" y="77.32" text-anchor="middle">falcon</text>
<rect class="bx" x="20" y="86" width="66" height="26"/>
<text class="s mono m" x="53" y="103.32" text-anchor="middle">parrot</text>
<rect class="bx" x="20" y="112" width="66" height="26"/>
<text class="s mono m" x="53" y="129.32" text-anchor="middle">lion</text>
<rect class="bx" x="20" y="138" width="66" height="26"/>
<text class="s mono m" x="53" y="155.32" text-anchor="middle">monkey</text>
<rect class="bx" x="20" y="164" width="66" height="26"/>
<text class="s mono m" x="53" y="181.32" text-anchor="middle">leopard</text>
<rect class="bx" x="86" y="36" width="64" height="24"/>
<text class="s m" x="118" y="52.32" text-anchor="middle">class</text>
<rect class="bx" x="86" y="60" width="64" height="26"/>
<text class="s" x="118" y="77.32" text-anchor="middle">bird</text>
<rect class="bx" x="86" y="86" width="64" height="26"/>
<text class="s" x="118" y="103.32" text-anchor="middle">bird</text>
<rect class="bx" x="86" y="112" width="64" height="26"/>
<text class="s" x="118" y="129.32" text-anchor="middle">mammal</text>
<rect class="bx" x="86" y="138" width="64" height="26"/>
<text class="s" x="118" y="155.32" text-anchor="middle">mammal</text>
<rect class="bx" x="86" y="164" width="64" height="26"/>
<text class="s" x="118" y="181.32" text-anchor="middle">mammal</text>
<rect class="bx" x="150" y="36" width="82" height="24"/>
<text class="s m" x="191" y="52.32" text-anchor="middle">max_speed</text>
<rect class="bx" x="150" y="60" width="82" height="26"/>
<text class="s mono" x="191" y="77.32" text-anchor="middle">389.0</text>
<rect class="bx" x="150" y="86" width="82" height="26"/>
<text class="s mono" x="191" y="103.32" text-anchor="middle">24.0</text>
<rect class="bx" x="150" y="112" width="82" height="26"/>
<text class="s mono" x="191" y="129.32" text-anchor="middle">80.2</text>
<rect class="bx" x="150" y="138" width="82" height="26"/>
<text class="s mono wa" x="191" y="155.32" text-anchor="middle">NaN</text>
<rect class="bx" x="150" y="164" width="82" height="26"/>
<text class="s mono" x="191" y="181.32" text-anchor="middle">58.0</text>
<rect class="bxa" x="246" y="36" width="102" height="24"/>
<text class="s ac" x="297" y="52.32" text-anchor="middle">transform</text>
<rect class="bxa" x="246" y="60" width="102" height="26"/>
<text class="s mono" x="297" y="77.32" text-anchor="middle">413.0</text>
<rect class="bxa" x="246" y="86" width="102" height="26"/>
<text class="s mono" x="297" y="103.32" text-anchor="middle">413.0</text>
<rect class="bxa" x="246" y="112" width="102" height="26"/>
<text class="s mono" x="297" y="129.32" text-anchor="middle">138.2</text>
<rect class="bxa" x="246" y="138" width="102" height="26"/>
<text class="s mono" x="297" y="155.32" text-anchor="middle">138.2</text>
<rect class="bxa" x="246" y="164" width="102" height="26"/>
<text class="s mono" x="297" y="181.32" text-anchor="middle">138.2</text>
<rect class="bxa" x="360" y="36" width="80" height="24"/>
<text class="s ac" x="400" y="52.32" text-anchor="middle">cumsum()</text>
<rect class="bxa" x="360" y="60" width="80" height="26"/>
<text class="s mono" x="400" y="77.32" text-anchor="middle">389.0</text>
<rect class="bxa" x="360" y="86" width="80" height="26"/>
<text class="s mono" x="400" y="103.32" text-anchor="middle">413.0</text>
<rect class="bxa" x="360" y="112" width="80" height="26"/>
<text class="s mono" x="400" y="129.32" text-anchor="middle">80.2</text>
<rect class="bxa" x="360" y="138" width="80" height="26"/>
<text class="s mono wa" x="400" y="155.32" text-anchor="middle">NaN</text>
<rect class="bxa" x="360" y="164" width="80" height="26"/>
<text class="s mono" x="400" y="181.32" text-anchor="middle">138.2</text>
<text class="s mono m" x="297" y="30" text-anchor="middle">('sum')</text>
<path class="ln dash" d="M20,112 H440"/>
<text class="s ac" x="303" y="208" text-anchor="middle">5 rows, same index</text>
<path class="ln" d="M190,196 V236" marker-end="url(#d148an)"/>
<text class="s mono" x="200" y="222">agg('sum')</text>
<rect class="bx" x="130" y="246" width="72" height="24"/>
<text class="s m" x="166" y="262.32" text-anchor="middle">class</text>
<rect class="bx" x="202" y="246" width="82" height="24"/>
<text class="s m" x="243" y="262.32" text-anchor="middle">max_speed</text>
<rect class="bxo" x="130" y="270" width="72" height="26"/>
<text class="s" x="166" y="287.32" text-anchor="middle">bird</text>
<rect class="bxo" x="202" y="270" width="82" height="26"/>
<text class="s mono" x="243" y="287.32" text-anchor="middle">413.0</text>
<rect class="bxo" x="130" y="296" width="72" height="26"/>
<text class="s" x="166" y="313.32" text-anchor="middle">mammal</text>
<rect class="bxo" x="202" y="296" width="82" height="26"/>
<text class="s mono" x="243" y="313.32" text-anchor="middle">138.2</text>
<text class="s ok" x="207" y="342" text-anchor="middle">2 rows, keys become the index</text>
</svg>
<figcaption>transform and cumsum keep all five rows and their index; agg sum shrinks to one row per class.</figcaption>
</figure>

- "In addition, passing any built-in aggregation method as a string to `transform()`... will broadcast the result across the group, producing a transformed result."
- "If the aggregation method has an efficient implementation, this will be performant as well."

### Source 3: https://pandas.pydata.org/docs/user_guide/groupby.html — aggregation (group-level reduction)
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html
- "An aggregation is a GroupBy operation that reduces the dimension of the grouping object. The result of an aggregation is, or at least is treated as, a scalar value for each column in a group."
- "In the result, the keys of the groups appear in the index by default. They can be instead included in the columns by passing `as_index=False`."
- "`df.groupby(['A','B'])` → `grouped.agg('sum')` produces the group names as the new index, MultiIndex by default for multiple keys."
- "`df.groupby("A", as_index=False)[["C", "D"]].agg("sum")` — passing `as_index=False` will return the groups as named columns."

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Top: groupby on A and B with agg sum puts A and B into a two-level row index, and C and D stay as columns. Bottom: groupby on A with as_index=False keeps A as a normal column next to C and D, and the rows get a plain 0, 1, ... index."><title>Top: groupby on A and B with agg sum puts A and B into a two-level row index, and C and D stay as columns. Bottom: groupby on A with as_index=False keeps A as a normal column next to C and D, and the rows get a plain 0, 1, ... index.</title><desc>With the default as_index=True the group keys become the row index; with as_index=False they stay as ordinary columns.</desc>
<text class="s mono" x="20" y="22">df.groupby(['A','B']).agg('sum')</text>
<rect class="bxa" x="60" y="36" width="56" height="24"/>
<text class="s ac" x="88" y="52.32" text-anchor="middle">A</text>
<rect class="bxa" x="116" y="36" width="56" height="24"/>
<text class="s ac" x="144" y="52.32" text-anchor="middle">B</text>
<rect class="bx" x="172" y="36" width="56" height="24"/>
<text class="s" x="200" y="52.32" text-anchor="middle">C</text>
<rect class="bx" x="228" y="36" width="56" height="24"/>
<text class="s" x="256" y="52.32" text-anchor="middle">D</text>
<rect class="bxa" x="60" y="60" width="56" height="24"/>
<text class="s mono m" x="88" y="76.32" text-anchor="middle">key</text>
<rect class="bxa" x="116" y="60" width="56" height="24"/>
<text class="s mono m" x="144" y="76.32" text-anchor="middle">key</text>
<rect class="bx" x="172" y="60" width="56" height="24"/>
<text class="s m" x="200" y="76.32" text-anchor="middle">sum</text>
<rect class="bx" x="228" y="60" width="56" height="24"/>
<text class="s m" x="256" y="76.32" text-anchor="middle">sum</text>
<rect class="bxa" x="60" y="84" width="56" height="24"/>
<text class="s mono m" x="88" y="100.32" text-anchor="middle">key</text>
<rect class="bxa" x="116" y="84" width="56" height="24"/>
<text class="s mono m" x="144" y="100.32" text-anchor="middle">key</text>
<rect class="bx" x="172" y="84" width="56" height="24"/>
<text class="s m" x="200" y="100.32" text-anchor="middle">sum</text>
<rect class="bx" x="228" y="84" width="56" height="24"/>
<text class="s m" x="256" y="100.32" text-anchor="middle">sum</text>
<rect class="bxa" x="60" y="108" width="56" height="24"/>
<text class="s mono m" x="88" y="124.32" text-anchor="middle">key</text>
<rect class="bxa" x="116" y="108" width="56" height="24"/>
<text class="s mono m" x="144" y="124.32" text-anchor="middle">key</text>
<rect class="bx" x="172" y="108" width="56" height="24"/>
<text class="s m" x="200" y="124.32" text-anchor="middle">sum</text>
<rect class="bx" x="228" y="108" width="56" height="24"/>
<text class="s m" x="256" y="124.32" text-anchor="middle">sum</text>
<text class="s ac" x="296" y="66">A, B: row</text>
<text class="s ac" x="296" y="82">index</text>
<text class="s ac" x="296" y="98">(MultiIndex)</text>
<path class="gr" d="M20,148 H460"/>
<text class="s mono" x="20" y="174">df.groupby('A', as_index=False)</text>
<text class="s mono" x="20" y="190">  [['C','D']].agg('sum')</text>
<rect class="bxa" x="60" y="204" width="40" height="24"/>
<text x="80" y="221.04" text-anchor="middle"></text>
<rect class="bx" x="100" y="204" width="56" height="24"/>
<text class="s" x="128" y="220.32" text-anchor="middle">A</text>
<rect class="bx" x="156" y="204" width="56" height="24"/>
<text class="s" x="184" y="220.32" text-anchor="middle">C</text>
<rect class="bx" x="212" y="204" width="56" height="24"/>
<text class="s" x="240" y="220.32" text-anchor="middle">D</text>
<rect class="bxa" x="60" y="228" width="40" height="24"/>
<text class="s mono ac" x="80" y="244.32" text-anchor="middle">0</text>
<rect class="bxo" x="100" y="228" width="56" height="24"/>
<text class="s mono" x="128" y="244.32" text-anchor="middle">key</text>
<rect class="bx" x="156" y="228" width="56" height="24"/>
<text class="s m" x="184" y="244.32" text-anchor="middle">sum</text>
<rect class="bx" x="212" y="228" width="56" height="24"/>
<text class="s m" x="240" y="244.32" text-anchor="middle">sum</text>
<rect class="bxa" x="60" y="252" width="40" height="24"/>
<text class="s mono ac" x="80" y="268.32" text-anchor="middle">1</text>
<rect class="bxo" x="100" y="252" width="56" height="24"/>
<text class="s mono" x="128" y="268.32" text-anchor="middle">key</text>
<rect class="bx" x="156" y="252" width="56" height="24"/>
<text class="s m" x="184" y="268.32" text-anchor="middle">sum</text>
<rect class="bx" x="212" y="252" width="56" height="24"/>
<text class="s m" x="240" y="268.32" text-anchor="middle">sum</text>
<text class="s ok" x="282" y="234">A is a column</text>
<text class="s ac" x="282" y="250">index is 0, 1, ...</text>
</svg>
<figcaption>With the default as_index=True the group keys become the row index; with as_index=False they stay as ordinary columns.</figcaption>
</figure>

- "Aggregation functions will not return the groups that you are aggregating over as named columns when `as_index=True`, the default."

## The single fact
**agg reduces to one scalar per group (keys on the index); transform keeps the same index and broadcasts group values back; transform() also carries agg names and broadcasts them.**

## Source list
1. `pandas-groupby-transform.md` — transformation section (same-indexed result)
2. `pandas-groupby-transform-method.md` — the transform() method (broadcasting)
3. `pandas-groupby-aggregate.md` — aggregation section (group-level reduction)
