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

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Top: the nested call add_country_name(extract_city_name(df_p), country_name=US) must be read from the inside out. Bottom: the chain df_p.pipe(extract_city_name).pipe(add_country_name, country_name=US) reads top to bottom, and a DataFrame moves from step to step."><title>Top: the nested call add_country_name(extract_city_name(df_p), country_name=US) must be read from the inside out. Bottom: the chain df_p.pipe(extract_city_name).pipe(add_country_name, country_name=US) reads top to bottom, and a DataFrame moves from step to step.</title><desc>Nested calls run inside out; the pipe chain runs in reading order, passing the DataFrame down the line.</desc>
<defs><marker id="d146aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Nested: read inside out</text>
<rect class="bx" x="20" y="36" width="440" height="70" rx="6"/>
<text class="s mono" x="30" y="66">add_country_name(</text>
<rect class="bxa" x="156" y="50" width="180" height="24" rx="4"/>
<text class="s mono" x="246" y="66.32" text-anchor="middle">extract_city_name(df_p)</text>
<text class="s mono" x="48" y="94">, country_name='US')</text>
<text class="s ac" x="346" y="66">① runs first</text>
<text class="s m" x="346" y="94">② runs last</text>
<text class="h" x="20" y="138">Chained: read top to bottom</text>
<rect class="bx" x="170" y="152" width="140" height="28" rx="4"/>
<text class="mono" x="240" y="171.04" text-anchor="middle">df_p</text>
<path class="la" d="M240,180 V196" marker-end="url(#d146aa)"/>
<rect class="bxa" x="110" y="198" width="260" height="28" rx="4"/>
<text class="s mono" x="240" y="216.32" text-anchor="middle">.pipe(extract_city_name)</text>
<path class="la" d="M240,226 V242" marker-end="url(#d146aa)"/>
<rect class="bxa" x="110" y="244" width="260" height="44" rx="4"/>
<text class="s mono" x="240" y="262.5" text-anchor="middle">.pipe(add_country_name,</text>
<text class="s mono" x="240" y="279.5" text-anchor="middle">country_name='US')</text>
<path class="la" d="M240,288 V304" marker-end="url(#d146aa)"/>
<rect class="bxo" x="170" y="306" width="140" height="28" rx="4"/>
<text class="ok" x="240" y="325.04" text-anchor="middle">DataFrame</text>
<text class="s m" x="380" y="216">step 1</text>
<text class="s m" x="380" y="270">step 2</text>
<text class="s m" x="100" y="216" text-anchor="end">df in</text>
<text class="s m" x="100" y="270" text-anchor="end">df in</text>
</svg>
<figcaption>Nested calls run inside out; the pipe chain runs in reading order, passing the DataFrame down the line.</figcaption>
</figure>

- "The function you pass to `DataFrame.pipe()` can use vectorized operations, row-wise UDFs, or any other logic; `DataFrame.pipe()` is agnostic."
- ".pipe will route the `DataFrame` to the argument specified in the tuple" — the swath where data is the second argument, e.g. `(sm.ols, 'data')`.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Plain pipe: df.pipe(f, x) calls f(df, x), so the DataFrame goes into the first argument. Tuple pipe: df.pipe((sm.ols, data), formula) calls sm.ols(formula, data=df), so the DataFrame goes into the argument named data."><title>Plain pipe: df.pipe(f, x) calls f(df, x), so the DataFrame goes into the first argument. Tuple pipe: df.pipe((sm.ols, data), formula) calls sm.ols(formula, data=df), so the DataFrame goes into the argument named data.</title><desc>pipe puts the DataFrame in the first argument, or in the keyword you name in a (function, name) tuple.</desc>
<defs><marker id="d146bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where pipe puts the DataFrame</text>
<text class="s mono" x="20" y="50">df.pipe(f, x)</text>
<text class="s m" x="20" y="76">calls</text>
<text class="mono" x="70" y="76">f(</text>
<rect class="bxo" x="88" y="60" width="60" height="24" rx="4"/>
<text class="s mono ok" x="118" y="76.32" text-anchor="middle">df</text>
<text class="mono" x="152" y="76">,</text>
<rect class="bx" x="164" y="60" width="50" height="24" rx="4"/>
<text class="s mono" x="189" y="76.32" text-anchor="middle">x</text>
<text class="mono" x="218" y="76">)</text>
<text class="s ok" x="240" y="76">1st argument</text>
<path class="gr" d="M20,104 H460"/>
<text class="s mono" x="20" y="132">df.pipe((sm.ols, 'data'), formula)</text>
<text class="s m" x="20" y="168">calls</text>
<text class="mono" x="70" y="168">sm.ols(</text>
<rect class="bx" x="130" y="152" width="90" height="24" rx="4"/>
<text class="s mono" x="175" y="168.32" text-anchor="middle">formula</text>
<text class="mono" x="224" y="168">,</text>
<rect class="bxo" x="236" y="152" width="100" height="24" rx="4"/>
<text class="s mono ok" x="286" y="168.32" text-anchor="middle">data=df</text>
<text class="mono" x="340" y="168">)</text>
<path class="lo" d="M178,140 C240,140 286,140 286,150" marker-end="url(#d146bo)"/>
<text class="s ok" x="286" y="206" text-anchor="middle">df goes to the</text>
<text class="s ok" x="286" y="222" text-anchor="middle">keyword 'data'</text>
<text class="s m" x="20" y="250">use it when the data is not the 1st argument</text>
</svg>
<figcaption>pipe puts the DataFrame in the first argument, or in the keyword you name in a (function, name) tuple.</figcaption>
</figure>

### Source 2: https://pandas.pydata.org/docs/user_guide/user_defined_functions.html — User-Defined Functions (UDFs)
**URL:** https://pandas.pydata.org/docs/user_guide/user_defined_functions.html
- "`DataFrame.pipe()` doesn't improve performance directly, but it enables cleaner method chaining by passing the entire object into a function."
- "The main advantage of using `pipe` is readability. It allows method chaining and clearer code when calling multiple functions."
- Example: "df = (df.query("one > 0").pipe(add_ratio_column).dropna())".

### Source 3: https://pandas.pydata.org/docs/user_guide/groupby.html — Group by: split-apply-combine
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html
- "An operation that is split into multiple steps using built-in GroupBy operations will be more efficient than using the `apply` method with a user-defined Python function."

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Left: groupby apply with a Python function calls that function once per group, so k groups cost k Python calls. Right: a built-in GroupBy operation such as sum runs one compiled pass over all groups."><title>Left: groupby apply with a Python function calls that function once per group, so k groups cost k Python calls. Right: a built-in GroupBy operation such as sum runs one compiled pass over all groups.</title><desc>apply pays a Python call for every group; a built-in GroupBy method does all groups in one compiled pass.</desc>
<defs><marker id="d146cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d146co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">apply(udf) vs built-in</text>
<text class="s mono wa" x="120" y="50" text-anchor="middle">.apply(udf)</text>
<text class="s mono ok" x="360" y="50" text-anchor="middle">.sum()</text>
<rect class="bx" x="30" y="64" width="70" height="30" rx="4"/>
<text class="s" x="65" y="83.32" text-anchor="middle">group 1</text>
<path class="lw" d="M100,79 H130" marker-end="url(#d146cw)"/>
<rect class="bxw" x="132" y="64" width="86" height="30" rx="4"/>
<text class="s mono" x="175" y="83.32" text-anchor="middle">udf(...)</text>
<rect class="bx" x="30" y="108" width="70" height="30" rx="4"/>
<text class="s" x="65" y="127.32" text-anchor="middle">group 2</text>
<path class="lw" d="M100,123 H130" marker-end="url(#d146cw)"/>
<rect class="bxw" x="132" y="108" width="86" height="30" rx="4"/>
<text class="s mono" x="175" y="127.32" text-anchor="middle">udf(...)</text>
<rect class="bx" x="30" y="152" width="70" height="30" rx="4"/>
<text class="s" x="65" y="171.32" text-anchor="middle">group 3</text>
<path class="lw" d="M100,167 H130" marker-end="url(#d146cw)"/>
<rect class="bxw" x="132" y="152" width="86" height="30" rx="4"/>
<text class="s mono" x="175" y="171.32" text-anchor="middle">udf(...)</text>
<rect class="bx" x="30" y="196" width="70" height="30" rx="4"/>
<text class="s" x="65" y="215.32" text-anchor="middle">group k</text>
<path class="lw" d="M100,211 H130" marker-end="url(#d146cw)"/>
<rect class="bxw" x="132" y="196" width="86" height="30" rx="4"/>
<text class="s mono" x="175" y="215.32" text-anchor="middle">udf(...)</text>
<text class="s wa" x="120" y="252" text-anchor="middle">k Python calls</text>
<rect class="bxo" x="280" y="64" width="160" height="162" rx="4"/>
<rect class="bx" x="296" y="76" width="60" height="26"/>
<text class="s" x="326" y="94" text-anchor="middle">g1</text>
<rect class="bx" x="296" y="112" width="60" height="26"/>
<text class="s" x="326" y="130" text-anchor="middle">g2</text>
<rect class="bx" x="296" y="148" width="60" height="26"/>
<text class="s" x="326" y="166" text-anchor="middle">g3</text>
<rect class="bx" x="296" y="184" width="60" height="26"/>
<text class="s" x="326" y="202" text-anchor="middle">gk</text>
<path class="lo" d="M366,80 V214" marker-end="url(#d146co)"/>
<text class="s ok" x="404" y="140" text-anchor="middle">one</text>
<text class="s ok" x="404" y="156" text-anchor="middle">compiled</text>
<text class="s ok" x="404" y="172" text-anchor="middle">pass</text>
<text class="s ok" x="360" y="252" text-anchor="middle">all groups at once</text>
</svg>
<figcaption>apply pays a Python call for every group; a built-in GroupBy method does all groups in one compiled pass.</figcaption>
</figure>

- "functions that take `GroupBy` objects can be chained together using a `pipe` method to allow for a cleaner, more readable syntax. Combining `.groupby` and `.pipe` is often useful when you need to reuse GroupBy objects."
- Chained named aggregation: "(grouped['C'].agg([('foo', 'sum'), ('bar', 'mean'), ('baz', 'std')]))".

## The single fact
**Chaining = every method returns the object; `pipe` makes your functions join the same line; built-ins stay ahead of `apply` for speed.**

## Source list
1. `pandas-basics-chain.md` — method chaining + pipe
2. `pandas-udf-pipe.md` — pipe for chained UDFs
3. `pandas-groupby-chain.md` — GroupBy + pipe chaining and named aggregation
