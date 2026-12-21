# 162 — Copy-on-write semantics

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

What Copy-on-Write *is* in pandas 3.0 (every index operation and method result always **behaves as if** it were a copy, while views remain only an internal optimization, and a setitem on data shared with another object triggers an actual copy), why it matters (consistent and predictable behaviour, no more `SettingWithCopyWarning`, chained assignment never works), and how it got there (opt-in `pd.options.mode.copy_on_write = True` from pandas 1.5, fully supported from 2.1, made the default and only mode in pandas 3.0, January 2026). The bridge from item 160: Arrow-backed columns solved the storage/type question; CoW solves the mutation-question that every pandas user eventually hits.

## Deep reads

### Source 1: PDEP-7 — Consistent copy/view semantics in pandas with Copy-on-Write
**URL:** https://pandas.pydata.org/pdeps/0007-copy-on-write.html
- The rule is now exactly what pandas 3.0 states: "1. The result of *any* indexing operation (subsetting a DataFrame or Series in any way, i.e. including accessing a DataFrame column as a Series) or any method returning a new DataFrame or Series, always *behaves as if* it were a copy in terms of user API." "2. We implement Copy-on-Write (as implementation detail). This way, we can actually use views as much as possible under the hood, while ensuring the user API behaves as a copy."
- CoW works at *setitem* time: "the setitem operation ... would check if the data that is being modified is a view on another dataframe (or is being viewed by another dataframe). If it is, then we would copy the data before mutating."

<figure class="dg">
<svg viewBox="0 0 440 224" role="img" aria-label="Left: df and the column s point to one shared data block. Right: after writing 99 into s, s gets its own copied block and df keeps its old values."><title>Left: df and the column s point to one shared data block. Right: after writing 99 into s, s gets its own copied block and df keeps its old values.</title><desc>A column taken from df shares data until the first write; the write copies the data, so df never changes.</desc>
<defs><marker id="d161a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">s = df['A']</text>
<text class="h" x="240" y="24">s.iloc[0] = 99</text>
<path class="gr" d="M220,10 V220"/>
<rect class="bx" x="26" y="46" width="64" height="30" rx="5"/>
<text x="58.0" y="65.9" text-anchor="middle">df</text>
<rect class="bx" x="130" y="46" width="64" height="30" rx="5"/>
<text x="162.0" y="65.9" text-anchor="middle">s</text>
<rect class="bxa" x="50" y="130" width="40" height="28" rx="0"/><text x="70" y="149" text-anchor="middle">1</text>
<rect class="bxa" x="90" y="130" width="40" height="28" rx="0"/><text x="110" y="149" text-anchor="middle">2</text>
<rect class="bxa" x="130" y="130" width="40" height="28" rx="0"/><text x="150" y="149" text-anchor="middle">3</text>
<path class="ln" d="M58,76 L80,128" marker-end="url(#d161a)"/>
<path class="ln" d="M162,76 L140,128" marker-end="url(#d161a)"/>
<text class="s m" x="110" y="182" text-anchor="middle">one shared block</text>
<text class="s m" x="110" y="200" text-anchor="middle">tracked by weakrefs</text>
<rect class="bx" x="246" y="46" width="64" height="30" rx="5"/>
<text x="278.0" y="65.9" text-anchor="middle">df</text>
<rect class="bx" x="350" y="46" width="64" height="30" rx="5"/>
<text x="382.0" y="65.9" text-anchor="middle">s</text>
<rect class="bx" x="246" y="100" width="40" height="28" rx="0"/><text x="266" y="119" text-anchor="middle">1</text>
<rect class="bx" x="286" y="100" width="40" height="28" rx="0"/><text x="306" y="119" text-anchor="middle">2</text>
<rect class="bx" x="326" y="100" width="40" height="28" rx="0"/><text x="346" y="119" text-anchor="middle">3</text>
<path class="ln" d="M278,76 V98" marker-end="url(#d161a)"/>
<text class="s ok" x="246" y="148">df: unchanged</text>
<rect class="bxw" x="300" y="164" width="40" height="28" rx="0"/><text x="320" y="183" text-anchor="middle">99</text>
<rect class="bxo" x="340" y="164" width="40" height="28" rx="0"/><text x="360" y="183" text-anchor="middle">2</text>
<rect class="bxo" x="380" y="164" width="40" height="28" rx="0"/><text x="400" y="183" text-anchor="middle">3</text>
<path class="ln" d="M398,76 V162" marker-end="url(#d161a)"/>
<text class="s" x="360" y="210" text-anchor="middle">s gets its own copy</text>
</svg>
<figcaption>A column taken from df shares data until the first write; the write copies the data, so df never changes.</figcaption>
</figure>

- Mutations never propagate: "if you wish to not mutate df, we no longer require a defensive copy"; if the user wants to modify the parent they must do it directly in one step: `df.loc[df["A"] > 1, "A"] = 1`.
- The mechanism: "It uses weakrefs to keep track of whether the data of a Dataframe/Series are viewing the data of another (pandas) object or are being viewed by another object." Available since pandas 1.5, "significantly improved starting with pandas 2.0."
- Chained assignment will *never* work under this proposal ("`df[df['B'] > 3]['B'] = 10`"), which is why the `SettingWithCopyWarning` can be dropped.

<figure class="dg">
<svg viewBox="0 0 440 240" role="img" aria-label="Chained assignment makes a temporary copy in step one and writes to it in step two, so df stays the same. One loc call writes into df itself."><title>Chained assignment makes a temporary copy in step one and writes to it in step two, so df stays the same. One loc call writes into df itself.</title><desc>Chained assignment writes into a throw-away copy; one .loc call (m is a row mask) is the only way to change df.</desc>
<defs><marker id="d161b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d161c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">Two steps: df[m]['B'] = 10</text>
<rect class="bx" x="10" y="36" width="80" height="34" rx="5"/>
<text x="50.0" y="57.9" text-anchor="middle">df</text>
<path class="ln" d="M90,53 H168" marker-end="url(#d161b)"/>
<text class="s mono" x="130" y="46" text-anchor="middle">df[m]</text>
<rect class="bxa" x="170" y="36" width="80" height="34" rx="5"/>
<text x="210.0" y="57.9" text-anchor="middle">temp</text>
<path class="ln" d="M250,53 H328" marker-end="url(#d161b)"/>
<text class="s mono" x="290" y="46" text-anchor="middle">['B']=10</text>
<rect class="bxw" x="330" y="36" width="80" height="34" rx="5"/>
<text x="370.0" y="57.9" text-anchor="middle">temp</text>
<text class="s wa" x="370" y="88" text-anchor="middle">changed, then lost</text>
<text class="s wa" x="220" y="116" text-anchor="middle">df is not changed (and a warning)</text>
<path class="gr" d="M10,134 H430"/>
<text class="h" x="10" y="160">One step: df.loc[m, 'B'] = 10</text>
<rect class="bx" x="10" y="176" width="80" height="34" rx="5"/>
<text x="50.0" y="197.9" text-anchor="middle">df</text>
<path class="lo" d="M90,193 H328" marker-end="url(#d161c)"/>
<text class="s mono" x="210" y="186" text-anchor="middle">.loc[m, 'B'] = 10</text>
<rect class="bxo" x="330" y="176" width="80" height="34" rx="5"/>
<text x="370.0" y="197.9" text-anchor="middle">df</text>
<text class="s ok" x="370" y="228" text-anchor="middle">B = 10 where m</text>
</svg>
<figcaption>Chained assignment writes into a throw-away copy; one .loc call (m is a row mask) is the only way to change df.</figcaption>
</figure>

- Methods like `rename`, `set_index`, `drop` would "continue to return new objects, but would use the shallow copy mechanism with Copy-on-Write so that ... those methods don't need to copy the data at each step."
- The proposal was designed to be backwards incompatible with a major version bump; users could opt in from 1.5 via `pd.options.mode.copy_on_write = True`.

### Source 2: pandas migration guide — Copy-on-Write (CoW)
**URL:** https://pandas.pydata.org/docs/user_guide/migration.html (formerly `copy_on_write.html`)
- "Copy-on-Write is now the default with pandas 3.0." CoW was first introduced in 1.5; "Starting from version 2.0 most of the optimizations ... are implemented and supported. All possible optimizations are supported starting from pandas 2.1."
- The `warn` mode is gone: "In pandas 2.x, a warning mode was available via `pd.options.mode.copy_on_write = "warn"`. This option is deprecated in pandas 3.0 and has no effect, as Copy-on-Write is now always enabled."

<figure class="dg">
<svg viewBox="0 0 480 166" role="img" aria-label="Timeline: opt-in from pandas 1.5, most speed-ups in 2.0, all in 2.1, upgrade through 2.3, default and only mode in 3.0 (January 2026), option to be removed in 4.0."><title>Timeline: opt-in from pandas 1.5, most speed-ups in 2.0, all in 2.1, upgrade through 2.3, default and only mode in 3.0 (January 2026), option to be removed in 4.0.</title><desc>Copy-on-Write moved from an opt-in option (1.5 to 2.x) to the only mode in 3.0.</desc>
<text class="h" x="240" y="20" text-anchor="middle">Copy-on-Write across pandas versions</text>
<path class="ln" d="M20,62 H350"/>
<path class="la" d="M350,62 H460"/>
<circle class="fm" cx="40" cy="62" r="5"/>
<text x="40" y="48" text-anchor="middle">1.5</text>
<text class="s m" x="40" y="86" text-anchor="middle">opt-in</text>
<circle class="fm" cx="120" cy="62" r="5"/>
<text x="120" y="48" text-anchor="middle">2.0</text>
<text class="s m" x="120" y="86" text-anchor="middle">most</text>
<text class="s m" x="120" y="102" text-anchor="middle">speed-ups</text>
<circle class="fm" cx="200" cy="62" r="5"/>
<text x="200" y="48" text-anchor="middle">2.1</text>
<text class="s m" x="200" y="86" text-anchor="middle">all</text>
<text class="s m" x="200" y="102" text-anchor="middle">speed-ups</text>
<circle class="fm" cx="280" cy="62" r="5"/>
<text x="280" y="48" text-anchor="middle">2.3</text>
<text class="s m" x="280" y="86" text-anchor="middle">upgrade</text>
<text class="s m" x="280" y="102" text-anchor="middle">here first</text>
<circle class="fa" cx="360" cy="62" r="5"/>
<text class="ac" x="360" y="48" text-anchor="middle">3.0</text>
<text class="s ac" x="360" y="86" text-anchor="middle">default,</text>
<text class="s ac" x="360" y="102" text-anchor="middle">only mode</text>
<text class="s ac" x="360" y="118" text-anchor="middle">Jan 2026</text>
<circle class="fm" cx="440" cy="62" r="5"/>
<text x="440" y="48" text-anchor="middle">4.0</text>
<text class="s m" x="440" y="86" text-anchor="middle">option to</text>
<text class="s m" x="440" y="102" text-anchor="middle">be removed</text>
<path class="ln dash" d="M40,152 H280"/>
<text class="s" x="160" y="144" text-anchor="middle">opt in: copy_on_write = True</text>
<path class="la" d="M360,152 H440"/>
<text class="s ac" x="400" y="144" text-anchor="middle">always on</text>
</svg>
<figcaption>Copy-on-Write moved from an opt-in option (1.5 to 2.x) to the only mode in 3.0.</figcaption>
</figure>

- "CoW means that any DataFrame or Series derived from another in any way always behaves as a copy. As a consequence, we can only change the values of an object through modifying the object itself."
- Lazy copy example: `df2 = df.reset_index(drop=True)` returns "a lazy copy with CoW"; modifying `df2` triggers a copy of only the data it shares with `df`. But if you reassign `df = df.reset_index(drop=True)`, "the initial object gets out of scope as soon as the result of `reset_index` is reassigned and hence `df` does not share data with any other object. No copy is necessary when modifying the object."

<figure class="dg">
<svg viewBox="0 0 440 250" role="img" aria-label="Left: df2 from reset_index shares data with df, so a write to df2 copies the data. Right: reassigning the result to df drops the old object, so a write needs no copy."><title>Left: df2 from reset_index shares data with df, so a write to df2 copies the data. Right: reassigning the result to df drops the old object, so a write needs no copy.</title><desc>A lazy copy only turns into a real copy if another object still shares the data.</desc>
<defs><marker id="d161d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="110" y="22" text-anchor="middle">New name</text>
<text class="h" x="330" y="22" text-anchor="middle">Same name</text>
<path class="gr" d="M220,10 V246"/>
<text class="s mono" x="110" y="46" text-anchor="middle">df2 = df.reset_index(…)</text>
<text class="s mono" x="330" y="46" text-anchor="middle">df = df.reset_index(…)</text>
<rect class="bx" x="26" y="62" width="64" height="28" rx="5"/>
<text x="58.0" y="80.9" text-anchor="middle">df</text>
<rect class="bx" x="130" y="62" width="64" height="28" rx="5"/>
<text x="162.0" y="80.9" text-anchor="middle">df2</text>
<rect class="bxa" x="60" y="118" width="100" height="28" rx="5"/>
<text x="110.0" y="136.9" text-anchor="middle">data</text>
<path class="ln" d="M58,90 L86,116" marker-end="url(#d161d)"/>
<path class="ln" d="M162,90 L134,116" marker-end="url(#d161d)"/>
<rect class="bx dash" x="246" y="62" width="64" height="28" rx="5"/><text class="s m" x="278" y="81" text-anchor="middle">old df</text>
<rect class="bx" x="350" y="62" width="64" height="28" rx="5"/>
<text x="382.0" y="80.9" text-anchor="middle">df</text>
<rect class="bxa" x="280" y="118" width="100" height="28" rx="5"/>
<text x="330.0" y="136.9" text-anchor="middle">data</text>
<path class="ln" d="M382,90 L354,116" marker-end="url(#d161d)"/>
<text class="s m" x="278" y="104" text-anchor="middle">gone</text>
<text class="s" x="110" y="176" text-anchor="middle">write to df2</text>
<rect class="bxw" x="30" y="186" width="160" height="30" rx="5"/>
<text x="110.0" y="205.9" text-anchor="middle">copies the data</text>
<text class="s" x="330" y="176" text-anchor="middle">write to df</text>
<rect class="bxo" x="250" y="186" width="160" height="30" rx="5"/>
<text x="330.0" y="205.9" text-anchor="middle">writes in place</text>
<text class="s m" x="110" y="236" text-anchor="middle">data was shared</text>
<text class="s m" x="330" y="236" text-anchor="middle">only one owner</text>
</svg>
<figcaption>A lazy copy only turns into a real copy if another object still shares the data.</figcaption>
</figure>

- "Chained assignment will consistently never work and raise a `ChainedAssignmentError` warning with CoW enabled"; `df.loc[df["bar"] > 5, "foo"] = 100` is the replacement.
- `inplace=True` on a *selected column* does not work — `df["foo"].replace(1, 5, inplace=True)` leaves `df` unchanged; write `df["foo"] = df["foo"].replace(1, 5)`.
- `df.to_numpy()` returns a read-only array when the DataFrame consists of a single array ("assignment destination is read-only").
- "Creating multiple references keeps unnecessary references alive and thus will hurt performance with Copy-on-Write."
- CoW optimizations: a "new lazy copy mechanism that defers the copy until the object in question is modified and only if this object shares data with another object... Popular examples are `DataFrame.drop()` for `axis=1` and `DataFrame.rename()`."

### Source 3: pandas 3.0 whatsnew (v3.0.0)
**URL:** https://pandas.pydata.org/docs/whatsnew/v3.0.0.html
- "The result of *any* indexing operation ... or any method returning a new DataFrame or Series, always *behaves as if* it were a copy in terms of user API." "The main goal of this change is to make the user API more consistent and predictable."
- "Before pandas 3.0, whether a derived object would be a copy or a view depended on the exact operation performed, which was often confusing."
- "Because every single indexing step now behaves as a copy, this also means that **'chained assignment'** (updating a DataFrame with multiple setitem steps) **will stop working**. Because this now consistently never works, the `SettingWithCopyWarning` is removed, and defensive `.copy()` calls to silence the warning are no longer needed."
- "A secondary goal is to improve performance by avoiding unnecessary copies... under the hood pandas will use views as much as possible, and only copy when needed to guarantee the 'behaves as a copy' behaviour (this is the actual 'copy-on-write' mechanism used as an implementation detail)."
- "Setting the option `mode.copy_on_write` no longer has any impact. The option is deprecated and will be removed in pandas 4.0."

### Source 4: pandas 3.0 release blog
**URL:** https://pandas.pydata.org/community/blog/pandas-3.0.html
- CoW is a headline highlight: "Consistent copy/view behaviour with Copy-on-Write (CoW) (a.k.a. getting rid of the `SettingWithCopyWarning`): more predictable and consistent behavior for all operations, with improved performance through avoiding unnecessary copies."
- "Copy-on-Write is now the default and only mode in pandas 3.0. This makes behavior more consistent and predictable, and avoids a lot of defensive copying (improving performance), but requires updates to certain coding patterns."
- "The most impactfull change is that **chained assignment will no longer work**. As a result, the `SettingWithCopyWarning` is also removed (since there is no longer ambiguity whether it would work or not), and defensive `.copy()` calls to silence the warning are no longer needed."
- The example: old `df["foo"][df["bar"] > 5] = ...` "might modify df (unpredictable)" vs new `df.loc[df["bar"] > 5, "foo"] = 100`.
- Upgrade path: "It is recommended to first upgrade to pandas 2.3 to get deprecation warnings for a subset of those changes."

## The single fact

**Copy-on-Write in pandas 3.0 is a rule, not a setting: any reference derived from a DataFrame or Series always behaves as a copy (never mutates the original), views are only an internal optimization tracked with weakrefs, and a setitem on shared data actually copies at mutation time; chained assignment can never work (it raises `ChainedAssignmentError`), the `SettingWithCopyWarning` is gone, and `mode.copy_on_write` is deprecated and will be removed in 4.0.**

## What is still missing

- Timing data: how often the lazy copy becomes a real one in a real workflow (no benchmarks in any source)
- The internal implementation in C/Cython (e.g. how `mgr`/`Block` managers handle the copy-on-write trigger)
- Whether the Pandas 3.0 "warn" mode captured user-visible warnings (a CSV of who got them is not public)
- The `chained_assignment` deprecation timeline for pandas 4.0 (PDEP-7's `ChainedAssignmentError` exact semantics)

## Next targets

- The `pandas 3.0` migration group: item 162/163 in `Lineage: pandas internals and beyond` (Polars / DuckDB / other post-pandas options)
- A real-world benchmark of chained `.copy()`-defensive coding vs CoW lazy copies
