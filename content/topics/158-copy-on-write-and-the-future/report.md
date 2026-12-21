# 158 — Copy-on-Write and the Future

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-27
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Copy-on-Write (CoW) was first introduced in pandas 1.5.0, most optimizations landed in 2.0, all in 2.1, and CoW is the only mode in 3.0. Before CoW, `subset = df["foo"]; subset.iloc[0] = 100` silently mutated `df` — "the exact behavior was hard to predict." CoW makes every derived object behave as a copy: mutating `subset` leaves `df` unchanged, `df["foo"]` returns a new object every time, and `to_numpy()` returns a read-only view. Chained assignment "will never work" (`ChainedAssignmentError`), as do `df["foo"].replace(1, 5, inplace=True)` (mutating a selected column) and attrs set on a selected column (they do not persist). Constructors copy NumPy arrays by default (use `copy=False` for the old behavior). The 2.0 news: the lazy-copy mechanism defers copies until a modification, and drop/rename now return views under CoW. The 3.0 change also made the default string dtype pyarrow-backed, with a behavior history where NaN replaced pd.NA in str columns, setitem to non-strings raises, and invalid unicode errors surface with pyarrow under the hood.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/migration.html
**URL:** https://pandas.pydata.org/docs/user_guide/migration.html
- "Copy-on-Write is now the default with pandas 3.0."
- "Copy-on-Write was first introduced in version 1.5.0. Starting from version 2.0 most of the optimizations that become possible through CoW are implemented and supported. All possible optimizations are supported starting from pandas 2.1."
- "CoW will lead to more predictable behavior since it is not possible to update more than one object with one statement, e.g. indexing operations or methods won't have side-effects."
- Previous behavior: "some operations return views while other return copies. Depending on the result of the operation, mutating one object might accidentally mutate another" — `df["foo"]; subset.iloc[0] = 100; df` shows foo=100.
- New behavior: "Copy-on-Write solves accidentally modifying more than one object, it explicitly disallows this. df is unchanged."

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="Without Copy-on-Write, df foo and subset share one buffer, so setting subset at 0 to 100 also shows 100 in df. With Copy-on-Write, subset is copied on its first write; subset holds 100, 2, 3 and df still holds 1, 2, 3."><title>Without Copy-on-Write, df foo and subset share one buffer, so setting subset at 0 to 100 also shows 100 in df. With Copy-on-Write, subset is copied on its first write; subset holds 100, 2, 3 and df still holds 1, 2, 3.</title><desc>Without CoW one write changes both names; with CoW the write first gives subset its own copy.</desc>
<defs><marker id="d157a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d157a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">subset = df[&#x27;foo&#x27;]; subset.iloc[0] = 100</text>
<text class="h" x="20" y="52">Without CoW</text>
<rect class="bx" x="20" y="66" width="110" height="30" rx="4"/>
<text class="mono" x="75" y="86" text-anchor="middle">df[&#x27;foo&#x27;]</text>
<rect class="bx" x="20" y="106" width="110" height="30" rx="4"/>
<text class="mono" x="75" y="126" text-anchor="middle">subset</text>
<text class="s m" x="230" y="74">one shared buffer</text>
<rect class="bxw" x="230" y="82" width="50" height="34" rx="0"/>
<text class="mono" x="255" y="104" text-anchor="middle">100</text>
<rect class="bx" x="280" y="82" width="50" height="34" rx="0"/>
<text class="mono" x="305" y="104" text-anchor="middle">2</text>
<rect class="bx" x="330" y="82" width="50" height="34" rx="0"/>
<text class="mono" x="355" y="104" text-anchor="middle">3</text>
<path class="ln" d="M130,81 L226,93" marker-end="url(#d157a1)"/>
<path class="ln" d="M130,121 L226,108" marker-end="url(#d157a1)"/>
<text class="s wa" x="230" y="138">df sees 100 too</text>
<line class="gr" x1="20" y1="156" x2="460" y2="156"/>
<text class="h" x="20" y="182">With CoW (only mode in 3.0)</text>
<rect class="bx" x="20" y="196" width="110" height="30" rx="4"/>
<text class="mono" x="75" y="216" text-anchor="middle">df[&#x27;foo&#x27;]</text>
<rect class="bx" x="20" y="250" width="110" height="30" rx="4"/>
<text class="mono" x="75" y="270" text-anchor="middle">subset</text>
<rect class="bxo" x="230" y="194" width="50" height="34" rx="0"/>
<text class="mono" x="255" y="216" text-anchor="middle">1</text>
<rect class="bx" x="280" y="194" width="50" height="34" rx="0"/>
<text class="mono" x="305" y="216" text-anchor="middle">2</text>
<rect class="bx" x="330" y="194" width="50" height="34" rx="0"/>
<text class="mono" x="355" y="216" text-anchor="middle">3</text>
<rect class="bxw" x="230" y="250" width="50" height="34" rx="0"/>
<text class="mono" x="255" y="272" text-anchor="middle">100</text>
<rect class="bx" x="280" y="250" width="50" height="34" rx="0"/>
<text class="mono" x="305" y="272" text-anchor="middle">2</text>
<rect class="bx" x="330" y="250" width="50" height="34" rx="0"/>
<text class="mono" x="355" y="272" text-anchor="middle">3</text>
<path class="ln" d="M130,211 H226" marker-end="url(#d157a1)"/>
<path class="la" d="M130,265 H226" marker-end="url(#d157a2)"/>
<path class="ln dash" d="M255,228 V246" marker-end="url(#d157a1)"/>
<text class="s m" x="310" y="242">copied on first write</text>
<text class="s ok" x="230" y="304">df unchanged: foo[0] is 1</text>
</svg>
<figcaption>Without CoW one write changes both names; with CoW the write first gives subset its own copy.</figcaption>
</figure>

- "Copy-on-Write is the default and only mode in pandas 3.0. This means that users need to migrate their code to be compliant with CoW rules."
- "In pandas 2.x, a warning mode was available via pd.options.mode.copy_on_write = 'warn'. This option is deprecated in pandas 3.0 and has no effect."

<figure class="dg">
<svg viewBox="0 0 460 200" role="img" aria-label="Timeline. Copy-on-Write was added as opt-in in 1.5, got most optimizations in 2.0 and all in 2.1, and is the only mode in 3.0. The new string dtype was opt-in in 2.3 via infer_string and is the default in 3.0."><title>Timeline. Copy-on-Write was added as opt-in in 1.5, got most optimizations in 2.0 and all in 2.1, and is the only mode in 3.0. The new string dtype was opt-in in 2.3 via infer_string and is the default in 3.0.</title><desc>Both changes were opt-in first; 3.0 made CoW the only mode and the str dtype the default.</desc>
<text class="h" x="20" y="22">From opt-in to only mode</text>
<text class="s m" x="20" y="52">Copy-on-Write</text>
<text class="s m" x="20" y="178">string dtype</text>
<path class="la" d="M30,120 H446"/>
<circle class="fa" cx="50" cy="120" r="5"/>
<text class="mono" x="50" y="144" text-anchor="middle">1.5</text>
<circle class="fa" cx="140" cy="120" r="5"/>
<text class="mono" x="140" y="144" text-anchor="middle">2.0</text>
<circle class="fa" cx="230" cy="120" r="5"/>
<text class="mono" x="230" y="144" text-anchor="middle">2.1</text>
<circle class="fa" cx="320" cy="120" r="5"/>
<text class="mono" x="320" y="144" text-anchor="middle">2.3</text>
<circle class="fa" cx="410" cy="120" r="5"/>
<text class="mono" x="410" y="144" text-anchor="middle">3.0</text>
<text class="s" x="50" y="84" text-anchor="middle">CoW added</text>
<text class="s m" x="50" y="100" text-anchor="middle">opt-in</text>
<text class="s" x="140" y="84" text-anchor="middle">most</text>
<text class="s m" x="140" y="100" text-anchor="middle">speedups</text>
<text class="s" x="230" y="84" text-anchor="middle">all</text>
<text class="s m" x="230" y="100" text-anchor="middle">speedups</text>
<text class="s ok" x="410" y="84" text-anchor="middle">only mode</text>
<text class="s m" x="410" y="100" text-anchor="middle">no switch</text>
<text class="s" x="320" y="170" text-anchor="middle">infer_string</text>
<text class="s m" x="320" y="186" text-anchor="middle">opt-in</text>
<text class="s ok" x="410" y="170" text-anchor="middle">str dtype</text>
<text class="s m" x="410" y="186" text-anchor="middle">default</text>
</svg>
<figcaption>Both changes were opt-in first; 3.0 made CoW the only mode and the str dtype the default.</figcaption>
</figure>

- Chained assignment will never work: `df['foo'][df['bar'] > 5] = 100` — use `df.loc[df['bar'] > 5, 'foo'] = 100`.
- Read-only NumPy arrays: `ser.to_numpy()` returns read-only; `arr[0,0] = 100` → ValueError. Making it writeable circumvents CoW.
- Only one pandas object is updated at once: "This is not possible anymore with CoW, since the CoW rules explicitly forbid this." `df['foo'].replace(1, 5, inplace=True)` on the original frame — a different alternative: `df["foo"] = df["foo"].replace(1, 5)`.
- "Attributes set on a selected column do not persist": "Selecting a column now returns a new Series object each time rather than a cached one."
- "Constructors now copy NumPy arrays by default... You can set copy=False to avoid this copy."
- "CoW means that any DataFrame or Series derived from another in any way always behaves as a copy." The reset_index example — lazy copy, only the changed rows are copied when modified.
- "Creating multiple references keeps unnecessary references alive and thus will hurt performance with Copy-on-Write."
- "A new lazy copy mechanism that defers the copy until the object in question is modified and only if this object shares data with another object. This mechanism was added to methods that don't require a copy of the underlying data. Popular examples are DataFrame.drop() for axis=1 and DataFrame.rename()."
- "These methods return views when Copy-on-Write is enabled, which provides a significant performance improvement compared to the regular execution."

<figure class="dg">
<svg viewBox="0 0 460 302" role="img" aria-label="Top: df2 equals df.reset_index keeps df alive, both share the data, so a write to df2 must copy first. Bottom: rebinding df to df.reset_index drops the old df, only one owner is left, so a write needs no copy."><title>Top: df2 equals df.reset_index keeps df alive, both share the data, so a write to df2 must copy first. Bottom: rebinding df to df.reset_index drops the old df, only one owner is left, so a write needs no copy.</title><desc>A lazy copy shares data until a write; it only has to copy if another live object still shares that data.</desc>
<defs><marker id="d157c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d157c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Lazy copy: who still holds the data?</text>
<text class="s mono" x="20" y="48">df2 = df.reset_index(drop=True)</text>
<rect class="bx" x="20" y="58" width="70" height="28" rx="4"/>
<text class="mono" x="55" y="77" text-anchor="middle">df</text>
<rect class="bx" x="20" y="94" width="70" height="28" rx="4"/>
<text class="mono" x="55" y="113" text-anchor="middle">df2</text>
<rect class="bxa" x="150" y="72" width="110" height="36" rx="4"/>
<text class="s" x="205" y="95" text-anchor="middle">shared data</text>
<path class="ln" d="M90,72 L146,84" marker-end="url(#d157c1)"/>
<path class="ln" d="M90,108 L146,97" marker-end="url(#d157c1)"/>
<path class="ln" d="M260,90 H296" marker-end="url(#d157c1)"/>
<rect class="bxw" x="300" y="68" width="140" height="44" rx="4"/>
<text x="370" y="87" text-anchor="middle">write to df2</text>
<text class="s wa" x="370" y="104" text-anchor="middle">must copy first</text>
<line class="gr" x1="20" y1="140" x2="440" y2="140"/>
<text class="s mono" x="20" y="166">df = df.reset_index(drop=True)</text>
<rect class="bx dash" x="20" y="176" width="70" height="28" rx="4"/>
<text class="s m" x="55" y="195" text-anchor="middle">old df</text>
<rect class="bx" x="20" y="212" width="70" height="28" rx="4"/>
<text class="mono" x="55" y="231" text-anchor="middle">df</text>
<rect class="bxa" x="150" y="190" width="110" height="36" rx="4"/>
<text class="s" x="205" y="213" text-anchor="middle">data</text>
<path class="ln dash" d="M90,190 L146,202"/>
<path class="ln" d="M90,226 L146,215" marker-end="url(#d157c1)"/>
<path class="lo" d="M260,208 H296" marker-end="url(#d157c2)"/>
<rect class="bxo" x="300" y="186" width="140" height="44" rx="4"/>
<text x="370" y="205" text-anchor="middle">write to df</text>
<text class="s ok" x="370" y="222" text-anchor="middle">no copy needed</text>
<text class="s m" x="20" y="268">old name gone: only one owner left</text>
<text class="s wa" x="20" y="290">extra names keep data shared and force copies</text>
</svg>
<figcaption>A lazy copy shares data until a write; it only has to copy if another live object still shares that data.</figcaption>
</figure>

- New string dtype: 3.0 uses pyarrow under the hood; 2.3 opt-in via `pd.options.future.infer_string = True`; missing sentinel is always NaN; `ser.dtype == "object"` is false; setitem non-string raises; `Series.values` returns ArrowStringArray; `astype(str)` preserves missing.

### Source 2: https://pandas.pydata.org/docs/whatsnew/v2.0.0.html
**URL:** https://pandas.pydata.org/docs/whatsnew/v2.0.0.html
- "A new lazy copy mechanism that defers the copy until the object in question is modified was added to the methods listed in Copy-on-Write optimizations. These methods return views when Copy-on-Write is enabled."
- "Accessing a single column of a DataFrame as a Series (e.g. df['col']) now always returns a new object every time it is constructed when Copy-on-Write is enabled (not returning multiple times an identical, cached Series object)."
- Lazy-copy in Series/DataFrame constructors with copy=False.
- "The DataFrame and Series constructors, when constructing from a NumPy array, will now copy the array by default to avoid mutating the DataFrame/Series when mutating the array. Specify copy=False to get the old behavior."
- "Trying to set values using chained assignment (for example, df['a'][1:3] = 0) will now always raise a warning when Copy-on-Write is enabled."
- "Copy-on-Write can be enabled through one of: pd.set_option('mode.copy_on_write', True) or pd.options.mode.copy_on_write = True."
- "Alternatively, copy on write can be enabled locally through: with pd.option_context("mode.copy_on_write", True): ..."

### Source 3: https://pandas.pydata.org/docs/user_guide/basics.html
**URL:** https://pandas.pydata.org/docs/user_guide/basics.html
- "When your DataFrame contains homogeneous data, the ndarray can actually be modified in-place, and the changes will be reflected in the data structure." — the old view behavior CoW removed.
- "If a DataFrame contains a mixture of data types, this will not be the case."
- "DataFrame.values ... may involve copying data and coercing values to a common dtype, a relatively expensive operation."
- "Series.values may return a NumPy array or the extension array" — the deprecation path to `.array` and `.to_numpy()`.

## The single fact
**CoW: 1.5.0 → 2.0 optimizes → 3.0 is the only mode. Every derived object is a copy, `to_numpy()` is read-only, chained assignment never works, and the old "homogeneous → in-place" note was the first thing it removed.**

## Source list
1. `migration.md` — the full history, rules, migration classes (chained assignment, read-only arrays, one-object, attrs, constructor copy), lazy-copy optimizations, new string dtype
2. `whatsnew2.md` — the 2.0 changes: lazy copy, df["col"] new-object, constructor rules, chained-assignment warning, enable options
3. `basics.md` — the pre-CoW view note ("homogeneous data can be modified in-place"), .array/to_numpy deprecation
