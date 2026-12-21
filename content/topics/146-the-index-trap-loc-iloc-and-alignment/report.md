# 146 — The Index Trap — loc, iloc, and Alignment

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
The index trap lives in the label-vs-position distinction: `.loc` is label-based (integers are labels, not positions), `.iloc` is integer position-based, and pandas aligns all axes when setting anything from `.loc`. The trap: `df.loc[:, ['B','A']] = df[['A','B']]` is a no-op — the labels B and A map back to B and A on the left, so A and B swap names back. The swap only happens with `.to_numpy()` (raw values, no labels). `.iloc` assignment does not align (positional semantics). The same label-vs-value logic governs the `in` operator, which tests membership in the index/labels (not in the values) and in a DataFrame tests the column axis, and boolean truthiness, which is ambiguous — use `any()`/`all()`.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/indexing.html — Indexing and selecting data
**URL:** https://pandas.pydata.org/docs/user_guide/indexing.html
- "`loc` is primarily label based, but may also be used with a boolean array. `.loc` will raise `KeyError` when the items are not found." Inputs: single label, list of labels, slice with labels (start and stop both included), boolean array, callable.
- "`iloc` is primarily integer position based (from `0` to `length-1` of the axis)... a slice object with ints `1:7`... will raise `IndexError` if a requested indexer is out-of-bounds (this conforms with Python/NumPy slice semantics)."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A Series with values 10, 20, 30, 40 at positions 0 to 3 and labels 3, 0, 2, 1. s.loc[0] finds label 0 and returns 20. s.iloc[0] finds position 0 and returns 10. s.loc[3:2] returns 10, 20, 30 with the stop included; s.iloc[0:2] returns 10, 20 with the stop left out."><title>A Series with values 10, 20, 30, 40 at positions 0 to 3 and labels 3, 0, 2, 1. s.loc[0] finds label 0 and returns 20. s.iloc[0] finds position 0 and returns 10. s.loc[3:2] returns 10, 20, 30 with the stop included; s.iloc[0:2] returns 10, 20 with the stop left out.</title><desc>loc reads the label row, iloc reads the position row; a loc slice keeps its stop label, an iloc slice drops its stop position.</desc>
<text class="s mono" x="20" y="22">s = pd.Series([10,20,30,40], index=[3,0,2,1])</text>
<text class="s m" x="150" y="83" text-anchor="end">position</text>
<rect class="bx" x="160" y="64" width="66" height="30"/>
<text class="mono m" x="193" y="84.04" text-anchor="middle">0</text>
<rect class="bx" x="226" y="64" width="66" height="30"/>
<text class="mono m" x="259" y="84.04" text-anchor="middle">1</text>
<rect class="bx" x="292" y="64" width="66" height="30"/>
<text class="mono m" x="325" y="84.04" text-anchor="middle">2</text>
<rect class="bx" x="358" y="64" width="66" height="30"/>
<text class="mono m" x="391" y="84.04" text-anchor="middle">3</text>
<text class="s m" x="150" y="113" text-anchor="end">label</text>
<rect class="bxa" x="160" y="94" width="66" height="30"/>
<text class="mono ac" x="193" y="114.04" text-anchor="middle">3</text>
<rect class="bxa" x="226" y="94" width="66" height="30"/>
<text class="mono ac" x="259" y="114.04" text-anchor="middle">0</text>
<rect class="bxa" x="292" y="94" width="66" height="30"/>
<text class="mono ac" x="325" y="114.04" text-anchor="middle">2</text>
<rect class="bxa" x="358" y="94" width="66" height="30"/>
<text class="mono ac" x="391" y="114.04" text-anchor="middle">1</text>
<text class="s m" x="150" y="143" text-anchor="end">value</text>
<rect class="bx" x="160" y="124" width="66" height="30"/>
<text class="mono" x="193" y="144.04" text-anchor="middle">10</text>
<rect class="bx" x="226" y="124" width="66" height="30"/>
<text class="mono" x="259" y="144.04" text-anchor="middle">20</text>
<rect class="bx" x="292" y="124" width="66" height="30"/>
<text class="mono" x="325" y="144.04" text-anchor="middle">30</text>
<rect class="bx" x="358" y="124" width="66" height="30"/>
<text class="mono" x="391" y="144.04" text-anchor="middle">40</text>
<rect class="bxa" x="229" y="97" width="60" height="24" rx="3"/>
<text class="mono ac" x="259" y="114" text-anchor="middle">0</text>
<path class="la" d="M259.0,62 V48"/>
<text class="s mono ac" x="267" y="52">s.loc[0] → 20</text>
<path class="ln" d="M193.0,62 V48"/>
<text class="s mono" x="185" y="52" text-anchor="end">s.iloc[0] → 10</text>
<path class="la" d="M163,168 V176 H355 V168"/>
<text class="s mono ac" x="259" y="194" text-anchor="middle">s.loc[3:2] → 10, 20, 30</text>
<text class="s m" x="259" y="210" text-anchor="middle">labels 3 to 2, stop included</text>
<path class="ln" d="M163,232 V240 H289 V232"/>
<text class="s mono" x="226" y="258" text-anchor="middle">s.iloc[0:2] → 10, 20</text>
<text class="s m" x="226" y="274" text-anchor="middle">positions 0 and 1, stop left out</text>
</svg>
<figcaption>loc reads the label row, iloc reads the position row; a loc slice keeps its stop label, an iloc slice drops its stop position.</figcaption>
</figure>

- "Warning: pandas aligns all AXES when setting `Series` and `DataFrame` from `.loc`... `df.loc[:, ['B', 'A']] = df[['A', 'B']]`" leaves df unchanged.
- "The correct way to swap column values is by using raw values: `df.loc[:, ['B', 'A']] = df[['A', 'B']].to_numpy()`."
- "pandas does not align AXES when setting `Series` and `DataFrame` from `.iloc` because `.iloc` operates by position. `df.iloc[:, [1, 0]] = df[['A', 'B']]` DOES modify df."

<figure class="dg">
<svg viewBox="0 0 480 370" role="img" aria-label="Top: df.loc[:, [B, A]] = df[[A, B]] matches columns by label, so A goes back to A and B to B and df stays A = 1, 2 and B = 3, 4. Bottom: with .to_numpy() or with .iloc the values go by position, so the first source column lands in B and df becomes A = 3, 4 and B = 1, 2."><title>Top: df.loc[:, [B, A]] = df[[A, B]] matches columns by label, so A goes back to A and B to B and df stays A = 1, 2 and B = 3, 4. Bottom: with .to_numpy() or with .iloc the values go by position, so the first source column lands in B and df becomes A = 3, 4 and B = 1, 2.</title><desc>By label each column goes back to its own name and nothing moves; by position the values really swap.</desc>
<defs><marker id="d145bw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d145bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d145bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="20">df.loc[:, ['B','A']] = df[['A','B']]</text>
<rect class="bxa" x="20" y="76" width="44" height="24"/>
<text class="ac" x="42" y="93.04" text-anchor="middle">A</text>
<rect class="bx" x="20" y="100" width="44" height="24"/>
<text class="mono" x="42" y="117.04" text-anchor="middle">1</text>
<rect class="bx" x="20" y="124" width="44" height="24"/>
<text class="mono" x="42" y="141.04" text-anchor="middle">2</text>
<rect class="bxa" x="64" y="76" width="44" height="24"/>
<text class="ac" x="86" y="93.04" text-anchor="middle">B</text>
<rect class="bx" x="64" y="100" width="44" height="24"/>
<text class="mono" x="86" y="117.04" text-anchor="middle">3</text>
<rect class="bx" x="64" y="124" width="44" height="24"/>
<text class="mono" x="86" y="141.04" text-anchor="middle">4</text>
<rect class="bxa" x="210" y="76" width="44" height="24"/>
<text class="ac" x="232" y="93.04" text-anchor="middle">B</text>
<rect class="bx" x="210" y="100" width="44" height="24"/>
<rect class="bx" x="210" y="124" width="44" height="24"/>
<rect class="bxa" x="254" y="76" width="44" height="24"/>
<text class="ac" x="276" y="93.04" text-anchor="middle">A</text>
<rect class="bx" x="254" y="100" width="44" height="24"/>
<rect class="bx" x="254" y="124" width="44" height="24"/>
<path class="lw" d="M42,74 C42,38 276,38 276,72" marker-end="url(#d145bw)"/>
<path class="lw" d="M86,74 C86,52 232,52 232,72" marker-end="url(#d145bw)"/>
<text class="s wa" x="159" y="128" text-anchor="middle">A→A, B→B</text>
<rect class="bxa" x="360" y="76" width="44" height="24"/>
<text class="ac" x="382" y="93.04" text-anchor="middle">A</text>
<rect class="bxw" x="360" y="100" width="44" height="24"/>
<text class="mono" x="382" y="117.04" text-anchor="middle">1</text>
<rect class="bxw" x="360" y="124" width="44" height="24"/>
<text class="mono" x="382" y="141.04" text-anchor="middle">2</text>
<rect class="bxa" x="404" y="76" width="44" height="24"/>
<text class="ac" x="426" y="93.04" text-anchor="middle">B</text>
<rect class="bxw" x="404" y="100" width="44" height="24"/>
<text class="mono" x="426" y="117.04" text-anchor="middle">3</text>
<rect class="bxw" x="404" y="124" width="44" height="24"/>
<text class="mono" x="426" y="141.04" text-anchor="middle">4</text>
<path class="ln" d="M302,124 H356" marker-end="url(#d145bn)"/>
<text class="s m" x="64" y="166" text-anchor="middle">source</text>
<text class="s m" x="254" y="166" text-anchor="middle">target</text>
<text class="s wa" x="404" y="166" text-anchor="middle">no change</text>
<path class="gr" d="M20,176 H460"/>
<text class="s mono" x="20" y="200">... = df[['A','B']].to_numpy()</text>
<text class="s mono" x="20" y="216">df.iloc[:, [1, 0]] = df[['A','B']]</text>
<rect class="bxa" x="20" y="272" width="44" height="24"/>
<text class="ac" x="42" y="289.04" text-anchor="middle">A</text>
<rect class="bx" x="20" y="296" width="44" height="24"/>
<text class="mono" x="42" y="313.04" text-anchor="middle">1</text>
<rect class="bx" x="20" y="320" width="44" height="24"/>
<text class="mono" x="42" y="337.04" text-anchor="middle">2</text>
<rect class="bxa" x="64" y="272" width="44" height="24"/>
<text class="ac" x="86" y="289.04" text-anchor="middle">B</text>
<rect class="bx" x="64" y="296" width="44" height="24"/>
<text class="mono" x="86" y="313.04" text-anchor="middle">3</text>
<rect class="bx" x="64" y="320" width="44" height="24"/>
<text class="mono" x="86" y="337.04" text-anchor="middle">4</text>
<rect class="bxa" x="210" y="272" width="44" height="24"/>
<text class="ac" x="232" y="289.04" text-anchor="middle">B</text>
<rect class="bx" x="210" y="296" width="44" height="24"/>
<rect class="bx" x="210" y="320" width="44" height="24"/>
<rect class="bxa" x="254" y="272" width="44" height="24"/>
<text class="ac" x="276" y="289.04" text-anchor="middle">A</text>
<rect class="bx" x="254" y="296" width="44" height="24"/>
<rect class="bx" x="254" y="320" width="44" height="24"/>
<path class="lo" d="M42,270 C42,252 232,252 232,268" marker-end="url(#d145bo)"/>
<path class="lo" d="M86,270 C86,228 276,228 276,268" marker-end="url(#d145bo)"/>
<text class="s ok" x="159" y="324" text-anchor="middle">A→B, B→A</text>
<rect class="bxa" x="360" y="272" width="44" height="24"/>
<text class="ac" x="382" y="289.04" text-anchor="middle">A</text>
<rect class="bxo" x="360" y="296" width="44" height="24"/>
<text class="mono" x="382" y="313.04" text-anchor="middle">3</text>
<rect class="bxo" x="360" y="320" width="44" height="24"/>
<text class="mono" x="382" y="337.04" text-anchor="middle">4</text>
<rect class="bxa" x="404" y="272" width="44" height="24"/>
<text class="ac" x="426" y="289.04" text-anchor="middle">B</text>
<rect class="bxo" x="404" y="296" width="44" height="24"/>
<text class="mono" x="426" y="313.04" text-anchor="middle">1</text>
<rect class="bxo" x="404" y="320" width="44" height="24"/>
<text class="mono" x="426" y="337.04" text-anchor="middle">2</text>
<path class="ln" d="M302,320 H356" marker-end="url(#d145bn)"/>
<text class="s m" x="64" y="362" text-anchor="middle">source</text>
<text class="s m" x="254" y="362" text-anchor="middle">target</text>
<text class="s ok" x="404" y="362" text-anchor="middle">swapped</text>
</svg>
<figcaption>By label each column goes back to its own name and nothing moves; by position the values really swap.</figcaption>
</figure>

### Source 2: https://pandas.pydata.org/docs/user_guide/gotchas.html — Frequently Asked Questions (FAQ)
**URL:** https://pandas.pydata.org/docs/user_guide/gotchas.html
- "Using the Python `in` operator on a `Series` tests for membership in the **index**, not membership among the values: `2 in s` is False, `'b' in s` is True."
- "For `DataFrame` objects, likewise, `in` applies to the column axis, testing for membership in the list of column names."

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A Series with index a to e and values 0 to 4. The in operator looks only at the index: b in s is True, 2 in s is False even though 2 is a value. For a DataFrame, in looks at the column names."><title>A Series with index a to e and values 0 to 4. The in operator looks only at the index: b in s is True, 2 in s is False even though 2 is a value. For a DataFrame, in looks at the column names.</title><desc>in checks the labels, not the values; on a DataFrame it checks the column names.</desc>
<defs><marker id="d145co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="22">s = pd.Series(range(5), index=list("abcde"))</text>
<text class="s ac" x="220" y="48" text-anchor="middle">index</text>
<text class="s m" x="280" y="48" text-anchor="middle">values</text>
<rect class="bxa" x="190" y="56" width="60" height="30"/>
<text class="mono ac" x="220" y="76.04" text-anchor="middle">a</text>
<rect class="bx" x="250" y="56" width="60" height="30"/>
<text class="mono" x="280" y="76.04" text-anchor="middle">0</text>
<rect class="bxa" x="190" y="86" width="60" height="30"/>
<text class="mono ac" x="220" y="106.04" text-anchor="middle">b</text>
<rect class="bx" x="250" y="86" width="60" height="30"/>
<text class="mono" x="280" y="106.04" text-anchor="middle">1</text>
<rect class="bxa" x="190" y="116" width="60" height="30"/>
<text class="mono ac" x="220" y="136.04" text-anchor="middle">c</text>
<rect class="bx" x="250" y="116" width="60" height="30"/>
<text class="mono" x="280" y="136.04" text-anchor="middle">2</text>
<rect class="bxa" x="190" y="146" width="60" height="30"/>
<text class="mono ac" x="220" y="166.04" text-anchor="middle">d</text>
<rect class="bx" x="250" y="146" width="60" height="30"/>
<text class="mono" x="280" y="166.04" text-anchor="middle">3</text>
<rect class="bxa" x="190" y="176" width="60" height="30"/>
<text class="mono ac" x="220" y="196.04" text-anchor="middle">e</text>
<rect class="bx" x="250" y="176" width="60" height="30"/>
<text class="mono" x="280" y="196.04" text-anchor="middle">4</text>
<rect class="bxa" x="186" y="54" width="68" height="154" rx="6"/>
<rect class="bxo" x="192" y="88" width="56" height="26" rx="3"/>
<text class="mono ok" x="220" y="106" text-anchor="middle">b</text>
<path class="lo" d="M150,101 H182" marker-end="url(#d145co)"/>
<text class="s mono" x="140" y="96" text-anchor="end">'b' in s</text>
<text class="s mono ok" x="140" y="112" text-anchor="end">True</text>
<path class="lw dash" d="M314,131 H340"/>
<text class="s mono" x="346" y="126">2 in s</text>
<text class="s mono wa" x="346" y="142">False</text>
<text class="s m" x="346" y="158">(2 is a value,</text>
<text class="s m" x="346" y="174">not a label)</text>
<text class="s m" x="240" y="232" text-anchor="middle">DataFrame: 'A' in df tests the column names</text>
</svg>
<figcaption>in checks the labels, not the values; on a DataFrame it checks the column names.</figcaption>
</figure>

- "pandas follows the NumPy convention of raising an error when you try to convert something to a `bool`: `if pd.Series([False, True, False]):` raises ValueError: 'The truth value of a Series is ambiguous'."
- "Use `any()`, `all()` or `empty()`" to choose explicitly.

### Source 3: https://pandas.pydata.org/docs/user_guide/dsintro.html — Intro to data structures
**URL:** https://pandas.pydata.org/docs/user_guide/dsintro.html
- "Fundamentally, data alignment is intrinsic. The link between labels and data will not be broken unless done so explicitly by you."
- "Data alignment between DataFrame objects automatically align on both the columns and the index (row labels). Again, the resulting object will have the union of the column and row labels."
- "DataFrame is not intended to work exactly like a 2-dimensional NumPy ndarray."

## The single fact
**loc aligns by label (so label-position assignment is a no-op), iloc aligns by position (so it works), and the alignment axiom itself is the reason the trap exists.**

## Source list
1. `pandas-indexing.md` — loc/iloc semantics, alignment warnings, .to_numpy() swap
2. `pandas-gotchas-index.md` — `in` tests index membership, truthiness ambiguity
3. `pandas-dsintro-alignment.md` — data alignment is intrinsic
