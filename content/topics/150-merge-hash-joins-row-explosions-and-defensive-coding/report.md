# 150 — Merge — Hash Joins, Row Explosions, and Defensive Coding

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Merge from SQL theory and back: `pd.merge` implements the SQL joins — inner, left, right, outer, and cross — plus `join()` (table alignment on labels) and `concat()` (row-plus-column stacking). A many-to-many join on duplicated keys explodes to the Cartesian product of the rows, which the docs warn "significantly increase the dimensions of the result and can cause a memory overflow." Defensive coding: `validate=` declares the expected key relationship (`one_to_one`, `one_to_many`, `many_to_one`, `many_to_many`) before the join runs, and `indicator=True` appends a `_merge` column (`left_only`, `right_only`, `both`) reporting where each row came from. Under the hood, the merge is a hash join: build the hash table on the smaller relation, probe the other.

## Deep reads

### Source 1: https://pandas.pydata.org/docs/user_guide/merging.html — Joined: merge types, how, Cartesian product
**URL:** https://pandas.pydata.org/docs/user_guide/merging.html
- "`merge()` performs join operations similar to relational databases like SQL."
- "one-to-one: joining two DataFrame objects on their indexes which must contain unique values. many-to-one: joining a unique index to one or more columns in a different DataFrame. many-to-many: joining columns on columns."
- "For a many-to-many join, if a key combination appears more than once in both tables, the DataFrame will have the Cartesian product of the associated data."
- The `how` table: "left — LEFT OUTER JOIN — Use keys from left frame only; right — RIGHT OUTER JOIN — Use keys from right frame only; outer — FULL OUTER JOIN — Use union of keys from both frames; inner — INNER JOIN — Use intersection of keys from both frames; cross — CROSS JOIN — Create the cartesian product of rows of both frames."

<figure class="dg">
<svg viewBox="0 0 490 290" role="img" aria-label="Left frame L has keys K0, K1, K2 and right frame R has K1, K2, K3. inner keeps K1, K2. left keeps K0, K1, K2. right keeps K1, K2, K3. outer keeps all four; with indicator=True the _merge column says left_only for K0, both for K1 and K2, right_only for K3. cross makes 3 times 3 = 9 rows."><title>Left frame L has keys K0, K1, K2 and right frame R has K1, K2, K3. inner keeps K1, K2. left keeps K0, K1, K2. right keeps K1, K2, K3. outer keeps all four; with indicator=True the _merge column says left_only for K0, both for K1 and K2, right_only for K3. cross makes 3 times 3 = 9 rows.</title><desc>Each how= keeps a different set of keys; indicator=True labels where each outer row came from.</desc>
<text class="s mono" x="20" y="22">pd.merge(left, right, on='key', how=...)</text>
<text class="s m" x="42" y="54" text-anchor="middle">L</text>
<text class="s m" x="90" y="54" text-anchor="middle">R</text>
<rect class="bx" x="20" y="64" width="44" height="24"/>
<text class="s mono" x="42" y="80.32" text-anchor="middle">K0</text>
<rect class="bx" x="20" y="92" width="44" height="24"/>
<text class="s mono" x="42" y="108.32" text-anchor="middle">K1</text>
<rect class="bx" x="68" y="92" width="44" height="24"/>
<text class="s mono" x="90" y="108.32" text-anchor="middle">K1</text>
<rect class="bx" x="20" y="120" width="44" height="24"/>
<text class="s mono" x="42" y="136.32" text-anchor="middle">K2</text>
<rect class="bx" x="68" y="120" width="44" height="24"/>
<text class="s mono" x="90" y="136.32" text-anchor="middle">K2</text>
<rect class="bx" x="68" y="148" width="44" height="24"/>
<text class="s mono" x="90" y="164.32" text-anchor="middle">K3</text>
<text class="mono ac" x="158" y="54" text-anchor="middle">inner</text>
<rect class="bx dash" x="132" y="64" width="52" height="24"/>
<rect class="bxa" x="132" y="92" width="52" height="24"/>
<text class="s mono" x="158" y="108.32" text-anchor="middle">K1</text>
<rect class="bxa" x="132" y="120" width="52" height="24"/>
<text class="s mono" x="158" y="136.32" text-anchor="middle">K2</text>
<rect class="bx dash" x="132" y="148" width="52" height="24"/>
<text class="mono ac" x="216" y="54" text-anchor="middle">left</text>
<rect class="bxa" x="190" y="64" width="52" height="24"/>
<text class="s mono" x="216" y="80.32" text-anchor="middle">K0</text>
<rect class="bxa" x="190" y="92" width="52" height="24"/>
<text class="s mono" x="216" y="108.32" text-anchor="middle">K1</text>
<rect class="bxa" x="190" y="120" width="52" height="24"/>
<text class="s mono" x="216" y="136.32" text-anchor="middle">K2</text>
<rect class="bx dash" x="190" y="148" width="52" height="24"/>
<text class="mono ac" x="274" y="54" text-anchor="middle">right</text>
<rect class="bx dash" x="248" y="64" width="52" height="24"/>
<rect class="bxa" x="248" y="92" width="52" height="24"/>
<text class="s mono" x="274" y="108.32" text-anchor="middle">K1</text>
<rect class="bxa" x="248" y="120" width="52" height="24"/>
<text class="s mono" x="274" y="136.32" text-anchor="middle">K2</text>
<rect class="bxa" x="248" y="148" width="52" height="24"/>
<text class="s mono" x="274" y="164.32" text-anchor="middle">K3</text>
<text class="mono ac" x="332" y="54" text-anchor="middle">outer</text>
<rect class="bxa" x="306" y="64" width="52" height="24"/>
<text class="s mono" x="332" y="80.32" text-anchor="middle">K0</text>
<rect class="bxa" x="306" y="92" width="52" height="24"/>
<text class="s mono" x="332" y="108.32" text-anchor="middle">K1</text>
<rect class="bxa" x="306" y="120" width="52" height="24"/>
<text class="s mono" x="332" y="136.32" text-anchor="middle">K2</text>
<rect class="bxa" x="306" y="148" width="52" height="24"/>
<text class="s mono" x="332" y="164.32" text-anchor="middle">K3</text>
<text class="s mono ok" x="446" y="54" text-anchor="middle">_merge</text>
<rect class="bxo" x="406" y="64" width="80" height="24"/>
<text class="s mono" x="446" y="80.32" text-anchor="middle">left_only</text>
<rect class="bxo" x="406" y="92" width="80" height="24"/>
<text class="s mono" x="446" y="108.32" text-anchor="middle">both</text>
<rect class="bxo" x="406" y="120" width="80" height="24"/>
<text class="s mono" x="446" y="136.32" text-anchor="middle">both</text>
<rect class="bxo" x="406" y="148" width="80" height="24"/>
<text class="s mono" x="446" y="164.32" text-anchor="middle">right_only</text>
<path class="gr" d="M110,184 H486"/>
<text class="s" x="20" y="210">how='cross': every left row × every right row</text>
<text class="s m" x="20" y="230">3 × 3 = 9 rows, keys not compared</text>
<text class="s m" x="20" y="258">dashed slot = key not in the result</text>
</svg>
<figcaption>Each how= keeps a different set of keys; indicator=True labels where each outer row came from.</figcaption>
</figure>

- "When joining columns on columns, potentially a many-to-many join, any indexes on the passed DataFrame objects will be discarded."
- The suffix example: `pd.merge(left, right, on="k")` on an overlapping value column `v` produces `v_x` and `v_y` columns.
- "Note: Merging on duplicate keys significantly increase the dimensions of the result and can cause a memory overflow."

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Left has two rows with key a and right has three rows with key a. A merge on that key pairs every left row with every right row: 2 times 3 = 6 rows. With validate=one_to_one the key check runs first and raises MergeError instead."><title>Left has two rows with key a and right has three rows with key a. A merge on that key pairs every left row with every right row: 2 times 3 = 6 rows. With validate=one_to_one the key check runs first and raises MergeError instead.</title><desc>Duplicate keys on both sides multiply: 2 rows × 3 rows give 6; validate= checks the keys before the join can blow up.</desc>
<defs><marker id="d149bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Many-to-many: rows multiply</text>
<rect class="bxa" x="30" y="85" width="80" height="30" rx="4"/>
<text class="s mono" x="70" y="104.32" text-anchor="middle">a: L1</text>
<rect class="bxa" x="30" y="135" width="80" height="30" rx="4"/>
<text class="s mono" x="70" y="154.32" text-anchor="middle">a: L2</text>
<rect class="bx" x="370" y="60" width="80" height="30" rx="4"/>
<text class="s mono" x="410" y="79.32" text-anchor="middle">a: R1</text>
<rect class="bx" x="370" y="110" width="80" height="30" rx="4"/>
<text class="s mono" x="410" y="129.32" text-anchor="middle">a: R2</text>
<rect class="bx" x="370" y="160" width="80" height="30" rx="4"/>
<text class="s mono" x="410" y="179.32" text-anchor="middle">a: R3</text>
<path class="lw" d="M112,100 L368,75"/>
<path class="lw" d="M112,100 L368,125"/>
<path class="lw" d="M112,100 L368,175"/>
<path class="lw" d="M112,150 L368,75"/>
<path class="lw" d="M112,150 L368,125"/>
<path class="lw" d="M112,150 L368,175"/>
<text class="s m" x="70" y="52" text-anchor="middle">left</text>
<text class="s m" x="410" y="50" text-anchor="middle">right</text>
<text class="wa" x="240" y="216" text-anchor="middle">2 × 3 = 6 result rows</text>
<text class="s m" x="240" y="234" text-anchor="middle">(n × m grows fast: memory overflow)</text>
<path class="gr" d="M20,252 H460"/>
<rect class="bxo" x="30" y="266" width="190" height="46" rx="4"/>
<text class="s mono" x="125" y="284" text-anchor="middle">validate='one_to_one'</text>
<text class="s ok" x="125" y="302" text-anchor="middle">checked before join</text>
<path class="lo" d="M222,289 H262" marker-end="url(#d149bo)"/>
<rect class="bxw" x="264" y="266" width="190" height="46" rx="4"/>
<text class="mono wa" x="359" y="284" text-anchor="middle">MergeError</text>
<text class="s" x="359" y="302" text-anchor="middle">keys not unique</text>
</svg>
<figcaption>Duplicate keys on both sides multiply: 2 rows × 3 rows give 6; validate= checks the keys before the join can blow up.</figcaption>
</figure>

### Source 2: https://pandas.pydata.org/docs/user_guide/merging.html — validate + indicator
**URL:** https://pandas.pydata.org/docs/user_guide/merging.html
- "The `validate` argument checks whether the uniqueness of merge keys. Key uniqueness is checked before merge operations and can protect against memory overflows and unexpected key duplication."
- "`pd.merge(left, right, on="B", how="outer", validate="one_to_one")`" raises `MergeError: Merge keys are not unique in right dataset; not a one-to-one merge`.
- "If the user is aware of the duplicates in the right DataFrame, one can use `validate='one_to_many'`, which will not raise an exception."
- "`indicator=True` makes `merge` add a Categorical-type column called `_merge` taking values: `left_only`, `right_only`, `both`."
- Example: `pd.merge(df1, df2, on="col1", how="outer", indicator=True)` produces `left_only`, `both`, `right_only` rows with NaN where the key is not in the other frame.

### Source 3: https://en.wikipedia.org/wiki/Hash_join — The hash join algorithm
**URL:** https://en.wikipedia.org/wiki/Hash_join
- "A hash join is a type of join algorithm implemented by database server, using hashing — placing data into hash tables, as a part of the join process."
- "It is more efficient when the IN table is larger than the FROM table."
- "This algorithm then loads pairs of partitions into memory, builds a hash table for the smaller partitioned relation, and probes the other relation for matches with the current hash table. Because the partitions were formed by hashing on the join key, it must be the case that any join output tuples come from the same pair of partitions."

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Hash join in two phases. Build: each row of the smaller table is put in a hash table under its join key. Probe: each row of the larger table hashes its key and looks it up; a hit gives an output row, a miss gives nothing in an inner join."><title>Hash join in two phases. Build: each row of the smaller table is put in a hash table under its join key. Probe: each row of the larger table hashes its key and looks it up; a hit gives an output row, a miss gives nothing in an inner join.</title><desc>The textbook hash join: build a hash table on the smaller table, then probe it once per row of the larger one.</desc>
<defs><marker id="d149ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d149cn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d149cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d149co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Hash join: build, then probe</text>
<text class="s ac" x="20" y="46">1. build (smaller table)</text>
<rect class="bxa" x="30" y="58" width="60" height="26"/>
<text class="s mono" x="60" y="75.32" text-anchor="middle">K1</text>
<rect class="bxa" x="30" y="88" width="60" height="26"/>
<text class="s mono" x="60" y="105.32" text-anchor="middle">K2</text>
<rect class="bxa" x="30" y="118" width="60" height="26"/>
<text class="s mono" x="60" y="135.32" text-anchor="middle">K3</text>
<rect class="bx" x="230" y="58" width="130" height="86" rx="4"/>
<text class="s m" x="295" y="52" text-anchor="middle">hash table</text>
<rect class="bxa" x="240" y="64" width="110" height="22"/>
<text class="s mono" x="295" y="79.32" text-anchor="middle">K1 → row</text>
<path class="la" d="M92,71 C160,71 170,75 238,75" marker-end="url(#d149ca)"/>
<rect class="bxa" x="240" y="90" width="110" height="22"/>
<text class="s mono" x="295" y="105.32" text-anchor="middle">K2 → row</text>
<path class="la" d="M92,101 C160,101 170,101 238,101" marker-end="url(#d149ca)"/>
<rect class="bxa" x="240" y="116" width="110" height="22"/>
<text class="s mono" x="295" y="131.32" text-anchor="middle">K3 → row</text>
<path class="la" d="M92,131 C160,131 170,127 238,127" marker-end="url(#d149ca)"/>
<text class="s mono m" x="160" y="160" text-anchor="middle">hash(key)</text>
<path class="gr" d="M20,174 H460"/>
<text class="s" x="20" y="198">2. probe (larger table)</text>
<rect class="bx" x="30" y="210" width="60" height="26"/>
<text class="s mono" x="60" y="227.32" text-anchor="middle">K0</text>
<path class="ln" d="M92,223 H160" marker-end="url(#d149cn)"/>
<text class="s m" x="166" y="227">look up</text>
<path class="lw" d="M226,223 H262" marker-end="url(#d149cw)"/>
<rect class="bxw" x="264" y="210" width="140" height="26"/>
<text class="s" x="334" y="227.32" text-anchor="middle">miss: no row</text>
<rect class="bx" x="30" y="240" width="60" height="26"/>
<text class="s mono" x="60" y="257.32" text-anchor="middle">K1</text>
<path class="ln" d="M92,253 H160" marker-end="url(#d149cn)"/>
<text class="s m" x="166" y="257">look up</text>
<path class="lo" d="M226,253 H262" marker-end="url(#d149co)"/>
<rect class="bxo" x="264" y="240" width="140" height="26"/>
<text class="s" x="334" y="257.32" text-anchor="middle">hit: emit K1 pair</text>
<rect class="bx" x="30" y="270" width="60" height="26"/>
<text class="s mono" x="60" y="287.32" text-anchor="middle">K2</text>
<path class="ln" d="M92,283 H160" marker-end="url(#d149cn)"/>
<text class="s m" x="166" y="287">look up</text>
<path class="lo" d="M226,283 H262" marker-end="url(#d149co)"/>
<rect class="bxo" x="264" y="270" width="140" height="26"/>
<text class="s" x="334" y="287.32" text-anchor="middle">hit: emit K2 pair</text>
<rect class="bx" x="30" y="300" width="60" height="26"/>
<text class="s mono" x="60" y="317.32" text-anchor="middle">K1</text>
<path class="ln" d="M92,313 H160" marker-end="url(#d149cn)"/>
<text class="s m" x="166" y="317">look up</text>
<path class="lo" d="M226,313 H262" marker-end="url(#d149co)"/>
<rect class="bxo" x="264" y="300" width="140" height="26"/>
<text class="s" x="334" y="317.32" text-anchor="middle">hit: emit K1 pair</text>
<text class="s m" x="20" y="342">each larger row costs one lookup</text>
</svg>
<figcaption>The textbook hash join: build a hash table on the smaller table, then probe it once per row of the larger one.</figcaption>
</figure>

## The single fact
**Merge implements the SQL joins with a hash-join model (build/probe); a many-to-many join explodes to a Cartesian product; `validate` and `indicator` are the two defensive guards.**

## Source list
1. `pandas-merging-join-types.md` — join types, `how`, Cartesian product
2. `pandas-merging-validate.md` — validate + indicator
3. `wikipedia-hash-join.md` — the two-phase hash join algorithm
