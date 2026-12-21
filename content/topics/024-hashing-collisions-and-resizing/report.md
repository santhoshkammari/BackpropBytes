# 024 — Hashing, collisions, and resizing

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Hashing in Python is one protocol, two different algorithms in one assignment: `str`/`bytes` use SipHash24 (salted, per-process, cryptographic) while `int` hashes by value (unsalted, mathematically regular). Collisions are resolved by perturbation probing (`i = i*5 + 1 + perturb` with `perturb >>= 5`), keeping the load factor under 2/3. Hashing attacks are why Python's hash is randomized since 3.4.

---

## Deep reads

### Source 1: Tim Peters in `dictobject.c` — perturbation probing (the canonical source)
**URL:** https://github.com/python/cpython/blob/main/Objects/dictobject.c

- **The main subtlety:** Python's most important hash functions (ints) are very regular. `hash(i)` for `i` in range(4) is `[0, 1, 2, 3]`.
- Taking the last `i` bits as the initial index is extremely fast with no collisions for contiguous ranges. But `hash(j << 16)` for j in range(20000) all map to the same bucket in a 2**15 table. "Cater to unusual cases should not slow usual ones."
- **Collision resolution recurrence:** `j = ((5*j) + 1) mod 2**i`. This generates each int in range(2**i) exactly once. Starting from 5 in a table of size 8: 0 → 1 → 6 → 7 → 4 → 5 → 2 → 3 → 0.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A table of 8 slots. With j = (5 times j plus 1) mod 8 and j starting at 0, the probe visits 0, 1, 6, 7, 4, 5, 2, 3 and then returns to 0: every slot exactly once."><title>A table of 8 slots. With j = (5 times j plus 1) mod 8 and j starting at 0, the probe visits 0, 1, 6, 7, 4, 5, 2, 3 and then returns to 0: every slot exactly once.</title><desc>Starting at slot 0, the 5·j + 1 rule walks through all 8 slots before it repeats, so an empty slot is always found.</desc>
<defs><marker id="d030a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d030b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="20" y="24">j = (5·j + 1) mod 8</text><text class="s m" x="460" y="24" text-anchor="end">table of 8 slots</text>
<rect class="bxa" x="40" y="120" width="44" height="40" rx="4"/><text class="mono" x="62" y="145" text-anchor="middle">0</text>
<rect class="bx" x="92" y="120" width="44" height="40" rx="4"/><text class="mono" x="114" y="145" text-anchor="middle">1</text>
<rect class="bx" x="144" y="120" width="44" height="40" rx="4"/><text class="mono" x="166" y="145" text-anchor="middle">2</text>
<rect class="bx" x="196" y="120" width="44" height="40" rx="4"/><text class="mono" x="218" y="145" text-anchor="middle">3</text>
<rect class="bx" x="248" y="120" width="44" height="40" rx="4"/><text class="mono" x="270" y="145" text-anchor="middle">4</text>
<rect class="bx" x="300" y="120" width="44" height="40" rx="4"/><text class="mono" x="322" y="145" text-anchor="middle">5</text>
<rect class="bx" x="352" y="120" width="44" height="40" rx="4"/><text class="mono" x="374" y="145" text-anchor="middle">6</text>
<rect class="bx" x="404" y="120" width="44" height="40" rx="4"/><text class="mono" x="426" y="145" text-anchor="middle">7</text>
<path class="la" d="M68,118 Q88.0,74 108,118" marker-end="url(#d030a)"/>
<path class="la" d="M120,118 Q244.0,-2 368,118" marker-end="url(#d030a)"/>
<path class="la" d="M380,118 Q400.0,74 420,118" marker-end="url(#d030a)"/>
<path class="ln" d="M420,162 Q348.0,210 276,162" marker-end="url(#d030b)"/>
<path class="la" d="M276,118 Q296.0,74 316,118" marker-end="url(#d030a)"/>
<path class="ln" d="M316,162 Q244.0,250 172,162" marker-end="url(#d030b)"/>
<path class="la" d="M172,118 Q192.0,74 212,118" marker-end="url(#d030a)"/>
<path class="ln" d="M212,162 Q140.0,290 68,162" marker-end="url(#d030b)"/>
<text class="s ac" x="20" y="60">above: forward jumps</text>
<text class="s m" x="20" y="250">below: jumps back</text>
<text class="s mono" x="20" y="276">visit order: 0 → 1 → 6 → 7 → 4 → 5 → 2 → 3 → 0</text>
<text class="s ok" x="20" y="294">each of the 8 slots is visited exactly once</text>
</svg>
<figcaption>Starting at slot 0, the 5·j + 1 rule walks through all 8 slots before it repeats, so an empty slot is always found.</figcaption>
</figure>

- **The perturb trick:** initialize `perturb` to the full hash code. Then `perturb >>= PERTURB_SHIFT` (5) and `j = 5*j + 1 + perturb`. The high bits enter the probe sequence.
- "5 was 'the best' in minimizing total collisions across experiments Tim Peters ran (on both normal and pathological cases), but 4 and 6 weren't significantly worse."
- History: Reimer Behrends contributed a polynomial-based approach (GF(2**n)), but the current scheme is faster, produces equally good collision statistics, needs less code, uses less memory.
- The load factor is kept under 2/3 (USABLE_FRACTION).

### Source 2: `dev.to` — dict internals, open addressing, collision attacks
**URL:** https://dev.to/jamesli/python-dict-internals-hash-tables-collision-resolution-and-hash-attacks-3o5n

- **Open addressing (Python's approach).** Data is stored directly in slots. If occupied, Python probes another slot. Linear probing (`d_i = 2i`) and quadratic probing (`d_i = i²`) are two hint strategies, but both have a weakness: fixed probe sequence — all keys sharing a starting slot follow the same path.
- **Perturbation-based probing** incorporates the object's hash into the probe path so each key's path is unique:
  ```c
  i = (size_t)hash & mask;
  for (;;) {
      pertv >>= PERTURB_SHIFT;
      i = (i*5 + perturb + 1) & mask;
  }
  ```

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Three keys with hashes 0, 32 and 64 all start at slot 0 in an 8-slot table. After perturb is shifted by 5 it is 0, 1 and 2, so the second probe is slot 1, 2 and 3. Probes: hash 0 goes 0, 1, 6, 7; hash 32 goes 0, 2, 3, 0; hash 64 goes 0, 3, 0, 1."><title>Three keys with hashes 0, 32 and 64 all start at slot 0 in an 8-slot table. After perturb is shifted by 5 it is 0, 1 and 2, so the second probe is slot 1, 2 and 3. Probes: hash 0 goes 0, 1, 6, 7; hash 32 goes 0, 2, 3, 0; hash 64 goes 0, 3, 0, 1.</title><desc>Keys that collide on the first slot split apart on the next probe, because perturb feeds in the higher bits of each hash.</desc>
<defs><marker id="d030c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="20">perturb &gt;&gt;= 5;  i = (5·i + perturb + 1) &amp; 7</text>
<text class="s m" x="152" y="44" text-anchor="middle">probe 1</text><text class="s m" x="242" y="44" text-anchor="middle">probe 2</text><text class="s m" x="332" y="44" text-anchor="middle">probe 3</text><text class="s m" x="422" y="44" text-anchor="middle">probe 4</text>
<rect class="bx" x="10" y="54" width="100" height="34" rx="5"/><text class="s" x="60" y="76" text-anchor="middle">hash 0</text>
<rect class="bx" x="130" y="54" width="44" height="34"/><text class="mono" x="152" y="76" text-anchor="middle">0</text>
<rect class="bxa" x="220" y="54" width="44" height="34"/><text class="mono" x="242" y="76" text-anchor="middle">1</text>
<rect class="bx" x="310" y="54" width="44" height="34"/><text class="mono" x="332" y="76" text-anchor="middle">6</text>
<rect class="bx" x="400" y="54" width="44" height="34"/><text class="mono" x="422" y="76" text-anchor="middle">7</text>
<path class="ln" d="M174,71 H218" marker-end="url(#d030c)"/><text class="s m" x="196" y="66" text-anchor="middle">p=0</text>
<path class="ln" d="M264,71 H308" marker-end="url(#d030c)"/><text class="s m" x="286" y="66" text-anchor="middle">p=0</text>
<path class="ln" d="M354,71 H398" marker-end="url(#d030c)"/><text class="s m" x="376" y="66" text-anchor="middle">p=0</text>
<rect class="bx" x="10" y="108" width="100" height="34" rx="5"/><text class="s" x="60" y="130" text-anchor="middle">hash 32</text>
<rect class="bx" x="130" y="108" width="44" height="34"/><text class="mono" x="152" y="130" text-anchor="middle">0</text>
<rect class="bxa" x="220" y="108" width="44" height="34"/><text class="mono" x="242" y="130" text-anchor="middle">2</text>
<rect class="bx" x="310" y="108" width="44" height="34"/><text class="mono" x="332" y="130" text-anchor="middle">3</text>
<rect class="bx" x="400" y="108" width="44" height="34"/><text class="mono" x="422" y="130" text-anchor="middle">0</text>
<path class="ln" d="M174,125 H218" marker-end="url(#d030c)"/><text class="s ac" x="196" y="120" text-anchor="middle">p=1</text>
<path class="ln" d="M264,125 H308" marker-end="url(#d030c)"/><text class="s m" x="286" y="120" text-anchor="middle">p=0</text>
<path class="ln" d="M354,125 H398" marker-end="url(#d030c)"/><text class="s m" x="376" y="120" text-anchor="middle">p=0</text>
<rect class="bx" x="10" y="162" width="100" height="34" rx="5"/><text class="s" x="60" y="184" text-anchor="middle">hash 64</text>
<rect class="bx" x="130" y="162" width="44" height="34"/><text class="mono" x="152" y="184" text-anchor="middle">0</text>
<rect class="bxa" x="220" y="162" width="44" height="34"/><text class="mono" x="242" y="184" text-anchor="middle">3</text>
<rect class="bx" x="310" y="162" width="44" height="34"/><text class="mono" x="332" y="184" text-anchor="middle">0</text>
<rect class="bx" x="400" y="162" width="44" height="34"/><text class="mono" x="422" y="184" text-anchor="middle">1</text>
<path class="ln" d="M174,179 H218" marker-end="url(#d030c)"/><text class="s ac" x="196" y="174" text-anchor="middle">p=2</text>
<path class="ln" d="M264,179 H308" marker-end="url(#d030c)"/><text class="s m" x="286" y="174" text-anchor="middle">p=0</text>
<path class="ln" d="M354,179 H398" marker-end="url(#d030c)"/><text class="s m" x="376" y="174" text-anchor="middle">p=0</text>
<text class="s" x="20" y="226">same start slot (low 3 bits all 0), but the high</text>
<text class="s" x="20" y="244">bits enter through perturb: 2nd probe differs</text>
<text class="s m" x="20" y="262">p = perturb after the shift; once p is 0: 5·i + 1</text>
</svg>
<figcaption>Keys that collide on the first slot split apart on the next probe, because perturb feeds in the higher bits of each hash.</figcaption>
</figure>

- Linear probing clusters: when a sequence is full, subsequent lookups slow. CPython mitigates with lookup and insert-side different strategies.

### Source 3: PEP 456 — SipHash24, the salted hash (security)
**URL:** https://peps.python.org/pep-0456/

- **Motivation: hash-collision DoS.** The last attempt (random prefix/suffix) was "not resilient against attacks." Only a proper cryptographic hash function prevents extraction of secret randomization keys.
- **Why SipHash.** SipHash is a counter-based streaming hash, resistant to collision attacks, designed for small keys.
- **Implementation:** `PyHashSecret_t` struct: `sip_key` (16 bytes, secret) + `sip_rounds` (default 4 rounds). SipHash24 = 2 rounds compression + 4 rounds finalization (SipHash-2-4).
- **`PYTHONHASHSEED` variable.** Can override the random seed for repeatable hashing.
- **Documentation change:** "The hash of str/bytes/datetime varies between processes by default."

### Source 4: LWN — the 18-month battle for SipHash24
**URL:** https://lwn.net/Articles/574761

- bpo 13703 (2011) reported hash collisions being weaponized in PHP/Perl/Redis. The FNV-family approach had a fatal flaw: "makes it impossible to conceal the secrets".
- Guido van Rossum was not convinced; Armin Rigo disagreed; Guido relented: "fine with a new hash function as long as it's either faster, or safer and not slower."
- SipHash24 "has been within a few percent of the performance of the existing hash function on several different benchmarks."

### Source 5: Python Big-O project — hashing costs and collisions
**URL:** https://pythoncomplexity.com/builtins/hash/

- `hash()` calls the type's `__hash__`. Cost is exactly the `__hash__` implementation's cost: cached on first call for some builtins.
- `hash(str)` = O(n) first, O(1) after (cached on the object). `hash(tuple)` = O(n·k) first, O(1) after on 3.14+.
- **Hash collisions.** When every key has the same hash, insert equals compare with keys already there. Building a set of `c` keys does O(c²) comparisons.
- `int` hashes are *not* salted: non-negative ints that differ by a multiple of `sys.hash_info.modulus` always collide. `str`/`bytes` are salted with a per-process random value.

## The two implied facts

1. **Python's hash is one protocol, two personalities.** `str`/`bytes` are salted SipHash24 (random, safe); `int` is by value (deterministic, predictable). This makes collision attacks unsalting-able for strings and easy for int keys chosen by an attacker.
2. **Probing is per-key, not per-table.** The perturbation fuzzes each key through different probe paths, so `dict`/`set` O(1) holds even with clustering — if a set of 500 keys with identical hashes is submitted, it degrades to O(500²) compare chains.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A str key goes through SipHash with a secret per-process key, so its hash changes from run to run. An int key is hashed as n mod (2^61 - 1), the same in every run, so 0 and 2^61 - 1 both hash to 0 and always collide."><title>A str key goes through SipHash with a secret per-process key, so its hash changes from run to run. An int key is hashed as n mod (2^61 - 1), the same in every run, so 0 and 2^61 - 1 both hash to 0 and always collide.</title><desc>String hashes depend on a secret that changes per process; int hashes are fixed arithmetic, so colliding ints are easy to choose.</desc>
<defs><marker id="d030d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">str / bytes: salted</text>
<rect class="bx" x="20" y="34" width="100" height="36" rx="5"/><text class="mono" x="70" y="57" text-anchor="middle">'cat'</text>
<path class="ln" d="M120,52 H148" marker-end="url(#d030d)"/>
<rect class="bxa" x="150" y="34" width="160" height="36" rx="5"/><text class="s" x="230" y="57" text-anchor="middle">SipHash + secret key</text>
<path class="ln" d="M310,52 H338" marker-end="url(#d030d)"/>
<rect class="bxo" x="340" y="34" width="130" height="36" rx="5"/><text class="s" x="405" y="57" text-anchor="middle">new each process</text>
<text class="s m" x="230" y="88" text-anchor="middle">key from a random seed</text>
<line class="gr" x1="20" y1="104" x2="460" y2="104"/>
<text class="h" x="20" y="130">int: by value</text>
<rect class="bx" x="20" y="142" width="100" height="36" rx="5"/><text class="mono" x="70" y="165" text-anchor="middle">2⁶¹ − 1</text>
<path class="ln" d="M120,160 H148" marker-end="url(#d030d)"/>
<rect class="bx" x="150" y="142" width="160" height="36" rx="5"/><text class="s" x="230" y="165" text-anchor="middle">n mod (2⁶¹ − 1)</text>
<path class="ln" d="M310,160 H338" marker-end="url(#d030d)"/>
<rect class="bxw" x="340" y="142" width="130" height="36" rx="5"/><text class="s" x="405" y="165" text-anchor="middle">0, every run</text>
<text class="s wa" x="20" y="208">hash(0) = hash(2⁶¹ − 1) = 0: same slot, chosen</text>
<text class="s wa" x="20" y="224">by anyone who picks the keys</text>
</svg>
<figcaption>String hashes depend on a secret that changes per process; int hashes are fixed arithmetic, so colliding ints are easy to choose.</figcaption>
</figure>

## Source list

1. `peters-dictobject-comment.md` — Tim Peters' comment: `j = 5*j + 1 + perturb`, perturb >>= 5, 2/3 load factor
2. `dev-python-dict-internals.md` — open addressing, perturbation probing vs linear/quadratic
3. `pep-456.md` — SipHash24, salted per-process hash, PYTHONHASHSEED
4. `lwn-siphash-adoption.md` — the 18-month battle: bpo 13703 → 14621 → PEP 456 → 3.4
5. `python-big-o-hash.md` — hashing costs, unsalted int collision, O(c²) collisions
