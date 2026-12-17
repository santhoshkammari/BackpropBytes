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

## Source list

1. `peters-dictobject-comment.md` — Tim Peters' comment: `j = 5*j + 1 + perturb`, perturb >>= 5, 2/3 load factor
2. `dev-python-dict-internals.md` — open addressing, perturbation probing vs linear/quadratic
3. `pep-456.md` — SipHash24, salted per-process hash, PYTHONHASHSEED
4. `lwn-siphash-adoption.md` — the 18-month battle: bpo 13703 → 14621 → PEP 456 → 3.4
5. `python-big-o-hash.md` — hashing costs, unsalted int collision, O(c²) collisions
