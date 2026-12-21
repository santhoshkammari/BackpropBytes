# 64 — Reservoir sampling

**Part:** Data Structures & Algorithms (Coding Interviews) > Bit Manipulation & Math > Reservoir sampling
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → report

↪ prereq: [Probability & Statistics](../notes/probability-statistics.html) (uniform sampling: every item equally likely).

## The problem

Items arrive one at a time as a stream `x1, x2, ..., xN`. We do not know `N` in advance, the stream cannot be re-read, and we are allowed to keep only `k` items. We want a **simple random sample of size k**: every k-subset of the `N` items equally likely, probability `1 / C(N, k)`. The `k`-slot buffer is called the **reservoir** (Wikipedia: https://en.wikipedia.org/wiki/Reservoir_sampling).

Keeping the first `k` items is biased (only the beginning can appear). Shuffling the whole stream first needs O(N) memory and two passes. Reservoir sampling gives a uniform sample in one pass with O(k) memory, which is why it shows up wherever data is too big or too open-ended to store: log sampling, fixed-size dev sets, replay buffers, distributed subsampling.

## Algorithm R

The simplest correct version, usually called Algorithm R (Waterman; McLeod & Bellhouse 1983). In 1-based math:

```text
R[1..k] := x[1..k]
for i := k+1 to N:
    j := uniform integer in {1, ..., i}
    if j <= k:
        R[j] := x[i]
return R
```

At item `i` there are `i` candidates for `k` slots. The new item is kept with probability `k/i`; if kept, it replaces a uniformly random slot (each slot with probability `1/k`).

The 0-based Python, where `i` counts items seen:

```python
import random

def reservoir(stream, k):
    R = []
    for i, x in enumerate(stream, 1):      # i = 1, 2, ...
        if i <= k:
            R.append(x)
        else:
            j = random.randrange(i)        # uniform in 0 .. i-1
            if j < k:                     # same as (j + 1) <= k
                R[j] = x
    return R
```

`random.randrange(i)` (not `randrange(k)`) is the whole algorithm: the new item competes with **all `i` items seen so far**, not only with the ones currently in the reservoir.

### Why it is uniform: induction

Claim: after `i` items, every k-subset of them is in the reservoir with probability `1 / C(i, k)`.

Base `i = k`: the only subset is all `k` items, probability 1.

Step `i → i+1`: let `S` be a k-subset of the first `i+1` items (Wikipedia: https://en.wikipedia.org/wiki/Reservoir_sampling).

- **`x(i+1) ∉ S`:** `S` was already the reservoir and the new item must be rejected:
  `1/C(i,k) · (1 − k/(i+1)) = 1/C(i+1,k)`.
- **`x(i+1) ∈ S`:** the old reservoir was `S \ {x(i+1)}` plus one `y ∉ S` (`i−k+1` choices), and the new item must replace exactly `y`:
  `(i−k+1)/C(i,k) · 1/(i+1) = 1/C(i+1,k)`.

Both use `C(i+1,k) = C(i,k) · (i+1)/(i+1−k)`. So uniform k-subsets in, uniform k-subsets out. ∎

There is a second proof that generalizes better. Give every item an independent uniform key `Ui ∈ (0,1)`; the `k` items with the smallest keys are a uniform k-subset, by symmetry. Algorithm R (in distribution) keeps exactly the `k` smallest keys of the prefix: the new key enters with probability `k/i`, and because slots are exchangeable, a uniformly random slot leaves. This key view is what makes Algorithm L and the weighted and distributed variants obvious.

### Each item has probability k/N

An item `i ≥ k` enters at step `i` with probability `k/i`; an item `i < k` starts in the reservoir. At every later step `t` it is replaced with probability `(k/t)·(1/k) = 1/t`, so it survives with probability `1 − 1/t`. Multiplying over later steps:

`k/i · ∏(t−1)/t = k/i · i/N = k/N`  (for `i ≥ k`; the initial items lose the same factors).

This is necessary but **not sufficient**: uniform subsets is stronger than each item having probability `k/N`.

### Worked trace

`k = 2`, stream `1, 2, 3, 4, 5`, with these `j` values:

| i | item | j | action | reservoir |
|---:|---:|---:|---|---|
| 1 | 1 | – | fill | `[1]` |
| 2 | 2 | – | fill | `[1, 2]` |
| 3 | 3 | 2 | `j ≤ k`: replace slot 2 | `[1, 3]` |
| 4 | 4 | 4 | `j > k`: discard | `[1, 3]` |
| 5 | 5 | 1 | `j ≤ k`: replace slot 1 | `[5, 3]` |

Check the final inclusion probabilities: item 1 survives with `1 · 2/3 · 3/4 · 4/5 = 2/5`; item 3 with `2/3 · 3/4 · 4/5 = 2/5`; item 5 with `2/5`. All equal `k/N = 2/5`, and every pair is equally likely (`1/C(5,2) = 1/10`).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Algorithm R with k equal 2 over the stream 1 2 3 4 5. The reservoir after each item is: 1; 1 2; 1 3; 1 3; 5 3. At item 3, j equals 2 so slot 2 is replaced. At item 4, j equals 4 which is greater than k, so item 4 is discarded. At item 5, j equals 1 so slot 1 is replaced.">
<text class="h" x="16" y="22">Algorithm R, k = 2</text>
<text class="s m" x="16" y="50">stream</text>
<rect class="bx" x="80" y="32" width="34" height="24"/>
<text class="mono s" x="97" y="49" text-anchor="middle">1</text>
<rect class="bx" x="118" y="32" width="34" height="24"/>
<text class="mono s" x="135" y="49" text-anchor="middle">2</text>
<rect class="bx" x="156" y="32" width="34" height="24"/>
<text class="mono s" x="173" y="49" text-anchor="middle">3</text>
<rect class="bx" x="194" y="32" width="34" height="24"/>
<text class="mono s" x="211" y="49" text-anchor="middle">4</text>
<rect class="bx" x="232" y="32" width="34" height="24"/>
<text class="mono s" x="249" y="49" text-anchor="middle">5</text>
<text class="s m" x="290" y="49">j = uniform 1..i</text>
<text class="s m" x="16" y="83">i = 1</text>
<rect class="bx" x="80" y="66" width="34" height="24"/>
<text class="mono s" x="97" y="83" text-anchor="middle">1</text>
<rect class="bx dash" x="118" y="66" width="34" height="24"/>
<text class="s m" x="170" y="83">fill the first k</text>
<text class="s m" x="16" y="117">i = 2</text>
<rect class="bx" x="80" y="100" width="34" height="24"/>
<text class="mono s" x="97" y="117" text-anchor="middle">1</text>
<rect class="bx" x="118" y="100" width="34" height="24"/>
<text class="mono s" x="135" y="117" text-anchor="middle">2</text>
<text class="s m" x="170" y="117">fill</text>
<text class="s m" x="16" y="151">i = 3</text>
<rect class="bx" x="80" y="134" width="34" height="24"/>
<text class="mono s" x="97" y="151" text-anchor="middle">1</text>
<rect class="bxo" x="118" y="134" width="34" height="24"/>
<text class="mono s" x="135" y="151" text-anchor="middle">3</text>
<text class="s m" x="170" y="151">j = 2 ≤ k: replace slot 2</text>
<text class="s m" x="16" y="185">i = 4</text>
<rect class="bx" x="80" y="168" width="34" height="24"/>
<text class="mono s" x="97" y="185" text-anchor="middle">1</text>
<rect class="bx" x="118" y="168" width="34" height="24"/>
<text class="mono s" x="135" y="185" text-anchor="middle">3</text>
<text class="s m" x="170" y="185">j = 4 &gt; k: discard 4</text>
<text class="s m" x="16" y="219">i = 5</text>
<rect class="bxo" x="80" y="202" width="34" height="24"/>
<text class="mono s" x="97" y="219" text-anchor="middle">5</text>
<rect class="bx" x="118" y="202" width="34" height="24"/>
<text class="mono s" x="135" y="219" text-anchor="middle">3</text>
<text class="s m" x="170" y="219">j = 1 ≤ k: replace slot 1</text>
</svg>
<figcaption>Two slots stand in for the whole prefix: item 3 takes slot 2, item 4 loses the draw, item 5 takes slot 1.</figcaption>
</figure>

## How much work, and how to skip

Algorithm R reads all `N` items and draws `N` uniforms. The expected number of replacements is

`Σ(k/t for t = k+1..N) = k(HN − Hk) ≈ k ln(N/k)`.

So almost every coin flip is wasted: the reservoir changes only about `k ln(N/k)` times.

Vitter (1985) replaced the per-item coin flip with a direct draw of the gap `Y(n,t)`: the number of items skipped before the next replacement. Algorithm Z generates `Y` in O(1) expected time, giving expected time `O(k(1 + log(N/k)))`, which is optimal up to constants because the expected number of replacements itself is `Ω(k log(N/k))` (Vitter 1985: https://doi.org/10.1145/3147.3165).

Li (1994) gave the compact version, **Algorithm L** (https://doi.org/10.1145/198429.198435):

```text
R := x[1..k]
W := exp(log(U) / k)                    # U uniform in (0,1); W = largest key kept
i := k
while i < N:
    i := i + floor(log(U) / log(1 - W)) + 1     # geometric skip
    if i <= N:
        R[uniform 1..k] := x[i]
        W := W * exp(log(U) / k)
```

Idea: give each item a uniform key and keep the `k` smallest. `W` is the largest kept key. A new key beats `W` with probability `W`, so the number of items until that happens is geometric with success probability `W`. After accepting, the new largest key has the same distribution again, scaled: `W ← W·U^(1/k)`. That is three uniforms per accepted item instead of one per item.

Concrete: `N = 10^9`, `k = 1000`. R draws `10^9` uniforms. L accepts about `k ln(N/k) ≈ 1000 × 13.8 = 13,800` items, so roughly `41,400` uniforms. Both are one pass with O(k) memory; only the random-number work changes.

<figure class="dg">
<svg viewBox="0 0 480 216" role="img" aria-label="Two timelines over the same stream. The top row, Algorithm R, marks every item with a dot, one uniform draw per item. The bottom row, Algorithm L, marks only five accepted items and arcs jump over the items between them.">
<text class="h" x="16" y="22">Skip instead of flipping</text>
<text class="s m" x="50" y="44">R: a uniform for every item → N draws</text>
<text class="s m" x="20" y="77">R</text>
<path class="ln" d="M50,72 H450"/>
<path class="gr" d="M50,66 V78"/><circle class="fa" cx="50" cy="72" r="2.5"/>
<path class="gr" d="M70,66 V78"/><circle class="fa" cx="70" cy="72" r="2.5"/>
<path class="gr" d="M90,66 V78"/><circle class="fa" cx="90" cy="72" r="2.5"/>
<path class="gr" d="M110,66 V78"/><circle class="fa" cx="110" cy="72" r="2.5"/>
<path class="gr" d="M130,66 V78"/><circle class="fa" cx="130" cy="72" r="2.5"/>
<path class="gr" d="M150,66 V78"/><circle class="fa" cx="150" cy="72" r="2.5"/>
<path class="gr" d="M170,66 V78"/><circle class="fa" cx="170" cy="72" r="2.5"/>
<path class="gr" d="M190,66 V78"/><circle class="fa" cx="190" cy="72" r="2.5"/>
<path class="gr" d="M210,66 V78"/><circle class="fa" cx="210" cy="72" r="2.5"/>
<path class="gr" d="M230,66 V78"/><circle class="fa" cx="230" cy="72" r="2.5"/>
<path class="gr" d="M250,66 V78"/><circle class="fa" cx="250" cy="72" r="2.5"/>
<path class="gr" d="M270,66 V78"/><circle class="fa" cx="270" cy="72" r="2.5"/>
<path class="gr" d="M290,66 V78"/><circle class="fa" cx="290" cy="72" r="2.5"/>
<path class="gr" d="M310,66 V78"/><circle class="fa" cx="310" cy="72" r="2.5"/>
<path class="gr" d="M330,66 V78"/><circle class="fa" cx="330" cy="72" r="2.5"/>
<path class="gr" d="M350,66 V78"/><circle class="fa" cx="350" cy="72" r="2.5"/>
<path class="gr" d="M370,66 V78"/><circle class="fa" cx="370" cy="72" r="2.5"/>
<path class="gr" d="M390,66 V78"/><circle class="fa" cx="390" cy="72" r="2.5"/>
<path class="gr" d="M410,66 V78"/><circle class="fa" cx="410" cy="72" r="2.5"/>
<path class="gr" d="M430,66 V78"/><circle class="fa" cx="430" cy="72" r="2.5"/>
<path class="gr" d="M450,66 V78"/><circle class="fa" cx="450" cy="72" r="2.5"/>
<text class="s m" x="20" y="161">L</text>
<path class="ln" d="M50,156 H450"/>
<path class="gr" d="M50,150 V162"/><path class="gr" d="M70,150 V162"/><path class="gr" d="M90,150 V162"/>
<path class="gr" d="M110,150 V162"/><path class="gr" d="M130,150 V162"/><path class="gr" d="M150,150 V162"/>
<path class="gr" d="M170,150 V162"/><path class="gr" d="M190,150 V162"/><path class="gr" d="M210,150 V162"/>
<path class="gr" d="M230,150 V162"/><path class="gr" d="M250,150 V162"/><path class="gr" d="M270,150 V162"/>
<path class="gr" d="M290,150 V162"/><path class="gr" d="M310,150 V162"/><path class="gr" d="M330,150 V162"/>
<path class="gr" d="M350,150 V162"/><path class="gr" d="M370,150 V162"/><path class="gr" d="M390,150 V162"/>
<path class="gr" d="M410,150 V162"/><path class="gr" d="M430,150 V162"/><path class="gr" d="M450,150 V162"/>
<path class="la" d="M90,156 Q120,116 150,156"/>
<path class="la" d="M150,156 Q180,116 210,156"/>
<path class="la" d="M210,156 Q260,100 310,156"/>
<path class="la" d="M310,156 Q360,100 410,156"/>
<circle class="fo" cx="90" cy="156" r="3"/>
<circle class="fo" cx="150" cy="156" r="3"/>
<circle class="fo" cx="210" cy="156" r="3"/>
<circle class="fo" cx="310" cy="156" r="3"/>
<circle class="fo" cx="410" cy="156" r="3"/>
<text class="s m" x="50" y="190">L: jump to the next accepted item</text>
<text class="s m" x="50" y="208">→ ~k ln(N/k) accepted, ~3 draws each</text>
</svg>
<figcaption>R touches every item; L draws a geometric gap, so only about k ln(N/k) items cost random numbers.</figcaption>
</figure>

## Weighted sampling: A-Res

Sometimes items carry weights `wi` and heavier items should be more likely. Efraimidis and Spirakis (2006) gave **A-Res**: give item `i` the key

`Ki = Ui^(1/wi),  Ui ~ Uniform(0,1)`

and keep the `k` largest keys in a min-heap (https://doi.org/10.1016/j.ipl.2005.11.003). Equivalently keep the `k` smallest of `−ln(Ui)/wi`, which avoids underflow for large weights.

Why it works: `−ln Ki = Ei / wi` with `Ei ~ Exp(1)`. The smallest key is the winner of a race between exponential clocks with rates `wi`, so item `i` wins with probability `wi / Σwj`. After removing the winner, memorylessness restarts the remaining races with the same rates. This is exactly **successive sampling**: each round picks an unselected item with probability proportional to weight. For `k = 1` the inclusion probability is exactly `wi/W`.

**A-ExpJ** is the skip version: jump over incoming weight until the next key would enter the heap, cutting random variates from O(N) to `O(k log(N/k))` expected (https://arxiv.org/abs/1012.0256). **A-Chao** targets a different weighting goal (marginal inclusion probabilities proportional to weight); its published pseudocode has known errors, so go to Chao (1982) for that variant (https://doi.org/10.1093/biomet/69.3.653).

## Distributed and mergeable sampling

The random-key view makes reservoir sampling trivially parallel. Split the stream into `m` shards; sample `k` items from each shard (Algorithm R, or A-Res for weights); merge the `m` samples and keep the `k` items with the smallest keys (largest for A-Res). The result is exactly a uniform k-sample of the union.

Why: the global `k` smallest keys are each among their own shard's `k` smallest. If an item were not in its shard's top k, then `k` items in that shard would beat it, so it cannot be in the global top k either. Every shard kept all of its top k, so the union contains the global top k, and dropping the rest leaves exactly the `k` smallest keys overall. No shard needs to know `N`, and nothing is re-read.

This is the map-reduce pattern: **map** = sample per split, **reduce** = keep the `k` best keys. It also means a sample can be maintained incrementally: combine an old sample with a new one by keeping `k` keys.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Three shards of a stream each produce a reservoir of k keys. The three reservoirs are merged and the k smallest keys are kept, giving a uniform k-sample of the union.">
<defs><marker id="p64r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="12" y="20" width="110" height="42" rx="6"/>
<text class="s" x="67" y="38" text-anchor="middle">shard 1</text>
<text class="s m" x="67" y="54" text-anchor="middle">stream</text>
<rect class="bx" x="12" y="80" width="110" height="42" rx="6"/>
<text class="s" x="67" y="98" text-anchor="middle">shard 2</text>
<text class="s m" x="67" y="114" text-anchor="middle">stream</text>
<rect class="bx" x="12" y="140" width="110" height="42" rx="6"/>
<text class="s" x="67" y="158" text-anchor="middle">shard 3</text>
<text class="s m" x="67" y="174" text-anchor="middle">stream</text>
<rect class="bxa" x="160" y="20" width="100" height="42" rx="6"/>
<text class="s" x="210" y="38" text-anchor="middle">sample k</text>
<text class="s m" x="210" y="54" text-anchor="middle">keys</text>
<rect class="bxa" x="160" y="80" width="100" height="42" rx="6"/>
<text class="s" x="210" y="98" text-anchor="middle">sample k</text>
<text class="s m" x="210" y="114" text-anchor="middle">keys</text>
<rect class="bxa" x="160" y="140" width="100" height="42" rx="6"/>
<text class="s" x="210" y="158" text-anchor="middle">sample k</text>
<text class="s m" x="210" y="174" text-anchor="middle">keys</text>
<path class="ln" d="M122,41 H160" marker-end="url(#p64r3a)"/>
<path class="ln" d="M122,101 H160" marker-end="url(#p64r3a)"/>
<path class="ln" d="M122,161 H160" marker-end="url(#p64r3a)"/>
<path class="ln" d="M260,41 L300,95" marker-end="url(#p64r3a)"/>
<path class="ln" d="M260,101 H300" marker-end="url(#p64r3a)"/>
<path class="ln" d="M260,161 L300,107" marker-end="url(#p64r3a)"/>
<rect class="bxo" x="300" y="80" width="130" height="42" rx="6"/>
<text class="s" x="365" y="98" text-anchor="middle">merge</text>
<text class="s m" x="365" y="114" text-anchor="middle">keep k smallest</text>
<path class="lo" d="M365,122 V152" marker-end="url(#p64r3a)"/>
<rect class="bxa" x="290" y="152" width="150" height="38" rx="6"/>
<text class="s" x="365" y="170" text-anchor="middle">uniform k-sample</text>
<text class="s m" x="365" y="184" text-anchor="middle">of the union</text>
<text class="s m" x="16" y="216">top-k of a union = merge of the shard top-k</text>
</svg>
<figcaption>Each shard keeps its k best keys; the merge keeps the k best of all of them, which is exactly a sample of the whole stream.</figcaption>
</figure>

## In ML pipelines

- **Fixed-size dev/eval sets from an unbounded stream:** keep `k` examples while reading a file or log, without knowing its length.
- **Replay / experience buffers:** reservoir is the uniform-over-all-history baseline; ring buffers keep only recent items, prioritized buffers keep by TD error.
- **Log and trace sampling:** a small uniform sample of requests stays representative as traffic grows.
- **Distributed dataset subsampling:** each worker samples its shard, the driver merges keys. Useful when a dataset is many files and you want a small representative subset.
- **Class-balanced / fairness buffers:** weighted variants (for example KLRS, which minimizes divergence from a target class distribution) keep a buffer that matches a target mix while still consuming a stream (Wikipedia).
- **Data loaders:** an `IterableDataset` has no length; a reservoir can hold a batch or a fixed-size shuffle buffer.

## Pitfalls

- **Wrong `j` range.** `j` must be uniform over all `i` items seen, including the new one. `randrange(i)` after incrementing `i` is right; `randrange(k)` is not.
- **Replacing the wrong slot.** Given that the item is kept, every reservoir slot must be equally likely: `randrange(k)`.
- **Order bias in the source.** The reservoir is uniform over the stream as it arrives. If the stream is sorted by time or grouped by class, you get a uniform sample of that ordering, not of the population. Shuffle first, or use a weighted or stratified variant.
- **Uniform marginals are not enough.** The joint distribution must be uniform over k-subsets; correlated choices that still give each item probability `k/N` are wrong.
- **Memory is still O(k).** If you need a third of the data, the reservoir is as big as the data. When `N` is known and fits in memory, a shuffle or selection sampling is simpler.
- **Weighted key mistakes.** Use `U^(1/w)`, not `U·w`, and prefer `−ln(U)/w` numerically.
- **Reproducibility and threads.** Seed per worker; a shared RNG across threads is slow and non-deterministic.
- **`N < k`.** Return all items; the code above does that naturally.

## Complexity summary

| Method | Time | Extra space | Uniform draws |
|---|---|---|---|
| Algorithm R | O(N) | O(k) | N |
| Algorithm L / Z | O(k(1+log(N/k))) expected | O(k) | ~3 per accepted item |
| Random-sort + heap | O(N + k log k log(N/k)) expected | O(k) | N |
| A-Res | O(N log k) | O(k) | N |
| A-ExpJ | O(N) + O(k log(N/k)) expected draws | O(k) | O(k log(N/k)) |

## Relationship to the lane

Items 60–63 are deterministic integer math: bits, gcd, modular arithmetic, sieve. Item 64 is the lane's randomized algorithm: the math is a uniform random choice plus a proof that every subset is equally likely. It is also the one most useful outside interviews, in data pipelines.

## Sources

- Wikipedia, Reservoir sampling: https://en.wikipedia.org/wiki/Reservoir_sampling (Algorithm R and its induction proof, Algorithm L, weighted variants, applications)
- Vitter, "Random sampling with a reservoir", ACM TOMS 11(1):37–57, 1985: https://doi.org/10.1145/3147.3165 (the `Y(n,t)` framework, Algorithms X/Y/Z, optimal `O(n(1+log(N/n)))`)
- Li, "Reservoir-sampling algorithms of time complexity O(n(1+log(N/n)))", ACM TOMS 20(4):481–493, 1994: https://doi.org/10.1145/198429.198435 (Algorithm L)
- Efraimidis & Spirakis, "Weighted random sampling with a reservoir", Information Processing Letters 97(5):181–185, 2006: https://doi.org/10.1016/j.ipl.2005.11.003 (A-Res, A-ExpJ)
- Efraimidis, "Weighted random sampling over data streams", 2015: https://arxiv.org/abs/1012.0256 (survey of weighted reservoir algorithms)
- Fan, Muller & Rezucha, "Development of sampling plans by using sequential (item by item) selection techniques and digital computers", JASA 57(298):387–402, 1962: https://doi.org/10.1080/01621459.1962.10480667 (earliest sequential sampling without known N)
- McLeod & Bellhouse, "A convenient algorithm for drawing a simple random sample", JRSS C 32(2):182–184, 1983: https://doi.org/10.2307/2347297
- Chao, "A general purpose unequal probability sampling plan", Biometrika 69(3):653–656, 1982: https://doi.org/10.1093/biomet/69.3.653
- Knuth, The Art of Computer Programming, vol. 2, §3.4.2 (Algorithm R).
- CPython `random.py`: `random.sample` uses selection sampling, not a reservoir, because `N` is known: https://github.com/python/cpython/blob/main/Lib/random.py
