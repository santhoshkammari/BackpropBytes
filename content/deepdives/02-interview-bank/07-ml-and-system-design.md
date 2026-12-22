# ML-flavored & system design

Questions where the data-structures answer meets sampling, statistics or a service. Same rules: state the invariant, then the cost.

### 1. Reservoir sampling: how do you pick k items from a stream uniformly?

**Answer.** Keep the first k items in a reservoir. For item i (0-based, i ≥ k), draw r uniformly from 0..i and, if r < k, replace `reservoir[r]` with it. Every item seen so far is in the reservoir with probability k/i, by induction: the new item survives with probability k/i, and each old item is kept with probability (i-1)/i · k/(i-1) = k/i. One pass, O(k) space, O(n) time, no need to know n in advance.

**Explained in:** [Interview patterns & practice](../parts/02-data-structures-algorithms-coding-interviews.html#interview-patterns-practice)

### 2. Running mean and variance: why Welford instead of sum and sum of squares?

**Answer.** `mean = Σx/n` and `var = Σx²/n - mean²` both use huge intermediate values, and their difference cancels catastrophically when the variance is small compared with the mean (e.g. 1e9 + small noise can give a negative variance). Welford updates online: `mean += (x - mean)/n; M2 += (x - mean_old)*(x - mean_new)`, with `var = M2/n` (or n-1). It is one pass, O(1) space and numerically stable, which matters for feature statistics and streaming metrics.

**Explained in:** [Interview patterns & practice](../parts/02-data-structures-algorithms-coding-interviews.html#interview-patterns-practice)

### 3. Consistent hashing: what problem does it solve, and why virtual nodes?

**Answer.** With `server = hash(key) % n`, adding or removing one server remaps almost every key. Consistent hashing places servers and keys on a ring and assigns each key to the next server clockwise, so only the keys between the changed server and its predecessor move, about 1/n on average. One point per server gives uneven ownership (random points can be wildly unbalanced), so each server gets many virtual nodes, which evens out the load with O(v) ring entries and O(log v) lookup.

**Explained in:** [Interview patterns & practice](../parts/02-data-structures-algorithms-coding-interviews.html#interview-patterns-practice)

### 4. Bloom filter: what does it guarantee, and where does the false positive rate come from?

**Answer.** A bit array plus k hash functions: set k bits on insert, check all k on query. It guarantees no false negatives (if an item was inserted, all its bits are set), but it can say "maybe" for an item that was never inserted when other items set the same bits. With m bits, n items and k hashes, the false positive rate is about `(1 - e^(-kn/m))^k`, minimized at `k ≈ (m/n)·ln 2`. You cannot delete without a variant (counting Bloom), and you cannot enumerate the contents.

**Explained in:** [Interview patterns & practice](../parts/02-data-structures-algorithms-coding-interviews.html#interview-patterns-practice)

### 5. Top-K frequent items in a stream: heap, Counter or sketch?

**Answer.** Exact offline: `Counter` then `heapq.nlargest(k, counts, key=counts.get)` is O(n + u log k) where u is the number of distinct items. For a stream with bounded memory, a count-min sketch estimates frequencies in O(memory) with overestimates only, then a heap of candidates keeps the top-k. If you only need heavy hitters, Misra-Gries keeps k-1 counters and is guaranteed to find every item with frequency above n/k.

**Explained in:** [Interview patterns & practice](../parts/02-data-structures-algorithms-coding-interviews.html#interview-patterns-practice)

### 6. Softmax: why subtract the max before exponentiating?

**Answer.** `exp(1000)` overflows a float, while `exp(x - max)` is ≤ 0 for every x, so every exponent is in (0, 1] and cannot overflow; the result is mathematically identical because the max cancels in the ratio. The same trick is log-sum-exp for log-probabilities: `logsumexp(z) = m + log(Σ exp(z - m))`. Cost is O(n) per vector, and it is the difference between a stable training loss and NaNs.

**Explained in:** [Interview patterns & practice](../parts/02-data-structures-algorithms-coding-interviews.html#interview-patterns-practice)

### 7. Why normalize vectors before a cosine-similarity search?

**Answer.** `cos(a, b) = (a·b)/(|a||b|)`. If every vector is pre-normalized to unit length, cosine similarity is just the dot product, so a search over n vectors of dimension d costs O(nd) multiplications instead of also computing norms and dividing per pair, and the ranking is identical. The normalization is done once per vector, which is why vector stores expect unit vectors for cosine or inner-product metrics.

**Explained in:** [Interview patterns & practice](../parts/02-data-structures-algorithms-coding-interviews.html#interview-patterns-practice)

### 8. Why approximate nearest-neighbor search instead of exact?

**Answer.** Exact search compares the query with every stored vector: O(n·d) per query, which is too slow at millions of vectors. ANN structures trade a little recall for large speedups: IVF clusters vectors and searches only nearby cells, HNSW builds a navigable small-world graph and walks it greedily, product quantization compresses vectors so distances are cheaper. You tune the recall/speed trade-off with parameters like `nprobe` or `ef_search`, and you measure recall against exact search on a sample.

**Explained in:** [Interview patterns & practice](../parts/02-data-structures-algorithms-coding-interviews.html#interview-patterns-practice)
