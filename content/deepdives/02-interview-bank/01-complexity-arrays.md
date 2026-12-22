# Complexity, arrays & the problem-solving loop

Questions about the trunk of the whole part: how to state a cost, how to read constraints, and how arrays behave under the hood. Each answer is the short version you would say out loud; the link goes to the topic that explains it in full.

### 1. What is the difference between O, Θ and Ω?

**Answer.** They bound a function from different sides. O is an upper bound: the cost grows no faster than the bound. Ω is a lower bound: it grows at least that fast. Θ is both, so it is the tight claim. Saying an algorithm is O(n²) does not mean it is n²; it may be n. Say Θ(n²) when you mean exactly that class, and keep best, worst and average for which input case you are describing.

**Explained in:** [Big-O, Big-Theta, Big-Omega notation](../learn/37-big-o-big-theta-big-omega-notation.html)

### 2. Why do we drop constants and lower-order terms?

**Answer.** Asymptotic notation describes growth as n gets large. For 3n² + 5n + 7, once n is bigger than a few, the n² term dominates, so the function is Θ(n²): there are constants c1, c2 and n0 with c1·n² ≤ f(n) ≤ c2·n² for all n ≥ n0. Constants also depend on the machine and the language, so they do not belong in the class. In practice, when two algorithms share a class, the constants decide the winner: that is why insertion sort beats merge sort on tiny lists.

**Explained in:** [Big-O, Big-Theta, Big-Omega notation](../learn/37-big-o-big-theta-big-omega-notation.html)

### 3. What does amortized O(1) mean for `list.append`?

**Answer.** A single append that triggers a resize is O(n): the list copies every element into a bigger buffer. But CPython grows the buffer geometrically (about 1.125× plus a small constant), so after n appends the total copying is O(n) and each append is O(1) on average over the sequence. Amortized is not "average over random inputs": it is a worst-case guarantee for any sequence of operations, proved by aggregate, accounting or a potential function.

**Explained in:** [Arrays](../learn/41-arrays.html)

### 4. Count the operations in a nested loop where the inner loop runs `i` times.

**Answer.** The inner body runs 0 + 1 + … + (n−1) = n(n−1)/2 times, which is Θ(n²). The useful habit is to sum the iterations instead of guessing from the two loops: if the inner loop were `j in range(i, n)` the same sum gives Θ(n²), but if it halved each time (`j = i; while j: j //= 2`) the inner cost is log i and the total is Θ(n log n).

**Explained in:** [Big-O, Big-Theta, Big-Omega notation](../learn/37-big-o-big-theta-big-omega-notation.html)

### 5. You are told n ≤ 10^5 and the limit is one second. What complexity is safe?

**Answer.** Use the rough budget of about 10^8 simple operations per second. n = 10^5 allows O(n), O(n log n) and even O(n√n); O(n²) is 10^10 and will not pass. Read the other direction too: n ≤ 20 hints at 2^n or n!, n ≤ 500 at O(n³), n ≤ 10^6 at O(n) or O(n log n). The constraint is a hint about the intended solution, so use it before writing code.

**Explained in:** [Reading constraints to guess complexity](../learn/39-reading-constraints-to-guess-complexity.html)

### 6. What does a recursive call cost compared with a loop?

**Answer.** Each call pushes a frame (arguments, locals, return address) on the call stack and pops it on return. In Python the default limit is 1000 frames, tail calls are not optimized, and the function-call overhead is real. Iteration uses O(1) stack and is usually faster; recursion wins when the problem is naturally a tree or divide-and-conquer, because the code matches the shape. Convert to an explicit stack or a loop when the depth can be large.

**Explained in:** [Recursion, call stack, iterative vs recursive](../learn/38-recursion-call-stack-iterative-vs-recursive.html)

### 7. What is the space complexity of a recursive function?

**Answer.** Count the deepest stack, not the number of calls. A recursion of depth d holds d frames at once, so it uses O(d) extra space. Naive Fibonacci is O(n) stack (and O(2^n) time), the iterative version is O(1) space, and merge sort is O(n) for the merged arrays plus O(log n) for the recursion stack.

**Explained in:** [Recursion, call stack, iterative vs recursive](../learn/38-recursion-call-stack-iterative-vs-recursive.html)

### 8. How do you take a brute force to optimal out loud?

**Answer.** Four sentences, in order: say the brute force and its cost ("try every pair, O(n²)"); say what work it repeats ("for each i I rescan the whole suffix"); name the structure that removes the repetition ("a hash set remembers what I have seen, O(n)"); say why the result is still correct and what edge cases you check. Interviewers score the reasoning, so say it before you type, then let the code confirm it.

**Explained in:** [Brute force to optimal, and talking it through](../learn/40-brute-force-to-optimal-and-talking-it-through.html)

### 9. Why is `list[i]` O(1) but `list.insert(0, x)` O(n)?

**Answer.** A Python list is a contiguous buffer plus a length: `list[i]` is one pointer addition, `buffer + i * 8`. Inserting at the front has to move every existing element one slot to the right before the new one fits, which is n moves. The same asymmetry explains `pop()` (O(1)) versus `pop(0)` (O(n)), and why a queue should use `collections.deque`.

**Explained in:** [Arrays](../learn/41-arrays.html)

### 10. What is over-allocation, and why does CPython do it?

**Answer.** The list keeps a buffer larger than its length. When it fills, CPython allocates a bigger buffer (roughly 1.125× the old size plus 6), copies the elements and frees the old one. Growing geometrically means a resize gets rarer as the list grows, and the total copying over n appends stays O(n). Growing by one slot each time would make n appends O(n²).

**Explained in:** [Arrays](../learn/41-arrays.html)
