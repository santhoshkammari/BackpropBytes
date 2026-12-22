# Interview Question Bank: Part 01 Python & Scientific Computing

Part 01 is the language and the toolkit: Python semantics, the object model, concurrency, NumPy, numerics, pandas and SQL. This bank turns that into practice. Every question is original, has a short model answer, and links to the part 01 topic page that explains the idea in full.

## How to use it

- **Answer before you read.** Cover the answer, say yours out loud in about 60 seconds, then compare.
- **Score each one.** 2 = complete and correct, 1 = right idea but a gap, 0 = missed. Anything below 2, open the linked topic and re-answer tomorrow.
- **Interviewers follow up.** For every answer, be ready for "why?" and "when would that be wrong?".
- **Bands are independent.** Drill the one you need; no need to go in order.

## The four bands

| Band | Questions | What it covers |
|---|---|---|
| [A — Language, text and the object model](02-language-text-object-model.html) | Q1–Q22 | `is` vs `==`, defaults, aliasing, str/bytes, exceptions, closures, decorators, context managers, containers, classes, MRO, dunders |
| [B — Functions, concurrency and training data](03-functions-concurrency.html) | Q23–Q30 | concurrency vs parallelism, the GIL, threads/processes/asyncio, races, queues, free-threading, PyTorch DataLoader |
| [C — NumPy, math and numerics](04-numpy-math-numerics.html) | Q31–Q45 | ndarray anatomy, strides, views, broadcasting, einsum, dtypes, NaN, floating point, cancellation, softmax, precision formats, linear algebra, SciPy |
| [D — pandas, SQL and production design](05-pandas-sql-production.html) | Q46–Q59 | DataFrame model, indexing, CoW, missing data, merge, groupby, memory, plotting, SQL joins/windows/indexes, system design |

## The shape of the bank

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Part 01's 36 topics feed four interview bands: A language and object model, B functions and concurrency, C NumPy and numerics, D pandas SQL and production design.">
<text class="h" x="240" y="22" text-anchor="middle">36 topics, four interview bands</text>
<rect class="bxa" x="110" y="36" width="260" height="34" rx="6"/>
<text x="240" y="58" text-anchor="middle">Part 01 · Python to Postgres</text>
<path class="ln" d="M240,70 V88"/>
<path class="ln" d="M67,88 H412"/>
<path class="ln" d="M67,88 V106"/>
<path class="ln" d="M182,88 V106"/>
<path class="ln" d="M297,88 V106"/>
<path class="ln" d="M412,88 V106"/>
<rect class="bx" x="15" y="106" width="105" height="88" rx="6"/>
<text class="h" x="67" y="128" text-anchor="middle">A</text>
<text class="s" x="67" y="148" text-anchor="middle">Language &amp;</text>
<text class="s" x="67" y="163" text-anchor="middle">object model</text>
<text class="s m" x="67" y="182" text-anchor="middle">Q1–Q22</text>
<rect class="bx" x="130" y="106" width="105" height="88" rx="6"/>
<text class="h" x="182" y="128" text-anchor="middle">B</text>
<text class="s" x="182" y="148" text-anchor="middle">Functions &amp;</text>
<text class="s" x="182" y="163" text-anchor="middle">concurrency</text>
<text class="s m" x="182" y="182" text-anchor="middle">Q23–Q30</text>
<rect class="bx" x="245" y="106" width="105" height="88" rx="6"/>
<text class="h" x="297" y="128" text-anchor="middle">C</text>
<text class="s" x="297" y="148" text-anchor="middle">NumPy &amp;</text>
<text class="s" x="297" y="163" text-anchor="middle">numerics</text>
<text class="s m" x="297" y="182" text-anchor="middle">Q31–Q45</text>
<rect class="bx" x="360" y="106" width="105" height="88" rx="6"/>
<text class="h" x="412" y="128" text-anchor="middle">D</text>
<text class="s" x="412" y="148" text-anchor="middle">pandas, SQL,</text>
<text class="s" x="412" y="163" text-anchor="middle">production</text>
<text class="s m" x="412" y="182" text-anchor="middle">Q46–Q59</text>
<text class="s m" x="240" y="224" text-anchor="middle">Each answer links to the topic page that explains it.</text>
<text class="s m" x="240" y="242" text-anchor="middle">Start with the band you would fail today.</text>
</svg>
<figcaption>The whole part, grouped by what an interview actually asks about.</figcaption>
</figure>

## Ground rules for the answers

- **Numbers are checked.** Every count, threshold and measured value here was produced by running the code on CPython 3.10 / NumPy 2.2 / pandas 2.2, or taken from the official docs (Python, NumPy, pandas) and cross-checked.
- **Version matters.** Where a fact changed recently (free-threading, NumPy promotion, pandas copy-on-write), the answer says which version.
- **Short is the point.** A model answer is what you would say in an interview, not a blog post. The linked topic is the long version.
