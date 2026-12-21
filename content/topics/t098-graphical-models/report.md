# 098 — Graphical models

**Part:** 03 Mathematical Foundations › Probabilistic Models & Approximate Inference
**Status:** done
**Method:** Read the section long read, then cross-checked every claim against textbook chapters and primary papers (Pearl 1988, Koller & Friedman 2009, Bishop 2006, Murphy 2022, Lauritzen 1996, MacKay 2003) plus the Stanford CS228 notes and Wikipedia summaries. Search was rate limited in this environment (HTTP 429), so sources were fetched directly by URL instead of searched.

## What we are looking at

A graphical model is a probability distribution plus a graph. The graph says which variables are allowed to interact directly; the distribution is written as a product of small local pieces, one per node or per clique. The graph is not decoration: it is the bookkeeping that decides how many numbers the model needs, which inference algorithm is cheap, and which independence statements you are assuming.

Four ideas build the whole topic:

1. A joint table over `n` binary variables needs `2^n − 1` free numbers. That is the disease.
2. A **Bayesian network** is a directed acyclic graph (DAG) whose factorization cuts the table into conditional tables. That is one cure.
3. A **Markov random field** (MRF) drops the arrows and uses clique potentials plus a normalizer `Z`. That is the other cure, better for symmetric interactions.
4. **Plate notation** is the drawing shorthand for "this little graph repeats `N` times". That is how the same ideas survive contact with real data sets.

The rest of this note takes each in turn, then shows where inference enters, because the normalizer `Z` is exactly where the trouble comes back.

---

## 1. The problem with giant probability tables

### A concrete clinic

Take a small diagnostic system. Three diseases — cold, flu, allergies — and four symptoms — fever, cough, runny nose, fatigue. Every variable is binary: present or absent.

A brute-force model stores the joint distribution over all seven variables: one probability for each of `2^7 = 128` assignments. The entries must sum to one, so the table has `127` free numbers.

That is small enough to write by hand. Now grow the clinic: ten more diseases and twenty more symptoms, so 30 binary variables. The table has `2^30 = 1,073,741,824` rows, or `2^30 − 1 = 1,073,741,823` free numbers. At 8 bytes per number that is about 8.6 GB for a model of 30 yes/no questions. A hundred variables gives `2^100 − 1 ≈ 1.27 × 10^30` numbers, which no machine will ever store.

### Two costs, not one

Storage is the visible cost. The hidden cost is data. To estimate `2^n` numbers you need to see every assignment often enough to get a reliable count. With 30 binary variables, most of the billion cells will never appear in any realistic data set, so most of the table is pure guesswork. More parameters also means more variance: the model can fit noise it has no evidence about.

### Why the table is mostly waste

The table treats every variable as potentially interacting with every other. In the clinic that is absurd: a patient's fever depends on flu, not on whether the hospital car park is full. Most conditional probabilities differ only slightly from what you would get by ignoring most of the conditioning variables.

So the modelling move is: write down which variables directly influence which, and assume everything else is independent once those direct parents are known. That assumption is a **conditional independence** assumption, and it is what makes the table collapse.

The price is honest: a graphical model does not represent every distribution. It represents the ones that respect its independence assumptions. If the assumptions are wrong, the model is compact and wrong. The graph is a claim about the world, not a fact about it.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Left: a joint probability table with one row per assignment, 2 to the n rows, which is 128 rows for 7 variables. Right: a bar chart on a log scale, 127 numbers for 7 variables, about 10 to the 9 for 30 variables, and about 10 to the 30 for 100 variables.">
<text class="h" x="16" y="22">One joint table</text>
<rect class="bx" x="16" y="40" width="180" height="160"/>
<line class="gr" x1="16" y1="60" x2="196" y2="60"/>
<line class="gr" x1="16" y1="80" x2="196" y2="80"/>
<line class="gr" x1="16" y1="100" x2="196" y2="100"/>
<line class="gr" x1="16" y1="120" x2="196" y2="120"/>
<line class="gr" x1="16" y1="140" x2="196" y2="140"/>
<line class="gr" x1="16" y1="160" x2="196" y2="160"/>
<line class="gr" x1="16" y1="180" x2="196" y2="180"/>
<text class="s mono m" x="26" y="54">0 0 0 … 0</text>
<text class="s mono m" x="26" y="74">0 0 0 … 1</text>
<text class="s mono m" x="26" y="94">0 0 1 … 0</text>
<text class="s mono m" x="26" y="114">0 0 1 … 1</text>
<text class="s mono m" x="106" y="140" text-anchor="middle">⋮</text>
<text class="s mono m" x="26" y="164">1 1 0 … 1</text>
<text class="s mono m" x="26" y="184">1 1 1 … 1</text>
<text class="s m" x="106" y="222" text-anchor="middle">one row per assignment</text>
<text class="s mono ac" x="106" y="242" text-anchor="middle">2ⁿ rows</text>
<path class="gr" d="M214,20 V236"/>
<path class="ln" d="M240,200 H460"/>
<path class="ln" d="M240,200 V40"/>
<rect class="bxa" x="260" y="190" width="40" height="10"/>
<rect class="bxa" x="330" y="158" width="40" height="42"/>
<rect class="bxa" x="400" y="60" width="40" height="140"/>
<text class="s mono" x="280" y="184" text-anchor="middle">127</text>
<text class="s mono" x="350" y="152" text-anchor="middle">10⁹</text>
<text class="s mono" x="420" y="54" text-anchor="middle">10³⁰</text>
<text class="s m" x="280" y="216" text-anchor="middle">n = 7</text>
<text class="s m" x="350" y="216" text-anchor="middle">n = 30</text>
<text class="s m" x="420" y="216" text-anchor="middle">n = 100</text>
<text class="s m" x="350" y="242" text-anchor="middle">log scale: each extra variable doubles it</text>
</svg>
<figcaption>The joint table has one row per assignment; on a log scale the growth is a straight line, which is why nobody stores the full table.</figcaption>
</figure>

---

## 2. Drawing the story: Bayesian networks

### Definition

A **Bayesian network** is a DAG whose nodes are random variables and whose edges point from parent to child. Each node carries a conditional distribution given its parents. The joint distribution is the product

```text
P(x₁, …, xₙ) = ∏ P(xᵢ | parents(xᵢ))
```

Why is that valid? Start from the chain rule, which holds for any ordering:

```text
P(x₁, …, xₙ) = P(x₁) P(x₂ | x₁) ⋯ P(xₙ | x₁, …, xₙ₋₁)
```

Topologically order the nodes so parents come first. For node `xᵢ`, every variable earlier in the order that is *not* a parent is a non-descendant. The local Markov property says `xᵢ` is independent of its non-descendants given its parents, so the long conditioning list collapses to just the parents. The chain rule becomes the factorization above.

### Conditional probability tables

When the variables are discrete, each factor is a **conditional probability table** (CPT). A node with `r` states and parents with `q = ∏ r_j` joint states needs a table with `r × q` cells, but each row must sum to one, so it has `(r − 1) × q` free numbers.

For the clinic, every variable is binary and the tables are:

| Variable | Parents | Free numbers |
|---|---|---:|
| Cold | none | 1 |
| Flu | none | 1 |
| Allergies | none | 1 |
| Fever | Flu | 2 |
| Cough | Cold, Flu | 4 |
| Runny nose | Cold, Allergies | 4 |
| Fatigue | Flu, Allergies | 4 |
| **Total** | | **17** |

Seventeen numbers replace 127. The saving comes entirely from the missing edges: each parent you drop halves the table.

### How much does the graph buy?

For `n` binary variables where no node has more than `k` parents, each CPT has at most `2^k` entries, so the whole network has at most `n · 2^k` numbers instead of `2^n`. Ten variables with at most three parents: at most 80 entries instead of 1024. The saving is exponential in the gap between `n` and `k`.

Two boundary cases are worth remembering:

- A fully connected DAG, where each node depends on all earlier ones, needs `1 + 2 + 4 + … + 2^{n−1} = 2^n − 1` numbers. No saving at all. The graph alone does not help; sparsity does.
- A naive Bayes classifier, one class node pointing to every feature, needs `(K − 1) + K(V − 1)` numbers for a `K`-class, `V`-valued feature. That is the cheapest possible directed model, and it is exactly the "assume features independent given the class" assumption.

### Reading independence off the graph: d-separation

The graph is an independence oracle. For two nodes `X` and `Z`, ask whether every path between them is **blocked** by a set of observed nodes `O`. If every path is blocked, `X` and `Z` are **d-separated** given `O`, and the model implies they are conditionally independent.

There are exactly three junction patterns to check on a path:

- **Chain** `X → Y → Z`: blocked when `Y` is observed. `Y` screens off `X` from `Z`.
- **Fork** `X ← Y → Z`: blocked when `Y` is observed. The common cause screens off its effects.
- **Collider** `X → Y ← Z`: blocked when `Y` is **not** observed (and no descendant of `Y` is observed). Observing the common effect *opens* the path.

The collider is the one that surprises people. Two independent causes of the same symptom become dependent once you see the symptom: if the patient coughs and you rule out a cold, flu becomes more likely. Pearl called this **explaining away**. It is also why conditioning on a collider can create a spurious association in an analysis, which is a central lesson of causal inference.

The full test just applies these three rules along every path: a path is active only if every junction on it is active. Equivalently, bounce a ball along the edges ("Bayes ball") and see whether it can reach the target.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three junction patterns. Chain X to Y to Z and fork X from Y to Z let information flow when the middle is hidden and block it when the middle is seen. Collider X to Y from Z is blocked when hidden and flows when seen.">
<defs><marker id="t098r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="289" y="34" text-anchor="middle">middle hidden</text>
<text class="s m" x="399" y="34" text-anchor="middle">middle seen</text>
<text class="s m" x="8" y="48">chain</text>
<rect class="bx" x="8" y="54" width="52" height="30" rx="4"/>
<text class="s" x="34" y="74" text-anchor="middle">X</text>
<rect class="bxa" x="76" y="54" width="52" height="30" rx="4"/>
<text class="s" x="102" y="74" text-anchor="middle">Y</text>
<rect class="bx" x="144" y="54" width="52" height="30" rx="4"/>
<text class="s" x="170" y="74" text-anchor="middle">Z</text>
<path class="ln" d="M60,69 H74" marker-end="url(#t098r3a)"/>
<path class="ln" d="M128,69 H142" marker-end="url(#t098r3a)"/>
<rect class="bxo" x="244" y="55" width="90" height="28" rx="4"/>
<text class="s ok" x="289" y="74" text-anchor="middle">flows</text>
<rect class="bxw" x="354" y="55" width="90" height="28" rx="4"/>
<text class="s wa" x="399" y="74" text-anchor="middle">blocked</text>
<text class="s m" x="8" y="128">fork</text>
<rect class="bx" x="8" y="134" width="52" height="30" rx="4"/>
<text class="s" x="34" y="154" text-anchor="middle">X</text>
<rect class="bxa" x="76" y="134" width="52" height="30" rx="4"/>
<text class="s" x="102" y="154" text-anchor="middle">Y</text>
<rect class="bx" x="144" y="134" width="52" height="30" rx="4"/>
<text class="s" x="170" y="154" text-anchor="middle">Z</text>
<path class="ln" d="M76,149 H62" marker-end="url(#t098r3a)"/>
<path class="ln" d="M128,149 H142" marker-end="url(#t098r3a)"/>
<rect class="bxo" x="244" y="135" width="90" height="28" rx="4"/>
<text class="s ok" x="289" y="154" text-anchor="middle">flows</text>
<rect class="bxw" x="354" y="135" width="90" height="28" rx="4"/>
<text class="s wa" x="399" y="154" text-anchor="middle">blocked</text>
<text class="s m" x="8" y="208">collider</text>
<rect class="bx" x="8" y="214" width="52" height="30" rx="4"/>
<text class="s" x="34" y="234" text-anchor="middle">X</text>
<rect class="bxa" x="76" y="214" width="52" height="30" rx="4"/>
<text class="s" x="102" y="234" text-anchor="middle">Y</text>
<rect class="bx" x="144" y="214" width="52" height="30" rx="4"/>
<text class="s" x="170" y="234" text-anchor="middle">Z</text>
<path class="ln" d="M60,229 H74" marker-end="url(#t098r3a)"/>
<path class="ln" d="M144,229 H130" marker-end="url(#t098r3a)"/>
<rect class="bxw" x="244" y="215" width="90" height="28" rx="4"/>
<text class="s wa" x="289" y="234" text-anchor="middle">blocked</text>
<rect class="bxo" x="354" y="215" width="90" height="28" rx="4"/>
<text class="s ok" x="399" y="234" text-anchor="middle">flows</text>
<text class="s ac" x="240" y="282" text-anchor="middle">the collider flips the rule: seeing the middle opens the path</text>
</svg>
<figcaption>Chains and forks are blocked by observing the middle; a collider is opened by observing the middle (or a descendant), which is explaining away.</figcaption>
</figure>

### The Markov blanket

If you only care about one node, the rest of the graph can be summarized by its **Markov blanket**: the node is independent of everything else given the blanket. In a DAG the blanket is the node's parents, its children, and the other parents of those children. In an undirected model it is simply the neighbours.

### What Bayesian networks are good and bad at

Good: they have a generative story (sample roots, then children), they are easy to sample from, they handle missing data naturally, and they express causal assumptions in a readable way. They are the natural language for diagnosis, naive Bayes, hidden Markov models, Kalman filters, topic models, VAEs, and much of probabilistic programming.

Bad: a DAG can only express certain independence patterns. Some distributions have no **perfect map** at all (the noisy-XOR distribution is the standard counterexample), and several different DAGs can encode exactly the same independencies. Two graphs with the same skeleton and the same colliders are **I-equivalent**; you cannot tell them apart from observational data alone.

Also: arrows do not have to mean causation. `X → Y` and `X ← Y` can be I-equivalent, and a purely predictive model may point arrows in whichever direction makes the factorization convenient.

---

## 3. When there's no arrow direction: Markov random fields

### Symmetric interactions

Some relationships have no natural direction. Neighbouring pixels in an image tend to have similar colours, but neither causes the other. Two atoms in contact interact, but the interaction is symmetric. Friends influence each other's opinions, but who influences whom is not the point.

For these, use an undirected graph. The model is a **Markov random field** (MRF), also called a Markov network or undirected graphical model.

### Definition and the energy view

Attach a non-negative **potential** (or factor) `ψ_c` to each clique `c` of the graph. Then

```text
P(x) = (1 / Z) ∏ ψ_c(x_c),      Z = ∑_x ∏ ψ_c(x_c)
```

The potentials are compatibility scores, not probabilities; they need not sum to one. `Z` is the **partition function**, a normalizer that makes the whole thing sum to one. Any positive potential can be written as `ψ_c = exp(−E_c)`, so the same distribution is a Gibbs distribution `P(x) = exp(−E(x)) / Z` with energy `E(x) = ∑ E_c(x_c)`. Low energy means high probability. That is the statistical-mechanics language.

### Hammersley–Clifford

Why is clique factorization the right form for an undirected graph? The **Hammersley–Clifford theorem** says that a strictly positive distribution satisfies the Markov properties of an undirected graph `G` if and only if it factorizes as a product of potentials over the cliques of `G`. It is the undirected counterpart of the Bayesian network factorization, and it is the reason MRFs and Gibbs distributions are usually treated as the same object. Strict positivity matters: distributions with hard zero constraints can fail to factorize (Moussouris 1974).

### The Ising model

The prototype MRF is the **Ising model** from statistical mechanics: binary spins `s_i ∈ {−1, +1}` on a lattice with energy

```text
E(s) = −J ∑_{i~j} s_i s_j − h ∑_i s_i
```

`J` controls how strongly neighbours want to agree, `h` is an external field. At `J > 0` the model is ferromagnetic, and the 2D square lattice has a phase transition at a critical temperature (Onsager's exact solution). It is the same mathematics as a binary image denoiser, a Hopfield network, or a spin glass.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A 3 by 3 grid of binary pixels joined to their neighbours by undirected edges. Each edge carries a potential psi. The joint is one over Z times the product of the potentials, and Z sums over 2 to the 9, which is 512, settings.">
<path class="ln" d="M68,60 H92"/>
<path class="ln" d="M128,60 H152"/>
<path class="ln" d="M68,120 H92"/>
<path class="ln" d="M128,120 H152"/>
<path class="ln" d="M68,180 H92"/>
<path class="ln" d="M128,180 H152"/>
<path class="ln" d="M50,78 V102"/>
<path class="ln" d="M50,138 V162"/>
<path class="ln" d="M110,78 V102"/>
<path class="ln" d="M110,138 V162"/>
<path class="ln" d="M170,78 V102"/>
<path class="ln" d="M170,138 V162"/>
<text class="s ac" x="80" y="50" text-anchor="middle">ψ</text>
<circle class="bxa" cx="50" cy="60" r="18"/>
<text class="s" x="50" y="65" text-anchor="middle">1</text>
<circle class="bxa" cx="110" cy="60" r="18"/>
<text class="s" x="110" y="65" text-anchor="middle">1</text>
<circle class="bx" cx="170" cy="60" r="18"/>
<text class="s" x="170" y="65" text-anchor="middle">0</text>
<circle class="bxa" cx="50" cy="120" r="18"/>
<text class="s" x="50" y="125" text-anchor="middle">1</text>
<circle class="bx" cx="110" cy="120" r="18"/>
<text class="s" x="110" y="125" text-anchor="middle">0</text>
<circle class="bx" cx="170" cy="120" r="18"/>
<text class="s" x="170" y="125" text-anchor="middle">0</text>
<circle class="bx" cx="50" cy="180" r="18"/>
<text class="s" x="50" y="185" text-anchor="middle">0</text>
<circle class="bx" cx="110" cy="180" r="18"/>
<text class="s" x="110" y="185" text-anchor="middle">0</text>
<circle class="bxa" cx="170" cy="180" r="18"/>
<text class="s" x="170" y="185" text-anchor="middle">1</text>
<text class="s m" x="110" y="222" text-anchor="middle">each edge scores how well</text>
<text class="s m" x="110" y="240" text-anchor="middle">its two values agree</text>
<text class="s mono" x="110" y="264" text-anchor="middle">9 pixels, 12 edges</text>
<path class="gr" d="M216,20 V264"/>
<text class="s mono" x="234" y="48">P(x) = 1/Z · ∏ ψc(xc)</text>
<text class="s" x="234" y="88">Z = sum over every setting</text>
<text class="s mono ac" x="234" y="114">3×3 grid: 2⁹ = 512</text>
<text class="s mono wa" x="234" y="154">100×100 image: 2¹⁰⁰⁰⁰</text>
<text class="s" x="234" y="194">exact inference is</text>
<text class="s" x="234" y="212">#P-complete in general</text>
<text class="s m" x="234" y="246">so we sample or approximate</text>
</svg>
<figcaption>Each edge carries a score for its two neighbours; `Z` must add up every setting of every pixel, which grows as `2ⁿ`.</figcaption>
</figure>

### Directed versus undirected

- **Directed** models encode a generative story and are easy to sample. **Undirected** models encode symmetric compatibility and are better at cyclic dependencies (grids, spatial data, relational data).
- Every Bayesian network can be converted to an MRF by **moralization**: connect the parents of every node, then drop the arrowheads. The resulting MRF has `Z = 1` because the CPTs already normalize. The reverse conversion needs a chordal graph and can blow up into a much larger DAG.
- MRFs are more general in what they can represent, but harder to interpret and much harder to normalize.

### Conditional random fields

A **conditional random field** (CRF) is an MRF of the conditional distribution `P(y | x)`:

```text
P(y | x) = (1 / Z(x)) ∏ ψ_c(x_c, y_c)
```

The partition function now depends on the input `x`, which is always observed at prediction time. CRFs are the standard model for structured prediction (sequence labelling, segmentation, OCR): they model the label dependencies without wasting parameters on modelling the inputs. Lafferty, McCallum and Pereira introduced them in 2001.

### Why `Z` is the villain

To compute `Z` you sum a product over every assignment of every variable. For `n` binary variables that is `2^n` terms. On a 3×3 grid it is 512 terms, trivial. On a 100×100 image it is `2^10000` terms, impossible. Exact inference in a general MRF is #P-complete; even approximating `Z` is hard in the worst case. Special structure saves you: trees are linear-time, and graphs of bounded treewidth are exponential only in the treewidth.

---

## 4. Plate notation: repetition without redrawing

### The problem

The clinic graph describes one patient. Real data has a thousand patients. Each patient has their own diseases and symptoms, but all patients share the same prevalence rates and the same symptom-disease relationships. Drawing a thousand copies of the graph is absurd, and drawing one copy loses the distinction between "shared" and "per patient".

### The notation

Draw a rectangle (a **plate**) around the part that repeats, and put the repetition count in a corner. Everything inside the plate is copied `N` times with an index; everything outside is shared. Links that cross the plate boundary are replicated once per copy.

Two conventions carry most of the meaning:

- **Shaded** node = observed data. **Unshaded** node = latent (hidden) variable or parameter.
- **Inside** the plate = indexed by the repetition. **Outside** = one shared copy.

Plates nest. Documents contain words: an outer plate over documents, an inner plate over the words in each document. Departments contain patients: an outer plate over departments, an inner plate over patients within a department.

A plate is shorthand for a product of independent copies, not a for-loop in a program. The semantics are: the subgraph is duplicated `N` times, the variables in it get an index, and any edge crossing the boundary is copied. That is exactly the assumption "conditional on the shared parameters, the copies are independent".

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A plate containing one patient: theta, the shared disease rates, sits outside a rectangle labelled N equals 1000. Inside, Disease sub i points to Symptoms sub i. The symptom node is observed. The plate repeats the subgraph a thousand times.">
<defs><marker id="t098r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="190" y="20" width="100" height="36" rx="4"/>
<text x="240" y="43" text-anchor="middle">θ</text>
<text class="s m" x="310" y="42">disease rates, shared</text>
<path class="ln" d="M240,56 V78" marker-end="url(#t098r4a)"/>
<rect class="bx dash" x="60" y="80" width="360" height="190" rx="8"/>
<text class="s mono m" x="405" y="255" text-anchor="end">N = 1000</text>
<rect class="bxa" x="180" y="110" width="120" height="36" rx="4"/>
<text class="s" x="240" y="133" text-anchor="middle">Disease_i</text>
<path class="ln" d="M240,146 V188" marker-end="url(#t098r4a)"/>
<rect class="bx" x="180" y="190" width="120" height="36" rx="4"/>
<text class="s" x="240" y="213" text-anchor="middle">Symptoms_i</text>
<text class="s m" x="240" y="246" text-anchor="middle">observed</text>
<text class="s m" x="240" y="292" text-anchor="middle">one box means "repeat this part 1000 times"</text>
<text class="s m" x="240" y="310" text-anchor="middle">θ stays outside: one copy for everyone</text>
</svg>
<figcaption>The plate is a loop in disguise: the inner graph is copied once per patient, while θ stays outside as the shared parameter.</figcaption>
</figure>

### Where it comes from

Wray Buntine's 1994 JAIR paper "Operations for Learning with Graphical Models" introduced plates as a notation for data analysis and empirical learning. The figure of Latent Dirichlet Allocation (Blei, Ng & Jordan 2003) made plates famous: an outer plate over documents, an inner plate over words, `α` and `β` outside as Dirichlet parameters, `w` shaded because the words are observed, `θ`, `z` unshaded because they are latent. Probabilistic programming systems (BUGS/WinBUGS, PyMC) use plate diagrams in their documentation; Stan's language expresses the same repeated structure with explicit loops and arrays.

### Reading a plate diagram

1. Find the outermost plates. Each one is an index that varies over a data set.
2. Anything outside all plates is a global parameter.
3. Anything shaded is data; anything unshaded must be inferred.
4. An arrow that crosses a plate boundary means "every copy depends on the same outer variable".
5. A variable inside a plate but with no edge to the outer index is still copied; if it is the *same* variable in every copy it should have been outside.

### Pitfalls

- Plates encode **conditional** independence given shared parents, not marginal independence. Two words in the same document are dependent because they share `θ_d`.
- A plate is not a loop over a Python list. The index is part of the variable's identity: `w_ij` and `w_i'j` are different random variables.
- Shading is a modelling choice, not a property of the variable. The same node can be observed in one diagram and latent in another.
- Nested plates multiply: 1000 documents × 500 words each is 500,000 word variables, not 1500 (= 1000 + 500).

---

## 5. Inference: where the graph pays off

A graphical model is a map; inference uses the map. The standard query is `P(Q | E = e)`: given evidence `E`, what is the distribution of query variables `Q`?

### Exact inference

**Variable elimination** (VE) sums out variables one at a time. Eliminating a variable means multiplying every factor that mentions it and then summing it out, producing a new factor over the remaining variables. On a chain this is dynamic programming and costs `O(n k²)` instead of `O(k^n)`. On a general graph the cost is `O(n k^{M+1})` where `M` is the size of the largest intermediate factor. The best elimination order is NP-hard to find, but heuristics (min-fill, min-weight, min-neighbours) work well in practice.

**Junction tree / belief propagation** caches the intermediate factors so that many queries can be answered after one pass. The graph is clustered into a tree of cliques satisfying the running intersection property; message passing on that tree gives exact marginals. Its cost is exponential in the largest cluster, which is essentially the treewidth plus one.

The complexity is structural: a tree is linear, a grid needs clusters of size proportional to its width, and a fully connected graph needs one cluster with all `n` variables, i.e. the original table back again.

### Why approximation

Exact inference in Bayesian networks is NP-hard (Cooper 1990), and approximating it is also NP-hard in the worst case (Dagum & Luby 1993). For MRFs, computing `Z` is #P-complete. So real models use approximations:

- **Sampling (MCMC)**: draw samples from the posterior; Metropolis–Hastings, Gibbs, Hamiltonian Monte Carlo, NUTS. Unbiased asymptotically, but slow and hard to diagnose.
- **Variational inference (VI)**: pick a tractable family `q`, maximize the ELBO, a lower bound on the log evidence. Fast and deterministic, but biased and often underestimates uncertainty.
- **Amortized VI**: train a neural network to map observations to `q` (the VAE encoder).
- **Loopy belief propagation**: run the tree algorithm on a graph with cycles and hope. Often works, no guarantees.

Those are the subjects of the next two topics (99: sampling, 100: variational inference). The point for this topic is that the graph gives you the factorization that all of them exploit.

---

## 6. Traps and gotchas

1. **A dense graph undoes the compression.** A CPT with `k` binary parents has `2^k` rows. A node with 20 parents is a million-row table. The model is only compact if the in-degree stays small.
2. **The arrow is not the causation.** `X → Y` is a factorization choice. Only an explicitly causal model (with do-semantics) supports interventional claims.
3. **Conditioning can create dependence.** Colliders and their descendants do this. Selecting on a symptom can make two diseases look associated.
4. **`Z` is not optional.** Dropping it turns a probability into an unnormalized score. Most MRF algorithms spend their time on `Z` or on its gradient.
5. **The potential is not a probability.** `ψ(x) = 10` is fine; `ψ(x) = 10` for every `x` is also fine and means the factor is irrelevant.
6. **The graph is an assumption.** d-separation tells you what follows from the model, not what is true in the data. Testable implications require the graph to be right.
7. **Different graphs can be the same model.** I-equivalent DAGs (same skeleton, same colliders) encode the same independencies; do not read direction into them.
8. **Plates hide shared parents.** Words in a document are not independent; they share the topic proportions.

---

## 7. Code

A small numerical check of the two counts. `params` computes the free numbers in a binary Bayesian network; the second block enumerates a 3×3 Ising grid to compute `Z` exactly.

```python
import itertools
import numpy as np

def cpt_params(states, parents):
    rows = 2 ** len(parents)            # parent configurations
    return (states - 1) * rows          # one constraint per row

net = {"Cold": [], "Flu": [], "Allergies": [],
       "Fever": ["Flu"], "Cough": ["Cold", "Flu"],
       "Runny": ["Cold", "Allergies"], "Fatigue": ["Flu", "Allergies"]}
print(sum(cpt_params(2, pa) for pa in net.values()))    # 17
print(2 ** 7 - 1)                                      # 127

edges = [(i, i + 1) for i in range(9) if i % 3 < 2] + [(i, i + 3) for i in range(6)]
Z = 0.0
for spins in itertools.product([-1, 1], repeat=9):
    energy = -sum(spins[i] * spins[j] for i, j in edges)
    Z += np.exp(-energy)                                # beta = 1
print(len(edges), Z)                                   # 12 edges, sum over 512 settings
```

The first line of output is the whole point of a Bayesian network: 17 numbers instead of 127. The second loop is the whole problem with an MRF: `Z` needs every one of the `2^9` assignments, and the count doubles with every pixel you add.

---

## 8. Recall

1. How many free numbers does a joint distribution over 8 binary variables have?
2. In the clinic network, why does `P(Fever | Flu)` need 2 numbers while `P(Cough | Cold, Flu)` needs 4?
3. Does observing the middle of a chain block it or open it? What about a collider?
4. Why is `Z` intractable for a large MRF?
5. What does a shaded node inside a plate mean?
6. What is the difference between a Bayesian network and an MRF besides the arrows?

<details><summary>Answers</summary>

1. `2^8 − 1 = 255`.
2. One row per parent configuration, one free number per row: 2 rows for one binary parent, 4 rows for two.
3. A chain or fork is blocked by observing the middle; a collider is blocked when the middle is hidden and opened when it is observed.
4. `Z` sums the product of potentials over all `2^n` assignments (more for non-binary variables), and exact inference is #P-complete in general.
5. That the variable is observed data in every copy, not something to infer.
6. The DAG factorizes into normalized conditionals and has a generative direction; the MRF factorizes into unnormalized clique potentials and needs `Z`. Every BN is an MRF after moralization, but not every MRF is a compact BN.

</details>

---

## 9. Sources

Primary and textbook sources:

- Judea Pearl, *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference*, Morgan Kaufmann, 1988. The canonical early treatment of Bayesian networks, d-separation and belief propagation.
- Daphne Koller and Nir Friedman, *Probabilistic Graphical Models: Principles and Techniques*, MIT Press, 2009. Chapters 3 (directed models), 4 (undirected models), 9 (inference) and 17 (Markov networks).
- Christopher Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006. Chapter 8, graphical models.
- Kevin Murphy, *Probabilistic Machine Learning: An Introduction*, MIT Press, 2022. Chapter 10, probabilistic graphical models.
- Steffen Lauritzen, *Graphical Models*, Oxford University Press, 1996.
- David MacKay, *Information Theory, Inference, and Learning Algorithms*, Cambridge University Press, 2003. Chapters 16 and 20.
- J. M. Hammersley and P. Clifford, "Markov fields on finite graphs and lattices", 1971 (unpublished manuscript). The origin of the Hammersley–Clifford theorem.
- Julian Besag, "Spatial interaction and the statistical analysis of lattice systems", *Journal of the Royal Statistical Society B* 36:192–236, 1974.
- Ernst Ising, "Beitrag zur Theorie des Ferromagnetismus", *Zeitschrift für Physik* 31:253–258, 1925.
- Wray Buntine, "Operations for learning with graphical models", *Journal of Artificial Intelligence Research* 2:159–225, 1994. Introduces plate notation.
- David Blei, Andrew Ng and Michael Jordan, "Latent Dirichlet allocation", *Journal of Machine Learning Research* 3:993–1022, 2003. The famous plate diagram.
- John Lafferty, Andrew McCallum and Fernando Pereira, "Conditional random fields: probabilistic models for segmenting and labeling sequence data", ICML, 2001.
- Gregory Cooper, "The computational complexity of probabilistic inference using Bayesian belief networks", *Artificial Intelligence* 42:393–405, 1990.
- Paul Dagum and Michael Luby, "Approximating probabilistic inference in Bayesian belief networks is NP-hard", *Artificial Intelligence* 60:141–153, 1993.
- Frank Kschischang, Brendan Frey and Hans-Andrea Loeliger, "Factor graphs and the sum-product algorithm", *IEEE Transactions on Information Theory* 47:498–519, 2001.
- Steffen Lauritzen and David Spiegelhalter, "Local computations with probabilities on graphical structures and their application to expert systems", *Journal of the Royal Statistical Society B* 50:157–224, 1988.
- Thomas Verma and Judea Pearl, "Equivalence and synthesis of causal models", UAI, 1990. The Bayes-ball test.
- C. K. Chow and C. N. Liu, "Approximating discrete probability distributions with dependence trees", *IEEE Transactions on Information Theory* 14:462–467, 1968.
- Martin Wainwright and Michael Jordan, "Graphical models, exponential families, and variational inference", *Foundations and Trends in Machine Learning* 1:1–305, 2008.

Secondary sources consulted:

- Stanford CS228 notes: "Bayesian networks" (representation/directed), "Markov random fields" (representation/undirected), "Variable elimination", "Junction tree algorithm", "Structure learning".
- Wikipedia summaries and articles: Bayesian network, Markov random field, Hammersley–Clifford theorem, Ising model, Plate notation, Factor graph, Conditional probability table, Belief propagation, Graphical model, Latent Dirichlet allocation, Naive Bayes classifier.
- Wray Buntine's arXiv abstract, cs/9412102.
- The JMLR LDA abstract page.
