# Probabilistic Models & Inference

*Graphical Models · VI · MCMC*

## Idea
Graphical models draw which variables directly affect which, so a huge probability table splits into small tables. Then we answer questions with exact inference, or with two approximate families: sampling (MCMC) and optimization (variational inference).

## Picture
```mermaid
flowchart TD
    accTitle: Probabilistic Models & Inference
    accDescr: Flowchart: Giant joint table grows exponentially; Graphical model; Bayesian network directed, causal story; Markov random field undirected, potentials; Inference question; Exact ...
  J["Giant joint table<br/>grows exponentially"] --> G["Graphical model"]
  G --> BN["Bayesian network<br/>directed, causal story"]
  G --> MRF["Markov random field<br/>undirected, potentials"]
  G --> I["Inference question"]
  I --> EX["Exact<br/>variable elimination, belief propagation, junction tree"]
  I --> AP["Approximate"]
  AP --> MC["Sampling: MCMC<br/>Metropolis-Hastings, Gibbs, HMC, NUTS"]
  AP --> VI["Optimization: VI<br/>maximize ELBO, mean-field"]
  VI --> AM["Amortized VI<br/>VAE encoder"]
```

Graphical models compress exponentially large joint probability tables by encoding direct variable dependencies. Judea Pearl formalized them in 1980s; they became dominant framework for reasoning under uncertainty. Today backbone of causal inference, medical diagnosis, probabilistic programming, and latent-variable structure inside VAEs.

## The Problem with Giant Probability Tables

Start concrete. Build diagnostic system for small clinic. Patients might have three conditions: **cold**, **flu**, or **allergies**. Doctor observes four symptoms: **fever**, **cough**, **runny nose**, and **fatigue**. Each variable binary — present or absent.

Brute-force representation: joint probability table over every disease-symptom combination. Seven binary variables means 2^7 = 128 combinations, each with its own probability. Sum-to-one constraint leaves 127 numbers.

Manageable now. Clinic grows? Add ten diseases and twenty symptoms. Now 30 binary variables and 2^30 − 1 ≈ one billion entries. Real hospital system with hundreds of variables? Table bigger than atom count in observable universe.

Fundamental problem: joint probability distributions grow exponentially. Need compression. Key insight: most variables do not directly interact with most others. Fever depends on flu, not hospital parking-lot fullness. Write down *which* variables directly influence *which* others, and giant table factors into many small tables.

That is graphical models. Map — literal picture — of which variables talk to which. Have map, math becomes tractable.

## Drawing the Story: Bayesian Networks

**Bayesian network** = directed acyclic graph — DAG — where each node is random variable and each arrow points from cause to effect. “Directed” means arrows have direction. “Acyclic” means you cannot follow arrows in a circle back to start. Family tree for variables: parents influence children, children do not influence parents.

Back to clinic. Cold can cause cough and runny nose. Flu can cause fever, cough, and fatigue. Allergies can cause runny nose and fatigue. Draw graph:

```text
  Cold          Flu         Allergies
   │ \          / | \          / |
   │  \        /  |  \        /  |
   │   ↓      ↓   ↓   ↓     ↓   ↓
   │  Cough  Fever │  Fatigue  Runny Nose
   │    ↑          │    ↑        ↑
   └────┘          └────┘        │
                                 │
   (Cold also causes Cough)   (Allergies also cause Runny Nose)
```

Power of picture: full joint distribution over all seven variables factors into product of small conditional probability tables, one per node:

```text
P(Cold, Flu, Allergies, Fever, Cough, Runny, Fatigue)

  = P(Cold) × P(Flu) × P(Allergies)
    × P(Fever | Flu)
    × P(Cough | Cold, Flu)
    × P(Runny | Cold, Allergies)
    × P(Fatigue | Flu, Allergies)
```

<figure class="dg">
<svg viewBox="0 0 480 324" role="img" aria-label="Clinic Bayesian network: Cold points to Cough and Runny nose; Flu points to Cough, Fever and Fatigue; Allergies point to Fatigue and Runny nose. Each node holds a small table given its parents."><title>Clinic Bayesian network: Cold points to Cough and Runny nose; Flu points to Cough, Fever and Fatigue; Allergies point to Fatigue and Runny nose. Each node holds a small table given its parents.</title><desc>Each arrow goes from cause to effect, and each node only needs a small table given its own parents.</desc>
<defs><marker id="b1302aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="20" width="100" height="46" rx="5"/>
<text x="60" y="39.5" text-anchor="middle">Cold</text>
<text class="s mono m" x="60" y="56.5" text-anchor="middle">P(Cold)</text>
<rect class="bxa" x="190" y="20" width="100" height="46" rx="5"/>
<text x="240" y="39.5" text-anchor="middle">Flu</text>
<text class="s mono m" x="240" y="56.5" text-anchor="middle">P(Flu)</text>
<rect class="bxa" x="356" y="20" width="114" height="46" rx="5"/>
<text x="413" y="39.5" text-anchor="middle">Allergies</text>
<text class="s mono m" x="413" y="56.5" text-anchor="middle">P(Allergies)</text>
<rect class="bx" x="40" y="130" width="136" height="46" rx="5"/>
<text x="108" y="149.5" text-anchor="middle">Cough</text>
<text class="s mono m" x="108" y="166.5" text-anchor="middle">P(·|Cold,Flu)</text>
<rect class="bx" x="190" y="130" width="100" height="46" rx="5"/>
<text x="240" y="149.5" text-anchor="middle">Fever</text>
<text class="s mono m" x="240" y="166.5" text-anchor="middle">P(·|Flu)</text>
<rect class="bx" x="304" y="130" width="146" height="46" rx="5"/>
<text x="377" y="149.5" text-anchor="middle">Fatigue</text>
<text class="s mono m" x="377" y="166.5" text-anchor="middle">P(·|Flu,Allergies)</text>
<rect class="bx" x="156" y="236" width="168" height="46" rx="5"/>
<text x="240" y="255.5" text-anchor="middle">Runny nose</text>
<text class="s mono m" x="240" y="272.5" text-anchor="middle">P(·|Cold,Allergies)</text>
<path class="ln" d="M70,66 L96,128" marker-end="url(#b1302aa)"/>
<path class="ln" d="M214,66 L150,128" marker-end="url(#b1302aa)"/>
<path class="ln" d="M240,66 V128" marker-end="url(#b1302aa)"/>
<path class="ln" d="M266,66 L340,128" marker-end="url(#b1302aa)"/>
<path class="ln" d="M410,66 L400,128" marker-end="url(#b1302aa)"/>
<path class="ln" d="M24,66 V259 H154" marker-end="url(#b1302aa)"/>
<path class="ln" d="M462,66 V259 H326" marker-end="url(#b1302aa)"/>
<text class="s ac" x="240" y="312" text-anchor="middle">7 small tables replace one joint table of 127 numbers</text>
</svg>
<figcaption>Each arrow goes from cause to effect, and each node only needs a small table given its own parents.</figcaption>
</figure>

Each node’s probability depends only on its *parents* in graph. Factoring rule for Bayesian networks. Instead of 127 numbers for full joint table, we need: 1 number for P(Cold), 1 for P(Flu), 1 for P(Allergies), 2 for P(Fever | Flu), 4 for P(Cough | Cold, Flu), 4 for P(Runny | Cold, Allergies), and 4 for P(Fatigue | Flu, Allergies). That’s 17 numbers, not 127. Savings grow exponentially as more variables are added.

Why is throwing away joint probabilities okay? Conditional independence. Drawing arrows this way asserts, for example, that once you know flu status, fever is independent of allergy status. Modeling assumption. Must be roughly right. When right, compression is dramatic.

Each small table — P(Fever | Flu), P(Cough | Cold, Flu), and so on — is a **conditional probability table**, or CPT. Each CPT lists probability of each outcome for every parent combination. Node with no parents (like Cold, Flu, Allergies) has simpler table: single probability.

## When There’s No Arrow Direction: Markov Random Fields

Bayesian networks work when causal story exists — diseases cause symptoms, rain causes wet grass, burglar causes alarm. Sometimes relationships are symmetric. Neighboring pixels in image tend to have similar colors, but neither pixel “causes” other. Amino acids near each other in protein interact, but interaction has no direction.

For these situations, use a **Markov random field** (MRF), also called undirected graphical model. Edges have no arrows. Instead of conditional probability tables, MRFs use **potential functions** — also called **factors** — that score how “compatible” neighboring variable assignments are. High score means values fit together. Low score means they don’t.

Joint distribution in an MRF looks like this:

```text
P(X₁, ..., Xₙ) = (1/Z) × ∏ ψ_c(X_c)
                            cliques c
```

Each ψ_c is potential function over a **clique** — group of variables all connected to each other. Z is **partition function**, normalizing constant that makes probabilities sum to one.

Trouble starts at Z. To compute Z, sum product of all potentials over every possible configuration of every variable. For n binary variables, that’s 2^n terms. Exact probabilities in an MRF are generally intractable — reason we need approximate inference later.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A 3 by 3 grid of binary pixels joined to their neighbors by undirected edges. Each edge has a potential psi. The normalizer Z sums over 2 to the 9, which is 512, settings."><title>A 3 by 3 grid of binary pixels joined to their neighbors by undirected edges. Each edge has a potential psi. The normalizer Z sums over 2 to the 9, which is 512, settings.</title><desc>Each edge carries a score ψ for its two neighbors; Z must add up every setting of every pixel, which grows as 2ⁿ.</desc>
<path class="la" d="M66,60 H104"/>
<path class="ln" d="M50,76 V114"/>
<path class="ln" d="M66,130 H104"/>
<path class="ln" d="M50,146 V184"/>
<path class="ln" d="M66,200 H104"/>
<path class="ln" d="M136,60 H174"/>
<path class="ln" d="M120,76 V114"/>
<path class="ln" d="M136,130 H174"/>
<path class="ln" d="M120,146 V184"/>
<path class="ln" d="M136,200 H174"/>
<path class="ln" d="M190,76 V114"/>
<path class="ln" d="M190,146 V184"/>
<circle class="bxa" cx="50" cy="60" r="16"/>
<text class="s" x="50" y="65" text-anchor="middle">1</text>
<circle class="bxa" cx="50" cy="130" r="16"/>
<text class="s" x="50" y="135" text-anchor="middle">1</text>
<circle class="bx" cx="50" cy="200" r="16"/>
<text class="s" x="50" y="205" text-anchor="middle">0</text>
<circle class="bxa" cx="120" cy="60" r="16"/>
<text class="s" x="120" y="65" text-anchor="middle">1</text>
<circle class="bx" cx="120" cy="130" r="16"/>
<text class="s" x="120" y="135" text-anchor="middle">0</text>
<circle class="bx" cx="120" cy="200" r="16"/>
<text class="s" x="120" y="205" text-anchor="middle">0</text>
<circle class="bx" cx="190" cy="60" r="16"/>
<text class="s" x="190" y="65" text-anchor="middle">0</text>
<circle class="bx" cx="190" cy="130" r="16"/>
<text class="s" x="190" y="135" text-anchor="middle">0</text>
<circle class="bxa" cx="190" cy="200" r="16"/>
<text class="s" x="190" y="205" text-anchor="middle">1</text>
<text class="s ac" x="85" y="50" text-anchor="middle">ψ</text>
<text class="s m" x="120" y="250" text-anchor="middle">9 pixels, 12 edges</text>
<path class="gr" d="M236,20 V250"/>
<text class="s" x="256" y="46">ψ scores one edge:</text>
<text class="s m" x="256" y="64">high if neighbors agree</text>
<text class="s mono" x="256" y="104">P = (1/Z) × all ψ</text>
<text class="s" x="256" y="144">Z = sum over every</text>
<text class="s" x="256" y="162">setting: 2⁹ = 512</text>
<text class="s wa" x="256" y="202">100×100 image:</text>
<text class="s wa" x="256" y="220">2^10000 settings</text>
</svg>
<figcaption>Each edge carries a score ψ for its two neighbors; Z must add up every setting of every pixel, which grows as 2ⁿ.</figcaption>
</figure>

Difference: Bayesian network tells *generative story*: disease happens, then symptoms appear. You can simulate data by following arrows forward. MRF describes *correlations*: variables tend to agree, without saying who caused whom. Bayesian networks fit diagnosis and causal reasoning. MRFs fit images, spatial data, and physics. Ising model from statistical mechanics — granddaddy of undirected models — is an MRF.

## Plate Notation: Handling Repetition Without Losing Your Mind

Back to clinic. Suppose we see not one patient but thousand. Each patient has own diseases and symptoms, but all share same disease prevalence rates and same symptom-disease relationships. Drawing thousand copies of same graph would be absurd.

**Plate notation** solves this with rectangle. Draw variables for one patient, wrap them in box (the “plate”), write “N = 1000” in corner. Everything inside plate repeats N times. Everything outside plate is shared across repetitions.

```text
   θ  ← disease prevalence (shared across all patients)
   │
   ↓
 ┌──────────────────────┐
 │  Disease_i            │
 │     │                 │  N = 1000
 │     ↓                 │
 │  Symptoms_i           │
 └──────────────────────┘
```

Parameter θ sits outside plate — one copy, shared by everyone. Each patient’s disease and symptoms sit inside — own independent copy. This is how you represent model with thousand data points using diagram size of napkin sketch.

Plates can nest. Clinic with multiple departments? Outer plate for departments, inner plate for patients within each department. Notation scales to arbitrarily complex hierarchical models — exactly what probabilistic programming languages like PyMC and Stan are built to handle.

Rule: if variable is specific to each data point, it goes inside plate. If it’s shared across data points (parameter you’re trying to learn), it goes outside. Shaded nodes mean observed data. Unshaded nodes mean latent (hidden) variables. That’s entire visual vocabulary.

## D-Separation: Reading Independence Off the Graph

Here graphical models become powerful, not merely pretty. Given graph, you can determine which variables are conditionally independent of which others *by looking at picture*. No math required. Algorithm is **d-separation**.

Three fundamental connection patterns. Everything else builds from these three. Walk through clinic examples.

**The Chain.** Flu → Fever → HospitalVisit. Flu causes fever, fever causes hospital visit. Without other information, learning flu status tells you something about hospital visit. Once fever is known, learning flu gives no *additional* information about hospital visit. Fever “screens off” flu from hospital visit. Observing middle variable blocks information flow.

**The Fork.** Cough ← Cold → RunnyNose. Cold is common cause of both symptoms. If you see cough, you might guess runny nose too, because both suggest cold. If you already know cold is present, cough tells you nothing new about runny nose. Known common cause makes effects independent.

**The Collider.** Common trap. Cold → Cough ← Flu. Both cold and flu can cause cough. Normally, having cold tells you nothing about flu — they’re independent. Observe cough. Then learn patient *doesn’t* have cold. That *increases* belief in flu. Observing common *effect* creates dependency between causes that was not there before. This is **explaining away**.

Collider intuition: when you see effect with multiple possible causes, ruling out one cause makes other causes more likely. Reason conditioning on collider, or any descendant of collider, can introduce bias in statistical analyses — critical insight for causal inference.

<figure class="dg">
<svg viewBox="0 0 480 302" role="img" aria-label="Three patterns. Chain Flu to Fever to Visit and fork Cough from Cold to Runny: information flows when the middle is hidden and is blocked when the middle is seen. Collider Cold to Cough from Flu: blocked when hidden, flows when seen."><title>Three patterns. Chain Flu to Fever to Visit and fork Cough from Cold to Runny: information flows when the middle is hidden and is blocked when the middle is seen. Collider Cold to Cough from Flu: blocked when hidden, flows when seen.</title><desc>Seeing the middle node blocks a chain or a fork, but opens a collider: that is explaining away.</desc>
<defs><marker id="b1302ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="310" y="24" text-anchor="middle">middle</text>
<text class="s m" x="310" y="40" text-anchor="middle">hidden</text>
<text class="s m" x="416" y="24" text-anchor="middle">middle</text>
<text class="s m" x="416" y="40" text-anchor="middle">seen</text>
<text class="s m" x="10" y="66">chain</text>
<rect class="bx" x="10" y="74" width="64" height="34" rx="5"/>
<text class="s" x="42" y="96" text-anchor="middle">Flu</text>
<rect class="bxa" x="102" y="74" width="64" height="34" rx="5"/>
<text class="s" x="134" y="96" text-anchor="middle">Fever</text>
<rect class="bx" x="194" y="74" width="64" height="34" rx="5"/>
<text class="s" x="226" y="96" text-anchor="middle">Visit</text>
<path class="ln" d="M74,91 H100" marker-end="url(#b1302ca)"/>
<path class="ln" d="M166,91 H192" marker-end="url(#b1302ca)"/>
<rect class="bxo" x="264" y="74" width="92" height="34" rx="5"/>
<text class="s ok" x="310" y="96" text-anchor="middle">flows</text>
<rect class="bxw" x="370" y="74" width="92" height="34" rx="5"/>
<text class="s wa" x="416" y="96" text-anchor="middle">blocked</text>
<text class="s m" x="10" y="146">fork</text>
<rect class="bx" x="10" y="154" width="64" height="34" rx="5"/>
<text class="s" x="42" y="176" text-anchor="middle">Cough</text>
<rect class="bxa" x="102" y="154" width="64" height="34" rx="5"/>
<text class="s" x="134" y="176" text-anchor="middle">Cold</text>
<rect class="bx" x="194" y="154" width="64" height="34" rx="5"/>
<text class="s" x="226" y="176" text-anchor="middle">Runny</text>
<path class="ln" d="M102,171 H76" marker-end="url(#b1302ca)"/>
<path class="ln" d="M166,171 H192" marker-end="url(#b1302ca)"/>
<rect class="bxo" x="264" y="154" width="92" height="34" rx="5"/>
<text class="s ok" x="310" y="176" text-anchor="middle">flows</text>
<rect class="bxw" x="370" y="154" width="92" height="34" rx="5"/>
<text class="s wa" x="416" y="176" text-anchor="middle">blocked</text>
<text class="s m" x="10" y="226">collider</text>
<rect class="bx" x="10" y="234" width="64" height="34" rx="5"/>
<text class="s" x="42" y="256" text-anchor="middle">Cold</text>
<rect class="bxa" x="102" y="234" width="64" height="34" rx="5"/>
<text class="s" x="134" y="256" text-anchor="middle">Cough</text>
<rect class="bx" x="194" y="234" width="64" height="34" rx="5"/>
<text class="s" x="226" y="256" text-anchor="middle">Flu</text>
<path class="ln" d="M74,251 H100" marker-end="url(#b1302ca)"/>
<path class="ln" d="M194,251 H168" marker-end="url(#b1302ca)"/>
<rect class="bxw" x="264" y="234" width="92" height="34" rx="5"/>
<text class="s wa" x="310" y="256" text-anchor="middle">blocked</text>
<rect class="bxo" x="370" y="234" width="92" height="34" rx="5"/>
<text class="s ok" x="416" y="256" text-anchor="middle">flows</text>
<path class="gr" d="M258,50 V292"/>
<text class="s ac" x="10" y="296">collider seen = explaining away</text>
</svg>
<figcaption>Seeing the middle node blocks a chain or a fork, but opens a collider: that is explaining away.</figcaption>
</figure>

Full d-separation algorithm checks whether every path between two variables is “blocked” by observed variables, using these three patterns. If every path is blocked, variables are conditionally independent given observations. If even one path is unblocked, they’re dependent.

## Asking Questions: Exact Inference

Graphical model is map. Inference uses map to answer questions. Common question: given observed evidence (patient has fever and cough), what is probability of each unobserved variable (do they have flu)?

For small or nicely structured graphs, we can answer exactly.

**Variable elimination** works by summing out (marginalizing) one variable at a time. Simple idea: if you don’t care about variable, sum over all its possible values. Trace tiny clinic example.

Say we want P(Flu | Cough=yes). We need to eliminate (sum out) Cold, Allergies, Fever, RunnyNose, and Fatigue. Pick elimination order. For each variable, multiply all factors that mention it, sum over its values, and produce new, smaller factor. When unwanted variables are gone, normalize what’s left.

Catch: elimination order matters enormously. Bad order can produce exponentially large intermediate factors. Finding optimal elimination order is NP-hard. In practice, heuristics like “eliminate variable that creates smallest new factor” work well enough.

**Belief propagation** takes different approach: message passing. Each node sends “messages” to neighbors summarizing beliefs. On **trees** — graphs with no loops — this is exact. Messages flow leaves to root, then root back to leaves. Two passes, and every node gets its marginal probability. This is sum-product algorithm: each node talks only to neighbors, and whole system converges in linear time.

On graphs with loops, belief propagation is not exact anymore. But “loopy belief propagation” — same message-passing rules on loopy graph — often works surprisingly well. No convergence guarantee. Sometimes oscillates or diverges. In practice, for error-correcting codes (turbo codes, LDPC codes) and image segmentation, loopy BP has been wildly successful.

There’s also **junction tree algorithm**, which transforms any graph into tree of cliques and then runs exact belief propagation on that tree. General-purpose exact inference algorithm. Cost is exponential in **treewidth** of graph — measure of how “tree-like” graph is. For chain-shaped or tree-shaped graphs, treewidth is small and inference is fast. For densely connected graphs like grid-shaped MRFs over images, treewidth is too large for practical use.

Fundamental tension. Exact inference is beautiful when it works. For most interesting models, graph is too big, too loopy, or too densely connected. Need approximations.

## When Exact Answers Are Too Expensive: The Approximation Fork

Clinic model with seven variables? Exact inference is instant. Hospital network with few hundred variables? Intractable. Continuous latent variables in a VAE or Gaussian process? Exact inference is not even on table.

Field has split into two philosophies for decades. Understanding both is core skill in probabilistic ML.

**Sampling philosophy**: cannot write posterior in closed form, but can draw samples from it. Draw enough samples, estimate any quantity you care about — mean, variance, probability parameter is positive, anything. This family is **Markov chain Monte Carlo** (MCMC).

**Optimization philosophy**: forget true posterior. Pick family of simple distributions and find member closest to true posterior. Turn inference problem into optimization problem. This family is **variational inference** (VI).

Mountain analogy. Sampling sends thousand hikers with altimeters across mountain and averages readings. Slow but accurate. Optimization fits smooth surface to satellite images. Fast but misses craggy details.

Walk through each family. Start with sampling.

## The Sampling Path: MCMC

MCMC idea: construct **Markov chain** — sequence of random states where each state depends only on previous one — whose long-run behavior (its **stationary distribution**) is exactly posterior we want to sample from. Run chain long enough, and collected samples follow p(θ|D), true posterior.

“Monte Carlo” means random sampling to estimate quantities. “Markov chain” describes mechanism generating those samples. Together, MCMC means: generate random samples by running carefully designed chain of random steps.

Make this concrete. Back to clinic, but now with continuous parameter: estimate θ, true prevalence of flu in patient population, given 12 flu cases out of 100 patients.

## Metropolis-Hastings: The Random Walk

**Metropolis-Hastings** is foundational MCMC method, published in 1953 — older than most of computer science. Here is mechanism.

Imagine standing on landscape where height at each point is posterior probability. Goal: spend more time in high regions (likely parameter values) and less time in low regions (unlikely values). You cannot see whole landscape at once. You can only measure height under your feet.

Algorithm: stand at point θ. Propose random step — small random distance in random direction. That gives candidate point θ′. Then check: is proposed point higher or lower than current point?

If θ′ is higher (more probable), move there. Always. If θ′ is lower, you *might* still move there, with probability proportional to how much lower it is. Slightly lower? Probably accept. Dramatically lower? Almost certainly reject and stay put.

Acceptance probability: α = min(1, p(θ′|D) / p(θ|D)). Key part: this ratio *cancels normalizing constant*. You never compute intractable denominator in Bayes’ theorem. Ratio of unnormalized posteriors is enough.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Metropolis-Hastings: from the current point at height 0.5, a proposal uphill at height 0.9 is always accepted; a proposal downhill at height 0.25 is accepted with probability 0.5."><title>Metropolis-Hastings: from the current point at height 0.5, a proposal uphill at height 0.9 is always accepted; a proposal downhill at height 0.25 is accepted with probability 0.5.</title><desc>Uphill moves are always taken; a downhill move is taken with chance equal to the height ratio, so P(D) never needs computing.</desc>
<defs><marker id="b1302da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b1302db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M30,190 H450"/>
<path class="la" d="M30.0,189.6 L33.0,189.5 L36.0,189.4 L39.0,189.4 L42.0,189.3 L45.0,189.1 L48.0,189.0 L51.0,188.9 L54.0,188.7 L57.0,188.5 L60.0,188.3 L63.0,188.0 L66.0,187.8 L69.0,187.5 L72.0,187.1 L75.0,186.7 L78.0,186.3 L81.0,185.8 L84.0,185.3 L87.0,184.7 L90.0,184.1 L93.0,183.4 L96.0,182.6 L99.0,181.8 L102.0,180.9 L105.0,179.9 L108.0,178.8 L111.0,177.6 L114.0,176.3 L117.0,174.9 L120.0,173.4 L123.0,171.8 L126.0,170.1 L129.0,168.2 L132.0,166.2 L135.0,164.1 L138.0,161.9 L141.0,159.5 L144.0,157.1 L147.0,154.4 L150.0,151.7 L153.0,148.8 L156.0,145.7 L159.0,142.6 L162.0,139.3 L165.0,135.9 L168.0,132.4 L171.0,128.8 L174.0,125.1 L177.0,121.3 L180.0,117.5 L183.0,113.5 L186.0,109.5 L189.0,105.5 L192.0,101.5 L195.0,97.4 L198.0,93.3 L201.0,89.3 L204.0,85.3 L207.0,81.4 L210.0,77.5 L213.0,73.8 L216.0,70.1 L219.0,66.6 L222.0,63.2 L225.0,60.1 L228.0,57.0 L231.0,54.2 L234.0,51.6 L237.0,49.3 L240.0,47.1 L243.0,45.3 L246.0,43.7 L249.0,42.4 L252.0,41.3 L255.0,40.6 L258.0,40.1 L261.0,40.0 L264.0,40.1 L267.0,40.6 L270.0,41.3 L273.0,42.4 L276.0,43.7 L279.0,45.3 L282.0,47.1 L285.0,49.3 L288.0,51.6 L291.0,54.2 L294.0,57.0 L297.0,60.1 L300.0,63.2 L303.0,66.6 L306.0,70.1 L309.0,73.8 L312.0,77.5 L315.0,81.4 L318.0,85.3 L321.0,89.3 L324.0,93.3 L327.0,97.4 L330.0,101.5 L333.0,105.5 L336.0,109.5 L339.0,113.5 L342.0,117.5 L345.0,121.3 L348.0,125.1 L351.0,128.8 L354.0,132.4 L357.0,135.9 L360.0,139.3 L363.0,142.6 L366.0,145.7 L369.0,148.8 L372.0,151.7 L375.0,154.4 L378.0,157.1 L381.0,159.5 L384.0,161.9 L387.0,164.1 L390.0,166.2 L393.0,168.2 L396.0,170.1 L399.0,171.8 L402.0,173.4 L405.0,174.9 L408.0,176.3 L411.0,177.6 L414.0,178.8 L417.0,179.9 L420.0,180.9 L423.0,181.8 L426.0,182.6 L429.0,183.4 L432.0,184.1 L435.0,184.7 L438.0,185.3 L441.0,185.8 L444.0,186.3 L447.0,186.7 L450.0,187.1"/>
<text class="s m" x="450" y="210" text-anchor="end">θ</text>
<text class="s m" x="30" y="210">height = unnormalized posterior</text>
<path class="lo" d="M185.9,107.0 Q206.0,15.0 228.2,47.0" marker-end="url(#b1302da)"/>
<path class="lw" d="M177.9,107.0 Q165.5,85.0 151.1,144.5" marker-end="url(#b1302db)"/>
<circle class="fa" cx="181.878" cy="115" r="6"/>
<circle class="fo" cx="230.152" cy="55" r="6"/>
<circle class="fw" cx="149.105" cy="152.5" r="6"/>
<circle class="fa" cx="40" cy="234" r="6"/>
<text class="s ac" x="56" y="238">now: height 0.5</text>
<circle class="fo" cx="40" cy="258" r="6"/>
<text class="s ok" x="56" y="262">proposal up, 0.9: always move</text>
<circle class="fw" cx="40" cy="282" r="6"/>
<text class="s wa" x="56" y="286">proposal down, 0.25: move with</text>
<text class="s mono wa" x="56" y="310">α = min(1, 0.25 / 0.5) = 0.5</text>
</svg>
<figcaption>Uphill moves are always taken; a downhill move is taken with chance equal to the height ratio, so P(D) never needs computing.</figcaption>
</figure>

```python
import numpy as np

def metropolis_hastings(log_target, initial, n_samples, proposal_std):
    """MH sampler: the random walk through posterior space."""
    samples = np.zeros(n_samples)
    current = initial
    current_lp = log_target(current)
    accepted = 0

    for i in range(n_samples):
        # Propose: take a random step
        proposed = current + np.random.normal(0, proposal_std)
        proposed_lp = log_target(proposed)

        # Accept/reject: compare heights
        # (Working in log space for numerical stability)
        if np.log(np.random.uniform()) < (proposed_lp - current_lp):
            current = proposed
            current_lp = proposed_lp
            accepted += 1

        samples[i] = current

    print(f"Acceptance rate: {accepted / n_samples:.1%}")
    return samples
```

Entire algorithm. Propose, compare, accept or reject, repeat. After enough iterations, histogram of collected samples approximates posterior distribution.

Problem: “enough iterations” can be very large. In one dimension, random walk explores space reasonably fast. In ten dimensions, sluggish. In hundred dimensions, nearly useless. Random walk takes tiny steps, and each step changes parameter value only a little. In high-dimensional spaces, chance of proposing point in high-probability region becomes vanishingly small.

Need smarter ways to move through space.

## Gibbs Sampling: One Variable at a Time

One idea: instead of proposing all parameters at once, update them one at time. For each parameter θᵢ, sample new value from conditional distribution p(θᵢ | everything else). If these conditionals have nice closed forms — common in conjugate models — every proposal is automatically accepted. No rejection. No wasted steps.

This is **Gibbs sampling**. For decades, Bayesian-computation workhorse. Software packages like BUGS and JAGS were built around it. Latent Dirichlet Allocation (topic model) became practical through Gibbs sampling.

Weakness shows up when variables are strongly correlated. Imagine posterior has long, narrow diagonal ridge — like tilted ellipse. Gibbs can move only horizontally or vertically, one variable at time. It takes many tiny steps to crawl along diagonal. Like walking diagonally across city with only north-south/east-west streets. You get there. Lots of zigzagging.

For models with many strongly correlated parameters — most interesting models — we need method that takes big, informed steps along posterior contours.

## Hamiltonian Monte Carlo: Physics to the Rescue

This method made modern Bayesian inference work on real problems. Physics connection is key.

Key insight: replace random walk with physical system. Negative log-posterior becomes landscape — specifically, **potential energy surface**. High-probability regions are valleys (low potential energy); low-probability regions are peaks (high potential energy). Put ball on surface and give random kick. Ball rolls, gaining speed in valleys and slowing on hills, following Hamiltonian mechanics.

Ball needs **momentum** — velocity in parameter space. Each HMC step does two things: randomly sample new momentum (random kick), then simulate ball rolling along surface for fixed number of steps. Final position becomes proposed sample. Because ball follows posterior gradient — rolling downhill into high-probability regions — proposals tend to be far away *and* in high-probability areas.

```text
The physics:
  Position θ     ↔  parameter values
  Potential energy U(θ)  ↔  -log p(θ|D)
  Momentum p     ↔  auxiliary variable (sampled fresh each step)
  Total energy H(θ,p) = U(θ) + K(p)  ↔  potential + kinetic

Hamilton's equations:
  dθ/dt = p           (position changes according to momentum)
  dp/dt = -∇U(θ)      (momentum changes according to gradient)
         = ∇ log p(θ|D)   ← this is the crucial ingredient
```

Gradient — slope of posterior surface — makes HMC dramatically more efficient than random-walk methods. In 100 dimensions, random walk does not know which direction to go. HMC follows gradient, rolling along posterior contours like marble in bowl.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two copies of a narrow tilted ridge. Left: Gibbs moves only along one axis at a time and zigzags slowly. Right: HMC rolls along the ridge with the gradient and travels far in one step."><title>Two copies of a narrow tilted ridge. Left: Gibbs moves only along one axis at a time and zigzags slowly. Right: HMC rolls along the ridge with the gradient and travels far in one step.</title><desc>On a narrow tilted ridge, Gibbs zigzags in tiny axis steps while HMC uses the gradient to glide far along it.</desc>
<defs><marker id="b1302ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="24" text-anchor="middle">Gibbs</text>
<ellipse class="gr" cx="120" cy="140" rx="100" ry="26" transform="rotate(-45 120 140)"/>
<ellipse class="gr" cx="120" cy="140" rx="70" ry="16" transform="rotate(-45 120 140)"/>
<ellipse class="ln" cx="120" cy="140" rx="36" ry="7" transform="rotate(-45 120 140)"/>
<text class="h" x="360" y="24" text-anchor="middle">HMC</text>
<ellipse class="gr" cx="360" cy="140" rx="100" ry="26" transform="rotate(-45 360 140)"/>
<ellipse class="gr" cx="360" cy="140" rx="70" ry="16" transform="rotate(-45 360 140)"/>
<ellipse class="ln" cx="360" cy="140" rx="36" ry="7" transform="rotate(-45 360 140)"/>
<path class="gr" d="M240,12 V270"/>
<path class="lw" d="M72,188 H88 V172 H104 V156 H120 V140 H136 V124 H152 V108 H168 V92"/>
<circle class="fw" cx="72" cy="188" r="4"/>
<circle class="fw" cx="168" cy="92" r="4"/>
<text class="s wa" x="120" y="238" text-anchor="middle">many tiny moves,</text>
<text class="s wa" x="120" y="256" text-anchor="middle">one axis at a time</text>
<path class="la" d="M312,188 C330,175 340,150 360,140 S392,102 410,92" marker-end="url(#b1302ea)"/>
<circle class="fa" cx="312" cy="188" r="4"/>
<text class="s ac" x="360" y="238" text-anchor="middle">one long roll</text>
<text class="s ac" x="360" y="256" text-anchor="middle">along the ridge</text>
</svg>
<figcaption>On a narrow tilted ridge, Gibbs zigzags in tiny axis steps while HMC uses the gradient to glide far along it.</figcaption>
</figure>

But HMC has two hyperparameters to tune: step size (how finely we simulate physics) and number of leapfrog steps (how long ball rolls before stopping). Get these wrong, and HMC can be worse than random walk.

**NUTS** — **No-U-Turn Sampler** — removes this tuning burden. It runs simulation forward and backward in time, builds tree of possible trajectories, and stops when trajectory starts doubling back on itself (“U-turn”). NUTS makes Stan and PyMC practical for working scientists. HMC without hand-tuning. Works well across wide range of models.

Important requirement: HMC needs gradient of log-posterior. Model must be differentiable. Reason modern probabilistic programming languages are built on automatic differentiation engines — PyMC on Aesara/PyTensor, NumPyro on JAX, Stan on its own AD system. They compute gradient for you, so you write model and sampler handles physics.

Formal reason physics simulation preserves right distribution: Hamiltonian dynamics are volume-preserving (Liouville’s theorem) and time-reversible, which guarantees detailed balance. Mental image that helps: ball rolling on posterior surface.

## The Optimization Path: Variational Inference

MCMC gives true posterior — eventually. But “eventually” might mean hours or days of sampling. If you have millions of data points, need answer in milliseconds, or want end-to-end training of deep generative model with gradient descent, sampling is too slow.

Variational inference takes different route. Instead of sampling true posterior, we *approximate* it. Choose family of simple, tractable distributions — maybe Gaussians, maybe something else — and find member closest to true posterior. Inference problem becomes optimization problem, and optimization runs fast.

Earlier mountain analogy. MCMC sends hikers through every ridge and valley. VI takes satellite photo and fits smooth surface matching data. Faster, but can smooth away craggy bits.

“Closest” is measured by **KL divergence**, which quantifies how different one probability distribution is from another. Goal: minimize KL(q || p) — divergence from simple approximation q(θ) to true posterior p(θ|D). But computing this KL divergence requires p(θ|D), exact thing we can’t compute. We seem stuck.

ELBO solves this.

## The ELBO: The Quantity That Makes It All Work

Mathematical identity saves us. Log-evidence — log p(D), total probability of observed data — decomposes as:

```text
log p(D) = ELBO(q) + KL(q || p)
```

Left side is fixed constant (it doesn’t depend on q). KL divergence on right is always non-negative. So ELBO is always less than or equal to log p(D) — **lower bound** on log-evidence. ELBO stands for **Evidence Lower BOund**.

Trick: since log p(D) is constant, maximizing ELBO is *exactly equivalent* to minimizing KL(q || p). We can’t compute KL divergence directly, but we can maximize ELBO and get same target.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Two bars of the same height log p(D). In the first, ELBO is small and KL is large. In the second, after optimizing q, ELBO is large and KL is small."><title>Two bars of the same height log p(D). In the first, ELBO is small and KL is large. In the second, after optimizing q, ELBO is large and KL is small.</title><desc>log p(D) is fixed, so every bit the ELBO rises is a bit the KL gap shrinks.</desc>
<defs><marker id="b1302fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln dash" d="M40,50 H440"/>
<text class="s m" x="440" y="42" text-anchor="end">log p(D): fixed</text>
<rect class="bxw" x="90" y="50" width="100" height="114"/>
<rect class="bxa" x="90" y="164" width="100" height="76"/>
<text class="s wa" x="140" y="112" text-anchor="middle">KL(q||p)</text>
<text class="ac" x="140" y="207" text-anchor="middle">ELBO</text>
<text class="s" x="140" y="262" text-anchor="middle">poor q</text>
<rect class="bxw" x="290" y="50" width="100" height="28.5"/>
<rect class="bxa" x="290" y="78.5" width="100" height="161.5"/>
<text class="s wa" x="340" y="69.25" text-anchor="middle">KL(q||p)</text>
<text class="ac" x="340" y="164.25" text-anchor="middle">ELBO</text>
<text class="s" x="340" y="262" text-anchor="middle">better q</text>
<path class="la" d="M200,150 H278" marker-end="url(#b1302fa)"/>
<text class="s ac" x="239" y="140" text-anchor="middle">raise ELBO</text>
<path class="ln" d="M40,240 H440"/>
<text class="s m" x="240" y="282" text-anchor="middle">KL ≥ 0, so ELBO ≤ log p(D)</text>
</svg>
<figcaption>log p(D) is fixed, so every bit the ELBO rises is a bit the KL gap shrinks.</figcaption>
</figure>

ELBO decomposes into two terms we can compute:

```text
ELBO(q) = E_q[log p(D|θ)]  −  KL(q(θ) || p(θ))
           ─────────────────    ──────────────────
           "How well does θ     "How far is q from
            explain the data?"   the prior?"
```

First term rewards q for concentrating on parameter values that explain data well. Second term penalizes q for straying too far from prior. Same fit-versus-regularization tradeoff seen across machine learning, written in language of probability.

Main insight is not algebra. We wanted impossible objective — minimize KL to true posterior. We found surrogate objective — ELBO — that achieves same thing and that we *can* compute. That’s whole move.

## Mean-Field: The Crudest Possible Approximation

Need family of distributions for q. Biggest simplification is **mean-field approximation**: assume all latent variables are independent. Variational distribution factors as:

```text
q(θ₁, θ₂, ..., θₙ) = q₁(θ₁) × q₂(θ₂) × ... × qₙ(θₙ)
```

Each variable gets its own distribution, optimized independently. Optimization algorithm — **coordinate ascent variational inference** (CAVI) — cycles through variables one at a time, updating each qᵢ while others stay fixed, until convergence.

This is crude. True posterior might have strong correlations between parameters — maybe θ₁ and θ₂ are tightly coupled, so knowing one tells you lot about other. Mean-field ignores this entirely. It treats them as independent, which typically *underestimates posterior uncertainty*. Marginal distributions might be centered in right place, but they’re too narrow and too confident.

Deeper problem: KL(q || p) is **mode-seeking**. When true posterior has multiple peaks (modes), q tends to collapse onto single peak and pretend others don’t exist. It finds one good explanation and ignores alternatives. For multimodal posterior — common in mixture models, multi-layer neural networks, and symmetric models — mean-field VI gives misleadingly simple picture of uncertainty.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: the true posterior is a tilted ellipse; the mean-field q is an axis-aligned ellipse at the same center but too narrow. Right: the true posterior has two humps and q sits on only one."><title>Left: the true posterior is a tilted ellipse; the mean-field q is an axis-aligned ellipse at the same center but too narrow. Right: the true posterior has two humps and q sits on only one.</title><desc>Mean-field q drops correlation and shrinks; KL(q || p) makes q hug one hump of a two-hump posterior.</desc>
<text class="h" x="116" y="24" text-anchor="middle">correlated p</text>
<ellipse class="ln" cx="116" cy="140" rx="90" ry="26" transform="rotate(-40 116 140)"/>
<ellipse class="la" cx="116" cy="140" rx="22" ry="20"/>
<path class="gr" d="M20,140 H212 M116,44 V236"/>
<text class="s ac" x="116" y="256" text-anchor="middle">q: right center,</text>
<text class="s ac" x="116" y="274" text-anchor="middle">too narrow</text>
<text class="s m" x="30" y="70">θ₂</text>
<text class="s m" x="208" y="160" text-anchor="end">θ₁</text>
<path class="gr" d="M240,12 V270"/>
<text class="h" x="360" y="24" text-anchor="middle">two humps</text>
<path class="ln" d="M260,220 H460"/>
<path class="ln" d="M260.0,219.4 L261.2,219.3 L262.5,219.1 L263.8,218.9 L265.0,218.6 L266.2,218.2 L267.5,217.8 L268.8,217.3 L270.0,216.7 L271.2,216.0 L272.5,215.2 L273.8,214.2 L275.0,213.1 L276.2,211.9 L277.5,210.5 L278.8,208.9 L280.0,207.1 L281.2,205.1 L282.5,202.9 L283.8,200.5 L285.0,197.9 L286.2,195.1 L287.5,192.1 L288.8,189.0 L290.0,185.7 L291.2,182.3 L292.5,178.8 L293.8,175.2 L295.0,171.7 L296.2,168.2 L297.5,164.7 L298.8,161.4 L300.0,158.3 L301.2,155.4 L302.5,152.8 L303.8,150.5 L305.0,148.6 L306.2,147.0 L307.5,145.9 L308.8,145.2 L310.0,145.0 L311.2,145.2 L312.5,145.9 L313.8,147.0 L315.0,148.6 L316.2,150.5 L317.5,152.8 L318.8,155.4 L320.0,158.3 L321.2,161.4 L322.5,164.7 L323.8,168.2 L325.0,171.7 L326.2,175.2 L327.5,178.8 L328.8,182.3 L330.0,185.7 L331.2,189.0 L332.5,192.1 L333.8,195.1 L335.0,197.9 L336.2,200.5 L337.5,202.9 L338.8,205.1 L340.0,207.1 L341.2,208.9 L342.5,210.5 L343.8,211.9 L345.0,213.1 L346.2,214.2 L347.5,215.2 L348.8,216.0 L350.0,216.6 L351.2,217.2 L352.5,217.7 L353.8,218.1 L355.0,218.4 L356.2,218.6 L357.5,218.7 L358.8,218.8 L360.0,218.9 L361.2,218.8 L362.5,218.7 L363.8,218.6 L365.0,218.4 L366.2,218.1 L367.5,217.7 L368.8,217.2 L370.0,216.6 L371.2,216.0 L372.5,215.2 L373.8,214.2 L375.0,213.1 L376.2,211.9 L377.5,210.5 L378.8,208.9 L380.0,207.1 L381.2,205.1 L382.5,202.9 L383.8,200.5 L385.0,197.9 L386.2,195.1 L387.5,192.1 L388.8,189.0 L390.0,185.7 L391.2,182.3 L392.5,178.8 L393.8,175.2 L395.0,171.7 L396.2,168.2 L397.5,164.7 L398.8,161.4 L400.0,158.3 L401.2,155.4 L402.5,152.8 L403.8,150.5 L405.0,148.6 L406.2,147.0 L407.5,145.9 L408.8,145.2 L410.0,145.0 L411.2,145.2 L412.5,145.9 L413.8,147.0 L415.0,148.6 L416.2,150.5 L417.5,152.8 L418.8,155.4 L420.0,158.3 L421.2,161.4 L422.5,164.7 L423.8,168.2 L425.0,171.7 L426.2,175.2 L427.5,178.8 L428.8,182.3 L430.0,185.7 L431.2,189.0 L432.5,192.1 L433.8,195.1 L435.0,197.9 L436.2,200.5 L437.5,202.9 L438.8,205.1 L440.0,207.1 L441.2,208.9 L442.5,210.5 L443.8,211.9 L445.0,213.1 L446.2,214.2 L447.5,215.2 L448.8,216.0 L450.0,216.7 L451.2,217.3 L452.5,217.8 L453.8,218.2 L455.0,218.6 L456.2,218.9 L457.5,219.1 L458.8,219.3 L460.0,219.4"/>
<path class="la" d="M260.0,219.8 L261.2,219.7 L262.5,219.5 L263.8,219.4 L265.0,219.2 L266.2,218.9 L267.5,218.6 L268.8,218.1 L270.0,217.6 L271.2,216.9 L272.5,216.1 L273.8,215.0 L275.0,213.7 L276.2,212.2 L277.5,210.4 L278.8,208.2 L280.0,205.7 L281.2,202.7 L282.5,199.3 L283.8,195.4 L285.0,191.1 L286.2,186.2 L287.5,180.8 L288.8,175.0 L290.0,168.6 L291.2,161.9 L292.5,154.8 L293.8,147.3 L295.0,139.7 L296.2,132.0 L297.5,124.3 L298.8,116.8 L300.0,109.6 L301.2,102.8 L302.5,96.5 L303.8,91.0 L305.0,86.3 L306.2,82.5 L307.5,79.8 L308.8,78.1 L310.0,77.5 L311.2,78.1 L312.5,79.8 L313.8,82.5 L315.0,86.3 L316.2,91.0 L317.5,96.5 L318.8,102.8 L320.0,109.6 L321.2,116.8 L322.5,124.3 L323.8,132.0 L325.0,139.7 L326.2,147.3 L327.5,154.8 L328.8,161.9 L330.0,168.6 L331.2,175.0 L332.5,180.8 L333.8,186.2 L335.0,191.1 L336.2,195.4 L337.5,199.3 L338.8,202.7 L340.0,205.7 L341.2,208.2 L342.5,210.4 L343.8,212.2 L345.0,213.7 L346.2,215.0 L347.5,216.1 L348.8,216.9 L350.0,217.6 L351.2,218.1 L352.5,218.6 L353.8,218.9 L355.0,219.2 L356.2,219.4 L357.5,219.5 L358.8,219.7 L360.0,219.8 L361.2,219.8 L362.5,219.9 L363.8,219.9 L365.0,219.9 L366.2,220.0 L367.5,220.0 L368.8,220.0 L370.0,220.0 L371.2,220.0 L372.5,220.0 L373.8,220.0 L375.0,220.0 L376.2,220.0 L377.5,220.0 L378.8,220.0 L380.0,220.0 L381.2,220.0 L382.5,220.0 L383.8,220.0 L385.0,220.0 L386.2,220.0 L387.5,220.0 L388.8,220.0 L390.0,220.0 L391.2,220.0 L392.5,220.0 L393.8,220.0 L395.0,220.0 L396.2,220.0 L397.5,220.0 L398.8,220.0 L400.0,220.0 L401.2,220.0 L402.5,220.0 L403.8,220.0 L405.0,220.0 L406.2,220.0 L407.5,220.0 L408.8,220.0 L410.0,220.0 L411.2,220.0 L412.5,220.0 L413.8,220.0 L415.0,220.0 L416.2,220.0 L417.5,220.0 L418.8,220.0 L420.0,220.0 L421.2,220.0 L422.5,220.0 L423.8,220.0 L425.0,220.0 L426.2,220.0 L427.5,220.0 L428.8,220.0 L430.0,220.0 L431.2,220.0 L432.5,220.0 L433.8,220.0 L435.0,220.0 L436.2,220.0 L437.5,220.0 L438.8,220.0 L440.0,220.0 L441.2,220.0 L442.5,220.0 L443.8,220.0 L445.0,220.0 L446.2,220.0 L447.5,220.0 L448.8,220.0 L450.0,220.0 L451.2,220.0 L452.5,220.0 L453.8,220.0 L455.0,220.0 L456.2,220.0 L457.5,220.0 L458.8,220.0 L460.0,220.0"/>
<text class="s m" x="410" y="135" text-anchor="middle">p</text>
<text class="s ac" x="332" y="81.5">q</text>
<text class="s wa" x="360" y="256" text-anchor="middle">q sits on one hump,</text>
<text class="s wa" x="360" y="274" text-anchor="middle">ignores the other</text>
</svg>
<figcaption>Mean-field q drops correlation and shrinks; KL(q || p) makes q hug one hump of a two-hump posterior.</figcaption>
</figure>

Despite these limitations, mean-field is fast, GPU-friendly, and often gives reasonable point estimates. For many applications — especially when you need quick answer and uncertainty isn’t critical — it’s good enough. Key: know what it gets wrong.

Modern approaches improve mean-field with richer variational families. **Full-rank Gaussian** approximations capture correlations. **Normalizing flows** can represent complex, multimodal distributions. Each step toward richer family gives tighter ELBO and better approximation, at cost of more computation.

## Amortized Inference: Teaching a Neural Network to Do Inference

Standard VI optimizes variational parameters separately for each data point. Million images, each with own latent variable z? That’s million separate optimization problems. Slow.

**Amortized inference** solves this by training neural network — **encoder** or **recognition network** — to predict variational parameters directly from data. Instead of optimizing q(z|x) for each x individually, learn function that maps any x to parameters of q(z|x) in single forward pass.

This is *exactly* what Variational Autoencoder does. VAE encoder takes image x and outputs mean μ(x) and variance σ²(x) of Gaussian q(z|x). Decoder takes sample from that Gaussian and reconstructs image. Training loss is negative ELBO:

```text
VAE loss = -ELBO
         = reconstruction error  +  KL(q(z|x) || p(z))
           ──────────────────────    ──────────────────
           "How good is the          "How far is the
            reconstruction?"          posterior from the prior?"
```

Every time you train VAE, you’re doing amortized variational inference. Encoder learns approximate inference in single forward pass — no iterative optimization at test time. “Amortization” means cost of learning inference is spread across entire training set, and once learned, inference for new data point is nearly free.

One technical detail makes this trainable: **reparameterization trick**. We can’t backpropagate through sampling operation (sampling z from q(z|x) is non-differentiable). Rewrite sampling as: z = μ(x) + σ(x) × ε, where ε is random noise sampled from standard Gaussian N(0,1). Now ε is independent of network parameters, and we can backpropagate through μ(x) and σ(x). Randomness is factored out. Gradient flows through.

<figure class="dg">
<svg viewBox="0 0 480 424" role="img" aria-label="VAE: image x goes into the encoder, which outputs mu and sigma. Noise epsilon from N(0,1) is drawn on the side, z equals mu plus sigma times epsilon, and the decoder rebuilds x hat. The gradient flows back through mu and sigma, not through epsilon."><title>VAE: image x goes into the encoder, which outputs mu and sigma. Noise epsilon from N(0,1) is drawn on the side, z equals mu plus sigma times epsilon, and the decoder rebuilds x hat. The gradient flows back through mu and sigma, not through epsilon.</title><desc>The random part ε sits off to the side, so the gradient can flow back through μ and σ into the encoder.</desc>
<defs><marker id="b1302ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1302hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1302hc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="14" width="120" height="34" rx="5"/>
<text x="210" y="36" text-anchor="middle">image x</text>
<rect class="bxa" x="150" y="76" width="120" height="38" rx="5"/>
<text x="210" y="100" text-anchor="middle">encoder</text>
<rect class="bxa" x="110" y="144" width="90" height="34" rx="5"/>
<text class="mono" x="155" y="166" text-anchor="middle">μ(x)</text>
<rect class="bxa" x="220" y="144" width="90" height="34" rx="5"/>
<text class="mono" x="265" y="166" text-anchor="middle">σ(x)</text>
<rect class="bx" x="340" y="214" width="120" height="46" rx="5"/>
<text class="s mono" x="400" y="233.5" text-anchor="middle">ε ~ N(0,1)</text>
<text class="s m" x="400" y="250.5" text-anchor="middle">random</text>
<rect class="bxa" x="110" y="214" width="200" height="46" rx="5"/>
<text class="mono" x="210" y="233.5" text-anchor="middle">z = μ + σ × ε</text>
<text class="s m" x="210" y="250.5" text-anchor="middle">sample</text>
<rect class="bxa" x="150" y="290" width="120" height="38" rx="5"/>
<text x="210" y="314" text-anchor="middle">decoder</text>
<rect class="bxo" x="150" y="358" width="120" height="34" rx="5"/>
<text x="210" y="380" text-anchor="middle">rebuilt x̂</text>
<path class="la" d="M210,48 V74" marker-end="url(#b1302ha)"/>
<path class="la" d="M190,114 L160,142" marker-end="url(#b1302ha)"/>
<path class="la" d="M230,114 L260,142" marker-end="url(#b1302ha)"/>
<path class="la" d="M155,178 V212" marker-end="url(#b1302ha)"/>
<path class="la" d="M265,178 V212" marker-end="url(#b1302ha)"/>
<path class="ln" d="M340,237 H312" marker-end="url(#b1302hb)"/>
<path class="la" d="M210,260 V288" marker-end="url(#b1302ha)"/>
<path class="la" d="M210,328 V356" marker-end="url(#b1302ha)"/>
<path class="lo dash" d="M100,375 H40 V100 H100"/>
<path class="lo" d="M100,100 H146" marker-end="url(#b1302hc)"/>
<text class="s ok" x="36" y="92">gradient</text>
<text class="s ok" x="36" y="414">loss = rebuild error + KL</text>
<text class="s mono m" x="320" y="166">KL(q(z|x) || p(z))</text>
<text class="s m" x="400" y="282" text-anchor="middle">no gradient</text>
<text class="s m" x="400" y="298" text-anchor="middle">needed here</text>
</svg>
<figcaption>The random part ε sits off to the side, so the gradient can flow back through μ and σ into the encoder.</figcaption>
</figure>

## Choosing Your Path: When to Use Which

Practical question: which method should you use?

Start with data size. Millions of data points and minutes-level deadlines? VI is almost certainly right choice. MCMC can’t process million-row dataset without specialized tricks (stochastic MCMC exists but is still active research area). For datasets with hundreds to tens of thousands of observations, both approaches are viable.

Next, ask how much you trust uncertainty estimates. Recommendation system and uncertainty is nice-to-have? VI is fine. Medical decisions, or scientific paper judged on faithful posterior estimates? Use MCMC, specifically NUTS. Reviewers in Bayesian statistics will expect convergence diagnostics: R̂ < 1.01, effective sample sizes above 400, no divergent transitions, and trace plots that look like hairy caterpillars.

For deep generative models (VAEs, normalizing flows, diffusion models with latent variables), amortized VI is standard. These models have too many latent variables and too much data for MCMC to be feasible. Entire training loop is built around optimizing ELBO.

Useful pattern: start with VI to prototype quickly. Get model structure right. Check results are sensible. Then validate final analysis with MCMC on representative subset. If VI and MCMC posteriors agree, trust VI results on full dataset. If they disagree, trust MCMC.

MCMC and VI are not really competitors — they’re complementary tools for different regimes. Field spent years arguing about which was better. Engineering answer: it depends.

| **Consideration** | **MCMC (NUTS)** | **Variational Inference** |
|---|---|---|
| Speed | Slow (minutes to hours) | Fast (seconds to minutes) |
| Scalability | Small/medium data | Millions of data points |
| Accuracy | Asymptotically exact | Biased approximation |
| Multimodal posteriors | Can explore (slowly) | Tends to collapse to one mode |
| Uncertainty quality | Faithful (when converged) | Often underestimates |
| Gradient needed? | Yes (for HMC/NUTS) | Yes (for stochastic VI) |
| Best for | Publication, medical, safety-critical | Prototyping, production, deep generative models |

## Recall
1. How many numbers does the clinic Bayesian network need, compared with the full joint table, and why?
2. In a collider (Cold → Cough ← Flu), what happens when you observe Cough and learn there is no Cold?
3. Why does Metropolis-Hastings never need the normalizing constant?
4. What extra ingredient does Hamiltonian Monte Carlo use, and what does NUTS add?
5. Why is maximizing the ELBO the same as minimizing KL(q || p)?
6. What does the reparameterization trick do in a VAE?

<details><summary>Answers</summary>

1. 17 numbers instead of 127, because each node depends only on its parents (conditional independence).
2. Belief in Flu goes up. Observing a common effect makes the causes dependent; this is "explaining away".
3. The acceptance probability uses the ratio p(θ′|D) / p(θ|D), and the normalizing constant cancels in the ratio.
4. HMC uses the gradient of the log-posterior to roll a "ball" with momentum along the posterior surface. NUTS removes the hand-tuning of the number of leapfrog steps by stopping when the trajectory starts to U-turn.
5. log p(D) = ELBO(q) + KL(q || p), and log p(D) is a constant, so a larger ELBO means a smaller KL.
6. It writes z = μ(x) + σ(x) × ε with ε from N(0,1), so the randomness is outside the network parameters and gradients flow through μ(x) and σ(x).

</details>

## Related on BackpropBytes
- [143 — Prereq: Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [050 — The Log-Sum-Exp Trick](../topics/050-the-log-sum-exp-trick.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
