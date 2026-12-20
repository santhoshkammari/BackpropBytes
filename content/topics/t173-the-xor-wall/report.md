# 173 — The XOR Wall: non-separable data limitations

**Part:** Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

XOR ("exclusive or") on two bits is 1 when exactly one input is 1, and 0 otherwise. Equivalently it is "not equal": XOR(x1, x2) = 1 iff x1 ≠ x2.

| x1 | x2 | XOR | XNOR |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 1 |
| 0 | 1 | 1 | 0 |
| 1 | 0 | 1 | 0 |
| 1 | 1 | 0 | 1 |

A single neuron computes y = step(w1·x1 + w2·x2 + b). Fit XOR and the four rows turn into four inequalities (positive rows strictly above the threshold, negative rows at or below it):

- (0,0) → 0 means b ≤ 0
- (0,1) → 1 means w2 + b > 0
- (1,0) → 1 means w1 + b > 0
- (1,1) → 0 means w1 + w2 + b ≤ 0

Add the two middle inequalities: w1 + w2 + 2b > 0, i.e. w1 + w2 + b > −b. Since b ≤ 0, the right side is ≥ 0, so w1 + w2 + b > 0, contradicting the last inequality. No weights exist. This is the XOR wall, and it is a theorem, not a training failure.

<figure class="dg">
<svg viewBox="0 0 420 300" role="img" aria-label="The four XOR points on the unit square. The two points with output 1 sit on one diagonal, the two with output 0 on the other. The diagonals cross in the middle, so no straight line can separate the classes.">
<defs><marker id="p173a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,260 H330" marker-end="url(#p173a)"/>
<path class="ln" d="M60,260 V30" marker-end="url(#p173a)"/>
<text class="s m" x="335" y="265">x1</text>
<text class="s m" x="48" y="20">x2</text>
<path class="ln dash" d="M90,230 L290,40"/>
<path class="ln dash" d="M90,40 L290,230"/>
<circle class="fo" cx="90" cy="40" r="9"/><circle class="fo" cx="290" cy="230" r="9"/>
<circle class="bx" cx="90" cy="230" r="9"/><circle class="bx" cx="290" cy="40" r="9"/>
<text class="s" x="72" y="32">(0,1)</text><text class="s ok" x="62" y="30">1</text>
<text class="s" x="300" y="246">(1,0)</text>
<text class="s" x="58" y="246">(0,0)</text>
<text class="s" x="300" y="32">(1,1)</text>
<text class="s m" x="196" y="140">cross at (½, ½)</text>
<text class="s m" x="60" y="285">filled = output 1 · open = output 0</text>
</svg>
<figcaption>The 1s and 0s sit on opposite diagonals; the diagonals cross, so no half-plane can contain one class and exclude the other.</figcaption>
</figure>

The same fact in geometry: two sets are linearly separable iff their convex hulls are disjoint (the hyperplane separation theorem). The hull of the two 1-points is the segment from (0,1) to (1,0); the hull of the two 0-points is the segment from (0,0) to (1,1). Both contain (½, ½), so they intersect and no line separates them.

XOR is not a rare freak. Of the 16 Boolean functions on two inputs, 14 are linearly separable and exactly two are not: XOR and its complement XNOR. The number of linearly separable Boolean functions of n inputs is 2, 4, 14, 104, 1882, … for n = 0, 1, 2, 3, 4 (OEIS A000609), while the total is 2^(2^n). The fraction collapses: 14/16, 104/256, 1882/65536, then about 2·10^−5 at n = 5.

What happens when you train on non-separable data? The perceptron rule keeps updating on mistakes. If the data were separable, Novikoff's proof guarantees finitely many mistakes. On XOR it never settles: the cycle theorem says that for a finite dataset the weights stay bounded, ‖wt‖ ≤ ‖w0‖ + M (first proved by Bradley Efron), so a finite state space plus endless mistakes means the weights cycle forever. That is the practical face of the wall: no convergence, no error zero, just an endless loop.

## Deep reads

### Source 1: Minsky & Papert, *Perceptrons* (MIT Press, 1969; expanded edition 1988), §13.2

**URL:** https://mitpress.mit.edu/9780262630221/perceptrons/

The book proves hard theorems about perceptrons whose features are local and limited in order, and then guesses about the multilayer case. The guess is the famous passage, from "Other Multilayer Machines" (§13.2, pp. 231–232):

> "The perceptron has shown itself worthy of study despite (and even because of!) its severe limitations. It has many features to attract attention: its linearity; its intriguing learning theorem; its clear paradigmatic simplicity as a kind of parallel computation. There is no reason to suppose that any of these virtues carry over to the many-layered version. Nevertheless, we consider it to be an important research problem to elucidate (or reject) our intuitive judgment that the extension is sterile. Perhaps some powerful convergence theorem will be discovered, or some profound reason for the failure to produce an interesting 'learning theorem' for the multilayered machine will be found."

Two things are worth pinning down, because the folklore gets them wrong:

- **They knew a hidden layer solves XOR.** The same section says "a universal computer could be built entirely out of linear threshold modules". The PDP handbook states it plainly: "as Minsky and Papert knew, it is always possible to convert any unsolvable problem into a solvable one in a multilayer perceptron."
- **The theorem is about order, not just XOR.** For the parity predicate on a 1-D retina they prove that its order equals the radius |R|: a perceptron that sees only k neighbouring inputs cannot compute parity. XOR is parity on two bits, the smallest case. The theorem says a local, order-limited feature map cannot do parity, however you weight it.

So the "XOR wall" is a wall for *one linear threshold*, and the 1969 pessimism was about *learning* in multilayer machines (credit assignment), not about what they can represent. That distinction is the whole lesson of the topic.

### Source 2: PDP, Chapter 5 (Rumelhart & McClelland) and Chapter 8 (Rumelhart, Hinton & Williams)

**URLs:** https://web.stanford.edu/group/pdplab/originalpdphandbook/Chapter%205.pdf · https://www.cs.cmu.edu/afs/cs/user/bhiksha/WWW/courses/deeplearning/Fall.2016/pdfs/Chap8_PDP86.pdf

Chapter 5 writes the XOR impossibility as four inequalities, the same proof as above:

> "0×w1 + 0×w2 < 0 ⇒ 0 < 0
> 0×w1 + 1×w2 > 0 ⇒ w2 > 0
> 1×w1 + 0×w2 > 0 ⇒ w1 > 0
> 1×w1 + 1×w2 < 0 ⇒ w1 + w2 < 0"

The first two give w2 > 0 and w1 > 0, so w1 + w2 > 0, contradicting the last. Chapter 5 then makes the key point about the fix: "The problem is to know which new features are required to solve the problem at hand. In short, we must be able to learn intermediate layers. The question is, how? The original perceptron learning procedure does not apply to more than one layer. Minsky and Papert believed that no such general procedure could be found."

Chapter 8 is the 1986 backpropagation demonstration. On XOR:

> "We have run the XOR problem many times and with a couple of exceptions discussed below, the system has always solved the problem. Figure 3 shows one of the solutions to the problem. This solution was reached after 558 sweeps through the four stimulus patterns with a learning rate of η = 0.5."

> "In only two cases has the system encountered a local minimum and thus been unable to solve the problem. Both cases involved the two hidden units version of the problem and both ended up in the same local minimum. … This state was reached after 6,587 presentations of each pattern with η = 0.25."

> "Yves Chauvin … found that the average number of presentations to solve the problem with η = 0.25 varied from about 245 for the case with two hidden units to about 120 presentations for 32 hidden units. The results can be summarized by P = 280 − 33 log2 H."

So XOR is solvable by gradient descent, but it is also the one problem in that chapter that "reliably leads the system into local minima" when the net is barely big enough. The wall leaves a residue even after you climb it.

### Source 3: Rosenblatt, *Principles of Neurodynamics* (1962)

**URL:** https://gwern.net/doc/ai/nn/1962-rosenblatt-principlesofneurodynamics.pdf · summary slides: https://sites.ecse.rpi.edu/~nagy/PDF_chrono/2011_Nagy_Pace_FR.pdf

Rosenblatt had already proved that multilayer machines are universal in principle. Chapter 5, Theorem 1:

> "Given a retina with two-state (on or off) input signals, the class of elementary perceptrons for which a solution exists to every classification, C(W), of possible environments W, is non-empty."

The proof is a construction: one A-unit per input pattern, wired to the R-unit with the right sign. Nagy's slides state the corollary: "Three layers is the minimum." The same chapter's Theorem 4 (the principal convergence theorem) is the learning counterpart:

> "Given an elementary α-perceptron, a stimulus world W, and any classification C(W) for which a solution exists; let all stimuli in W occur in any sequence, provided that each stimulus must reoccur in finite time; then beginning from an arbitrary initial state, an error correction procedure (quantized or non-quantized) will always yield a solution to C(W) in finite time."

Note the condition: "for which a solution exists". Representation was not the open problem in 1962; finding the hidden-layer weights by a local rule was.

### Source 4: Novikoff, "On Convergence Proofs for Perceptrons" (1962)

**URL:** https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf

The clean mistake bound: if every example has ‖x‖ ≤ R and some unit vector u classifies everything with margin γ (y·uᵀx ≥ γ), then the number of mistakes k satisfies k ≤ (R/γ)². The proof is two inequalities on ‖w‖ and uᵀw, one growing quadratically and one linearly. XOR has no margin at all, so γ = 0 and the bound is vacuous: the theorem does not apply, and the algorithm does not stop.

### Source 5: Goodfellow, Bengio & Courville, *Deep Learning*, Chapter 6

**URL:** https://www.deeplearningbook.org/contents/mlp.html

Their XOR example starts with a linear model trained with mean squared error:

> "After solving the normal equations, we obtain w = 0 and b = ½. The linear model simply outputs 0.5 everywhere."

That is the honest failure mode of a linear fit on XOR: the best least-squares answer is the constant 0.5, the average of the labels. Then they hand-build a ReLU network with one hidden layer:

> W = [[1,1],[1,1]], c = [0,−1], w = [1,−2], b = 0

The hidden pre-activations for the four inputs are (0,−1), (1,0), (1,0), (2,1); after ReLU: (0,0), (1,0), (1,0), (2,1). The output weights give 0, 1, 1, 0. Their Figure 6.1 makes the geometry explicit:

> "the two points that must have output 1 have been collapsed into a single point in feature space. In other words, the nonlinear features have mapped both x = [1,0]ᵀ and x = [0,1]ᵀ to a single point in feature space, h = [1,0]ᵀ. The linear model can now describe the function as increasing in h1 and decreasing in h2."

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Left: the four input points on a square. Right: after the hidden layer h1 = OR, h2 = AND, the two points with output 1 collapse to one point, and a dashed line separates them from the two points with output 0.">
<defs><marker id="p173b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s h" x="105" y="30" text-anchor="middle">input space x</text>
<text class="s h" x="360" y="30" text-anchor="middle">hidden space h</text>
<path class="ln" d="M40,200 H170"/>
<path class="ln" d="M40,200 V70"/>
<circle class="bx" cx="50" cy="190" r="7"/><text class="s" x="22" y="196">00</text>
<circle class="fo" cx="160" cy="190" r="7"/><text class="s" x="168" y="196">10</text>
<circle class="fo" cx="50" cy="80" r="7"/><text class="s" x="22" y="86">01</text>
<circle class="bx" cx="160" cy="80" r="7"/><text class="s" x="168" y="86">11</text>
<path class="ln" d="M210,135 H250" marker-end="url(#p173b)"/>
<text class="s m" x="230" y="120" text-anchor="middle">h =</text>
<text class="s m" x="230" y="160" text-anchor="middle">OR, AND</text>
<path class="ln" d="M280,200 H430"/>
<path class="ln" d="M280,200 V70"/>
<text class="s m" x="432" y="205">h1</text><text class="s m" x="266" y="72">h2</text>
<circle class="bx" cx="280" cy="200" r="7"/><text class="s" x="252" y="222">00</text>
<circle class="fo" cx="360" cy="200" r="7"/><text class="s" x="342" y="222">10, 01</text>
<circle class="bx" cx="360" cy="120" r="7"/><text class="s" x="368" y="126">11</text>
<path class="lo dash" d="M320,200 L400,120"/>
<text class="s ok" x="425" y="90" text-anchor="end">line works</text>
</svg>
<figcaption>h1 = OR and h2 = AND collapse the two 1-class inputs onto one point, so a straight line separates the classes in the new space.</figcaption>
</figure>

### Source 6: OEIS A000609 and the linear separability articles

**URLs:** https://oeis.org/A000609 · https://en.wikipedia.org/wiki/Linear_separability

A000609 counts threshold functions of n Boolean variables: 2, 4, 14, 104, 1882, 94572, … At n = 2 that is 14 of 16, with XOR and XNOR the two misses. (I checked the 14 by brute-force enumeration over all 16 two-bit functions.) The same combinatorial wall is why a single threshold unit cannot do parity for any n, while the count of representable functions is still enormous in absolute terms for small n and negligible relative to 2^(2^n) as n grows.

### Source 7: Olah, "Neural Networks, Manifolds, and Topology" (2014)

**URL:** https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/

The representation view, in one line:

> "The hidden layer learns a representation so that the data is linearly separable."

Olah's pictures show a layer as a warp of space: the classifier at the end is still a line (a hyperplane), but it is drawn in the warped space. XOR is the smallest case where the warp is necessary: no line in the original plane works, one line in the hidden plane does.

### Source 8: Lighthill (1973) and the backpropagation lineage

**URLs:** https://www.aiai.ed.ac.uk/events/lighthill1973/lighthill.pdf · https://www.idsia.ch/~juergen/who-invented-backpropagation.html

The Lighthill report, commissioned by the UK Science Research Council, coined the phrase that framed the winter:

> "failure to recognise the implications of the combinatorial explosion"

It was a criticism of search-based AI, but its effect was a collapse of neural-network funding in Britain as well, and it is part of the atmosphere in which *Perceptrons* was read as a verdict rather than a conjecture.

The learning half of the wall fell in stages: Werbos derived backpropagation for multilayer networks in his 1974 Harvard thesis *Beyond Regression*; Parker (invention report 1982, MIT technical report 1985) and LeCun (1985, in French) independently derived it; Rumelhart, Hinton and Williams (Nature, 1986) made it famous and showed it learning internal representations. Schmidhuber's history stresses that Linnainmaa (1970) had the general reverse-mode algorithm first, and Werbos applied it to neural nets in 1974; the 1986 paper's own contribution was the demonstration, not the priority claim.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Vertical timeline: 1958 Rosenblatt perceptron paper, 1962 Novikoff convergence proof and Principles of Neurodynamics, 1969 Minsky and Papert Perceptrons, 1973 Lighthill report, 1974 Werbos backpropagation thesis, 1985 Parker and LeCun, 1986 Rumelhart Hinton Williams.">
<path class="gr" d="M120,30 V340"/>
<circle class="fa" cx="120" cy="40" r="4"/><text class="s mono" x="108" y="45" text-anchor="end">1958</text><text class="s" x="136" y="45">Rosenblatt's perceptron paper</text>
<circle class="fa" cx="120" cy="82" r="4"/><text class="s mono" x="108" y="87" text-anchor="end">1962</text><text class="s" x="136" y="87">Novikoff proof · Principles of Neurodynamics</text>
<circle class="fa" cx="120" cy="124" r="4"/><text class="s mono" x="108" y="129" text-anchor="end">1969</text><text class="s" x="136" y="129">Minsky &amp; Papert, Perceptrons</text>
<circle class="fa" cx="120" cy="166" r="4"/><text class="s mono" x="108" y="171" text-anchor="end">1973</text><text class="s" x="136" y="171">Lighthill report in the UK</text>
<circle class="fa" cx="120" cy="208" r="4"/><text class="s mono" x="108" y="213" text-anchor="end">1974</text><text class="s" x="136" y="213">Werbos: backprop in a PhD thesis</text>
<circle class="fa" cx="120" cy="250" r="4"/><text class="s mono" x="108" y="255" text-anchor="end">1985</text><text class="s" x="136" y="255">Parker and LeCun derive it again</text>
<circle class="fa" cx="120" cy="292" r="4"/><text class="s mono" x="108" y="297" text-anchor="end">1986</text><text class="s" x="136" y="297">Rumelhart, Hinton &amp; Williams</text>
<text class="s m" x="136" y="330">representation: 1962 · learning: 1986</text>
</svg>
<figcaption>The wall was two walls: what a single neuron can represent (solved by adding layers) and how to train the layers (solved by backpropagation).</figcaption>
</figure>

## The escapes, worked

### 1. A hidden layer of OR and AND

Let h1 = step(x1 + x2 − 0.5) = OR, h2 = step(x1 + x2 − 1.5) = AND, and y = step(h1 − h2 − 0.5).

| x1,x2 | h1 = OR | h2 = AND | h1 − h2 − 0.5 | y |
|---:|---:|---:|---:|---:|
| 0,0 | 0 | 0 | −0.5 | 0 |
| 0,1 | 1 | 0 | 0.5 | 1 |
| 1,0 | 1 | 0 | 0.5 | 1 |
| 1,1 | 1 | 1 | −0.5 | 0 |

This is XOR = OR − AND, which is exact on 0/1 inputs: exactly one input is 1 iff OR is 1 and AND is 0.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="A 2-2-1 threshold network: inputs x1 and x2 feed hidden units h1 equals OR and h2 equals AND, which feed the output y. Equations: h1 = step(x1+x2−0.5), h2 = step(x1+x2−1.5), y = step(h1−h2−0.5).">
<defs><marker id="p173c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="bxa" cx="60" cy="80" r="20"/><text class="s" x="60" y="85" text-anchor="middle">x1</text>
<circle class="bxa" cx="60" cy="180" r="20"/><text class="s" x="60" y="185" text-anchor="middle">x2</text>
<rect class="bxo" x="170" y="50" width="110" height="38" rx="6"/><text class="s" x="225" y="74" text-anchor="middle">h1 = OR</text>
<rect class="bxo" x="170" y="160" width="110" height="38" rx="6"/><text class="s" x="225" y="184" text-anchor="middle">h2 = AND</text>
<circle class="bxa" cx="370" cy="125" r="22"/><text class="s" x="370" y="130" text-anchor="middle">y</text>
<path class="ln" d="M82,74 L166,62" marker-end="url(#p173c)"/>
<path class="ln" d="M82,90 L166,84" marker-end="url(#p173c)"/>
<path class="ln" d="M82,170 L166,176" marker-end="url(#p173c)"/>
<path class="ln" d="M82,186 L166,190" marker-end="url(#p173c)"/>
<path class="lo" d="M282,66 L344,112" marker-end="url(#p173c)"/>
<path class="lw" d="M282,180 L344,140" marker-end="url(#p173c)"/>
<text class="s" x="90" y="60">1</text><text class="s" x="90" y="110">1</text>
<text class="s" x="90" y="160">1</text><text class="s" x="90" y="210">1</text>
<text class="s ok" x="300" y="80">+1</text><text class="s wa" x="300" y="180">−1</text>
<text class="s m" x="170" y="108">bias −0.5</text>
<text class="s m" x="170" y="218">bias −1.5</text>
<text class="s m" x="370" y="172" text-anchor="middle">bias −0.5</text>
<text class="s mono" x="30" y="255">h1 = step(x1 + x2 − 0.5)</text>
<text class="s mono" x="30" y="275">h2 = step(x1 + x2 − 1.5)</text>
<text class="s mono" x="30" y="295">y  = step(h1 − h2 − 0.5)</text>
</svg>
<figcaption>Two hyperplanes (OR and AND) cut the square into regions; the output picks the region where exactly one input fired.</figcaption>
</figure>

### 2. The ReLU version

h1 = ReLU(x1 + x2), h2 = ReLU(x1 + x2 − 1), y = step(h1 − 2h2). On (0,0), (0,1), (1,0), (1,1): (h1, h2) = (0,0), (1,0), (1,0), (2,1), and h1 − 2h2 = 0, 1, 1, 0. This is the Goodfellow example in compressed form.

### 3. A product feature, or a kernel

Add the feature x1·x2. Then y = step(x1 + x2 − 2x1x2 − 0.5) fits XOR exactly. The map φ(x) = (x1, x2, x1x2) makes the problem linearly separable, and that feature is exactly what the degree-2 polynomial kernel K(x,z) = (1 + x·z)² contains. This is the bridge to SVMs: kernel methods do not remove the wall, they move it into a higher-dimensional space where the data is separable.

### 4. Learned features

The hidden layer can be learned instead of hand-built: that is backpropagation (topic 185), and it is what made the wall stop being a dead end. The local-minimum caveat above is the price.

## Gotchas

- **One hidden unit is still a halfspace.** If the last hidden layer has one unit and the output is a threshold, the composition is a single threshold of an affine function, i.e. a halfspace. So XOR needs at least two hidden units, and two suffice. This is why XOR is the standard "minimum viable depth" example.
- **"Perceptron can't do XOR" ≠ "multilayer networks can't do XOR".** Minsky and Papert knew the multilayer representation existed; their §13.2 judgment was about learning, and they explicitly asked for it to be rejected or proved.
- **Non-separable data breaks the classic learning rule, not the model class.** The perceptron rule cycles forever on XOR; a logistic regression trained with gradient descent will converge to *something* (a best-effort halfspace), just not to zero error. Least squares gives the constant 0.5.
- **The wall is about parity in general.** XOR is parity on 2 bits; the order-limited perceptron needs order |R| to do parity on a retina of radius R. One hidden layer with n units computes n-bit parity, which is why the fix scales as well as it does.
- **XOR is a local-minimum magnet for small networks.** RHW found exactly two failures in hundreds of XOR runs, both in the two-hidden-unit architecture and both at the same minimum.
- **The count is against you, not the wall.** Only 14/16 functions are separable at n = 2; at n = 5 it is 94572 out of 2^32.

## Connections

- 174 Stacking layers (MLP): XOR is the reason "stacking" is not optional.
- 175 Universal approximation: one hidden layer with enough units represents any Boolean function exactly (Rosenblatt's construction) and any continuous function approximately.
- 182 Why nonlinearity is everything: without a nonlinear activation, two layers collapse to one linear map.
- 185 Backpropagation & autograd: how the hidden features get learned.
- 152 SVM: the kernel move into a separable space.

## Sources

- Minsky, M. & Papert, S. *Perceptrons: An Introduction to Computational Geometry*. MIT Press, 1969; expanded 1988. §13.2 for the "sterile" passage; §3.1 for parity/order.
- Rosenblatt, F. *Principles of Neurodynamics*. Spartan Books, 1962. Ch. 5, Theorems 1 and 4.
- Novikoff, A. B. J. "On Convergence Proofs for Perceptrons." 1962.
- Rumelhart, D., McClelland, J. *PDP*, Vol. I, Ch. 5; Rumelhart, Hinton, Williams, Ch. 8. MIT Press, 1986.
- Goodfellow, I., Bengio, Y., Courville, A. *Deep Learning*. MIT Press, 2016. §6.1.
- Lighthill, J. *Artificial Intelligence: A General Survey*. Science Research Council, 1973.
- Olah, C. "Neural Networks, Manifolds, and Topology." 2014.
- OEIS A000609 (threshold functions).
- Werbos, P. *Beyond Regression*. PhD thesis, Harvard, 1974.
- LeCun, Y. "Une procédure d'apprentissage pour réseau à seuil asymétrique." Cognitiva 85, 1985.
- Parker, D. "Learning-Logic." MIT technical report, 1985 (invention report 1982).
