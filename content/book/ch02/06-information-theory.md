# Information Theory

## Idea

Information theory measures surprise and the cost of being wrong. Entropy, cross-entropy, KL divergence and mutual information sit inside everyday ML losses, decision trees and representation learning.

## Picture

```mermaid
flowchart LR
    accTitle: Information Theory
    accDescr: Flowchart: Surprise -log p(x); Entropy average surprise; Cross-entropy cost of model Q; KL divergence pure waste; Forward vs reverse KL; Jensen-Shannon; ...
  A["Surprise<br/>-log p(x)"] --> B["Entropy<br/>average surprise"]
  B --> C["Cross-entropy<br/>cost of model Q"]
  C --> D["KL divergence<br/>pure waste"]
  D --> E["Forward vs reverse KL"]
  D --> F["Jensen-Shannon"]
  B --> G["Mutual information<br/>shared uncertainty"]
  G --> H["Data processing inequality"]
  H --> I["Information bottleneck"]
  D --> J["Fisher information<br/>natural gradient"]
```

Entropy kept showing up in loss functions, KL divergence in VAE papers, information gain in decision tree internals. Information theory not side topic. It was language my tools used all along.

Information theory started in 1948 when Claude Shannon published "A Mathematical Theory of Communication." Goal: transmit messages reliably over noisy wire. Result: mathematical framework for uncertainty, surprise, and cost of being wrong. Machine learning needs exactly those ideas.

## Surprise and Entropy

Start concrete. Build tiny weather app for city with sun 364 days each year. Every morning, predict "sunny." Most days bring no surprise. Same weather as yesterday and day before. One rainy day hits hard. That outcome carries lot of **information** because it was unlikely.

Core insight: *unlikely events carry more information than likely ones*. Shannon formalized surprise for single event with probability p as:

`surprise(x) = -log₂(p(x))`

When p = 1 (certainty), surprise is zero. Outcome already known. When p is tiny, surprise is large. Negative sign stays because log of number between 0 and 1 is negative, and surprise should be positive.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="The curve of surprise equals minus log base 2 of p. At p equals 1 surprise is 0 bits, at one half it is 1 bit, at one quarter 2 bits, at one eighth 3 bits, and it climbs fast as p goes to zero."><title>The curve of surprise equals minus log base 2 of p. At p equals 1 surprise is 0 bits, at one half it is 1 bit, at one quarter 2 bits, at one eighth 3 bits, and it climbs fast as p goes to zero.</title><desc>Each halving of the chance adds one bit of surprise; a sure event carries none.</desc>
<defs><marker id="b0206a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="60" y="22">surprise = −log₂ p</text>
<path class="ln" d="M60,210 H440" marker-end="url(#b0206a1)"/><text class="s m" x="440" y="248" text-anchor="end">p, chance of the event</text>
<path class="ln" d="M60,210 V36" marker-end="url(#b0206a1)"/><text class="s m" x="52" y="46" text-anchor="end">bits</text>
<path class="gr" d="M60,182 H240 M60,154 H150 M60,126 H105"/>
<text class="s m" x="52" y="214" text-anchor="end">0</text><text class="s m" x="52" y="186" text-anchor="end">1</text><text class="s m" x="52" y="158" text-anchor="end">2</text><text class="s m" x="52" y="130" text-anchor="end">3</text>
<polyline class="la" points="65.6,42.0 67.0,50.6 68.6,59.2 70.7,67.8 73.2,76.5 76.3,85.1 80.2,93.7 85.0,102.3 91.0,110.9 98.3,119.5 107.5,128.2 118.7,136.8 132.7,145.4 150.0,154.0 171.4,162.6 197.9,171.2 230.7,179.8 271.2,188.5 321.4,197.1 383.6,205.7 420.0,210.0"/>
<circle class="fa" cx="105" cy="126" r="4"/><text class="s" x="113" y="122">p = ⅛: 3 bits</text>
<circle class="fa" cx="150" cy="154" r="4"/><text class="s" x="158" y="150">p = ¼: 2 bits</text>
<circle class="fa" cx="240" cy="182" r="4"/><text class="s" x="248" y="178">p = ½: 1 bit</text>
<circle class="fo" cx="420" cy="210" r="5"/><text class="s ok" x="420" y="196" text-anchor="middle">p = 1: 0</text>
<text class="s m" x="240" y="230" text-anchor="middle">½</text><text class="s m" x="420" y="230" text-anchor="middle">1</text><text class="s m" x="60" y="230" text-anchor="middle">0</text>
<text class="s wa" x="84" y="54">rare: big surprise</text>
</svg>
<figcaption>Each halving of the chance adds one bit of surprise; a sure event carries none.</figcaption>
</figure>

**Entropy** is *average surprise* across all possible outcomes, weighted by each outcome's probability:

`H(X) = -Σ p(xᵢ) log₂ p(xᵢ)`

Back to weather app. City with sunshine 99% of time and rain 1% has entropy about 0.08 bits. Average surprise stays tiny, so weather prediction needs barely any information. City with sun half time and rain half time has entropy 1 bit: maximum uncertainty for two outcomes. City with three equally likely states (sunny, rainy, cloudy) reaches about 1.58 bits. More outcomes mean more uncertainty and more bits to describe result.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Left: entropy of a two-outcome city against the chance of rain; it is 0.08 bits at 1 percent and peaks at 1 bit at 50 percent. Right: bars for three cities: 0.08 bits, 1 bit, and 1.58 bits for three equal outcomes."><title>Left: entropy of a two-outcome city against the chance of rain; it is 0.08 bits at 1 percent and peaks at 1 bit at 50 percent. Right: bars for three cities: 0.08 bits, 1 bit, and 1.58 bits for three equal outcomes.</title><desc>Entropy is highest when outcomes are equally likely; more equal outcomes mean more bits.</desc>
<text class="h" x="30" y="24">entropy H, two outcomes</text>
<line class="ln" x1="40" y1="200" x2="240" y2="200"/><line class="ln" x1="40" y1="200" x2="40" y2="50"/>
<path class="gr" d="M40,60 H240"/>
<text class="s m" x="34" y="64" text-anchor="end">1</text><text class="s m" x="34" y="204" text-anchor="end">0</text>
<polyline class="la" points="40.1,199.1 45.1,176.0 50.1,159.6 55.1,146.0 60.1,134.2 65.1,123.8 70.1,114.5 75.1,106.2 80.1,98.8 85.1,92.2 90.1,86.4 95.0,81.2 100.0,76.6 105.0,72.6 110.0,69.2 115.0,66.4 120.0,64.1 125.0,62.3 130.0,61.0 135.0,60.3 140.0,60.0 145.0,60.3 150.0,61.0 155.0,62.3 160.0,64.1 165.0,66.4 170.0,69.2 175.0,72.6 180.0,76.6 185.0,81.2 190.0,86.4 194.9,92.2 199.9,98.8 204.9,106.2 209.9,114.5 214.9,123.8 219.9,134.2 224.9,146.0 229.9,159.6 234.9,176.0 239.9,199.1"/>
<circle class="fo" cx="140" cy="60" r="5"/><text class="s ok" x="140" y="46" text-anchor="middle">50/50: 1 bit</text>
<circle class="fw" cx="42" cy="188.7" r="5"/><text class="s wa" x="52" y="186">99/1: 0.08</text>
<text class="s m" x="40" y="218" text-anchor="middle">0</text><text class="s m" x="140" y="218" text-anchor="middle">½</text><text class="s m" x="240" y="218" text-anchor="middle">1</text>
<text class="s m" x="140" y="240" text-anchor="middle">chance of rain</text>
<line class="gr" x1="270" y1="34" x2="270" y2="236"/>
<text class="h" x="290" y="24">three cities</text>
<line class="ln" x1="290" y1="200" x2="470" y2="200"/>
<rect class="bxw" x="300" y="193" width="40" height="7"/><text class="s" x="320" y="188" text-anchor="middle">0.08</text>
<rect class="bxa" x="360" y="110" width="40" height="90"/><text class="s" x="380" y="102" text-anchor="middle">1.0</text>
<rect class="bxo" x="420" y="58" width="40" height="142"/><text class="s" x="440" y="50" text-anchor="middle">1.58</text>
<text class="s m" x="320" y="218" text-anchor="middle">99/1</text><text class="s m" x="380" y="218" text-anchor="middle">50/50</text><text class="s m" x="440" y="218" text-anchor="middle">⅓ each</text>
<text class="s m" x="380" y="240" text-anchor="middle">bits</text>
</svg>
<figcaption>Entropy is highest when outcomes are equally likely; more equal outcomes mean more bits.</figcaption>
</figure>

Pattern: entropy is highest when outcomes are equally likely and lowest when one outcome is certain. Think filing cabinet. Cabinet with one labeled folder and everything inside has zero entropy. Cabinet with documents scattered across dozens of folders has high entropy. More mess means more information needed to say where anything is.

### Why Logarithms?

Log base caused trouble for years. Why use log at all? Why not some other function that grows for small numbers and shrinks for big ones?

Reason: logarithms make information **additive**. Flip two independent fair coins, total information should be 1 bit + 1 bit = 2 bits, not some strange product. Joint probabilities of independent events multiply (P(A and B) = P(A) × P(B)). Logs turn that multiplication into addition. Whole reason.

Base picks unit. Log base 2 gives bits, log base e (natural log) gives **nats**, log base 10 gives **hartleys**. ML usually uses nats because natural logs work well with calculus and gradients. Base choice is unit conversion, like Celsius vs Fahrenheit. Underlying physics stays same.

### Differential Entropy

When random variable is continuous, replace sum with integral: `h(X) = -∫ p(x) log p(x) dx`. Gaussian with variance σ² has differential entropy `½ log(2πeσ²)`. Wider Gaussians have higher entropy because more spread means more uncertainty about where sample lands.

Oddity: unlike discrete entropy, differential entropy can be **negative**. Very peaked distribution packs so much probability into tiny region that average surprise drops below zero. Strange first time you compute it, but practical trouble is rare. Quirk of continuous formulation, not sign of failure.

### Conditional and Joint Entropy

Back to weather app. Add barometer reading. **Conditional entropy** H(weather | barometer) measures uncertainty left in weather *after* reading barometer. If barometer predicts weather perfectly, conditional entropy is zero. No surprise left. If barometer is broken and random, barometer tells you nothing, so H(weather | barometer) = H(weather).

**Joint entropy** H(weather, barometer) captures total uncertainty in both variables together. Chain rule connects them: `H(X, Y) = H(X) + H(Y|X)`. Total uncertainty equals uncertainty in X plus uncertainty left in Y once X is known. This decomposition drives how decision trees choose splits.

### Entropy in the Wild

Here entropy becomes concrete. In decision trees, information gain at each split node is `H(Y) - H(Y|X)`: reduction in target entropy after splitting on feature X. ID3, C4.5, and descendants run information theory at every node. Feature with highest information gain cuts uncertainty about label most. Tree picks that one.

Entropy also acts as regularizer in reinforcement learning. In Soft Actor-Critic (SAC), entropy bonus is added to policy objective. Higher-entropy policy tries wider range of actions instead of collapsing early into one deterministic choice. Entropy term measures how much policy explores, and algorithm balances reward with exploration.

```python
import numpy as np
# Our weather app: three cities with different predictability
# City A: almost always sunny
city_a = np.array([0.99, 0.005, 0.005])
# City B: equal chance of anything
city_b = np.array([1/3, 1/3, 1/3])
# City C: usually sunny, sometimes rainy, rarely cloudy
city_c = np.array([0.7, 0.2, 0.1])

def entropy(probs):
    # Filter zeros to avoid log(0)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

for name, p in [("Predictable", city_a), ("Chaotic", city_b), ("Realistic", city_c)]:
    print(f"{name} city: H = {entropy(p):.3f} bits")
# Predictable city: H = 0.091 bits
# Chaotic city:     H = 1.585 bits
# Realistic city:   H = 1.157 bits
```

Predictable city needs barely any bits to describe weather. Chaotic city needs most. Filing-cabinet analogy holds: messier distribution needs more information to pin down outcome.

## Cross-Entropy: Measuring How Wrong Your Model Is

Entropy tells us inherent uncertainty in distribution. ML asks different question: true distribution P comes from real data, model distribution Q comes from neural network predictions. How wrong is Q?

Imagine weather app predicts sunny 90%, rainy 8%, cloudy 2%. Real weather is sunny 70%, rainy 20%, cloudy 10%. Model is too confident about sunshine and underestimates rain. **Cross-entropy** measures mismatch:

`H(P, Q) = -Σ p(x) log q(x)`

Think of it this way. Entropy H(P) gives minimum average bits needed to encode weather with perfect model. Cross-entropy H(P, Q) gives bits you actually need when using imperfect model Q. Difference is waste: bits spent on being wrong.

If Q matches P perfectly, cross-entropy equals entropy. Encoding is optimal. If Q is poor approximation, cross-entropy rises. Like tourist using phrasebook for wrong country. Some communication happens, but effort is much higher than for local speaker.

Key connection: when you call `nn.CrossEntropyLoss()` in PyTorch, you compute exactly this. One-hot label is P (truth), softmax output is Q (model belief). Loss measures extra bits wasted because model does not match reality. For binary classification, it reduces to `-[y log(q) + (1-y) log(1-q)]`. That formula is pure information theory.

Another key connection: minimizing cross-entropy loss is equivalent to maximum likelihood estimation. Both ask: make Q match P as closely as possible. One comes from information theory, one from statistics. Both land on same optimization problem.

## KL Divergence: The Exact Cost of Being Wrong

Cross-entropy bundles two parts: inherent uncertainty in data and penalty for being wrong. **KL divergence** (Kullback-Leibler divergence) isolates second part: pure overhead from using Q instead of P:

`D_KL(P ‖ Q) = Σ p(x) log [p(x) / q(x)]`

Fundamental relationship is `H(P, Q) = H(P) + D_KL(P ‖ Q)`. Cross-entropy equals true entropy plus KL divergence. Since H(P) is constant during training, minimizing cross-entropy is *mathematically identical* to minimizing KL divergence. Not coincidence. Not approximation. Identity. Reason cross-entropy loss works.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: true weather P is sunny 0.7, rainy 0.2, cloudy 0.1; the model Q says 0.9, 0.08, 0.02. Right: the cross-entropy of 0.97 nats is a stack of the entropy H of P, 0.80 nats, plus the KL divergence, 0.17 nats."><title>Left: true weather P is sunny 0.7, rainy 0.2, cloudy 0.1; the model Q says 0.9, 0.08, 0.02. Right: the cross-entropy of 0.97 nats is a stack of the entropy H of P, 0.80 nats, plus the KL divergence, 0.17 nats.</title><desc>With the page's weather numbers, cross-entropy 0.97 nats splits into 0.80 nats the weather must cost plus 0.17 nats wasted by the wrong model.</desc>
<text class="h" x="30" y="24">truth P vs model Q</text>
<g transform="translate(0,14)">
<line class="ln" x1="30" y1="200" x2="250" y2="200"/>
<rect class="bxo" x="40" y="74" width="26" height="126"/><rect class="bxa" x="70" y="38" width="26" height="162"/>
<rect class="bxo" x="114" y="164" width="26" height="36"/><rect class="bxa" x="144" y="185.6" width="26" height="14.4"/>
<rect class="bxo" x="188" y="182" width="26" height="18"/><rect class="bxa" x="218" y="196.4" width="26" height="3.6"/>
<text class="s ok" x="53" y="68" text-anchor="middle">.7</text><text class="s ac" x="83" y="32" text-anchor="middle">.9</text>
<text class="s ok" x="127" y="158" text-anchor="middle">.2</text><text class="s ac" x="160" y="178" text-anchor="middle">.08</text>
<text class="s ok" x="201" y="176" text-anchor="middle">.1</text><text class="s ac" x="234" y="190" text-anchor="middle">.02</text>
<text class="s m" x="68" y="218" text-anchor="middle">sunny</text><text class="s m" x="142" y="218" text-anchor="middle">rainy</text><text class="s m" x="216" y="218" text-anchor="middle">cloudy</text>
<rect class="bxo" x="40" y="236" width="12" height="12"/><text class="s" x="58" y="247">P truth</text>
<rect class="bxa" x="130" y="236" width="12" height="12"/><text class="s" x="148" y="247">Q model</text>
</g>
<line class="gr" x1="270" y1="34" x2="270" y2="262"/>
<text class="h" x="290" y="24">cost in nats</text>
<g transform="translate(0,14)">
<line class="ln" x1="290" y1="200" x2="470" y2="200"/>
<rect class="bxo" x="300" y="80" width="56" height="120"/><text class="s" x="328" y="144" text-anchor="middle">0.80</text>
<rect class="bxw" x="300" y="54.5" width="56" height="25.5"/><text class="s" x="328" y="72" text-anchor="middle">0.17</text>
<text class="s ok" x="366" y="144">H(P) entropy</text>
<text class="s wa" x="366" y="72">D_KL waste</text>
<path class="ln" d="M296,54.5 h-6 v145.5 h6"/>
<text class="s" x="300" y="42">H(P,Q) = 0.97</text>
<text class="s m" x="290" y="222">cross-entropy =</text>
<text class="s m" x="290" y="240">entropy + KL</text>
</g>
</svg>
<figcaption>With the page's weather numbers, cross-entropy 0.97 nats splits into 0.80 nats the weather must cost plus 0.17 nats wasted by the wrong model.</figcaption>
</figure>

KL divergence is always non-negative. You can never beat true distribution's own entropy. This fact, called Gibbs' inequality, means best possible cross-entropy loss is H(P), reached only when Q = P exactly.

### Forward vs Reverse KL

Subtle part: forward and reverse KL look similar, but difference matters.

KL divergence is **asymmetric**: D\_KL(P ‖ Q) ≠ D\_KL(Q ‖ P). Not minor detail. Direction choice changes model behavior.

**Forward KL**, D\_KL(P ‖ Q), penalizes Q hard wherever P has mass but Q does not. Model logic: cover everything data might produce. Result is *mode-covering*. Q spreads to blanket all of P, even across low-density regions between modes. Maximum likelihood estimation does this.

**Reverse KL**, D\_KL(Q ‖ P), penalizes Q for placing mass where P is near zero. Model logic: do not put probability where data would not go. Result is *mode-seeking*. Q locks onto one mode of P and ignores others. Variational inference does this.

Picture target distribution P with two peaks, like two clusters of weather patterns. If Q can only be one Gaussian, forward KL stretches Q across both peaks: covers both, fits neither well. Reverse KL collapses Q onto one peak: fits one well, ignores other. Neither is universally right. Choice depends on whether missing mode or being imprecise everywhere hurts more.

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="Target P has two peaks. Top: forward KL fits one wide Gaussian Q that covers both peaks and the empty gap between them. Bottom: reverse KL fits a narrow Q on one peak and ignores the other."><title>Target P has two peaks. Top: forward KL fits one wide Gaussian Q that covers both peaks and the empty gap between them. Bottom: reverse KL fits a narrow Q on one peak and ignores the other.</title><desc>Forward KL makes one Gaussian Q blanket both peaks; reverse KL makes Q sit tightly on one peak.</desc>
<text class="h" x="30" y="22">forward KL(P ‖ Q): mode-covering</text>
<g transform="translate(0,140)">
<line class="ln" x1="30" y1="0" x2="450" y2="0"/>
<polyline class="ln" points="40,-0.0 47,-0.0 53,-0.0 60,-0.0 67,-0.0 73,-0.1 80,-0.2 87,-0.4 93,-1.0 100,-2.0 107,-3.9 113,-7.0 120,-11.6 127,-17.7 133,-25.1 140,-32.9 147,-39.9 153,-44.7 160,-46.5 167,-44.7 173,-39.9 180,-32.9 187,-25.1 193,-17.7 200,-11.6 207,-7.0 213,-3.9 220,-2.1 227,-1.0 233,-0.5 240,-0.4 247,-0.5 253,-1.0 260,-2.1 267,-3.9 273,-7.0 280,-11.6 287,-17.7 293,-25.1 300,-32.9 307,-39.9 313,-44.7 320,-46.5 327,-44.7 333,-39.9 340,-32.9 347,-25.1 353,-17.7 360,-11.6 367,-7.0 373,-3.9 380,-2.0 387,-1.0 393,-0.4 400,-0.2 407,-0.1 413,-0.0 420,-0.0 427,-0.0 433,-0.0 440,-0.0"/>
<polyline class="la" points="40,-1.6 47,-1.9 53,-2.2 60,-2.7 67,-3.2 73,-3.7 80,-4.3 87,-5.0 93,-5.8 100,-6.6 107,-7.5 113,-8.5 120,-9.6 127,-10.7 133,-11.9 140,-13.1 147,-14.3 153,-15.6 160,-16.9 167,-18.2 173,-19.4 180,-20.6 187,-21.7 193,-22.8 200,-23.7 207,-24.6 213,-25.3 220,-25.8 227,-26.2 233,-26.5 240,-26.6 247,-26.5 253,-26.2 260,-25.8 267,-25.3 273,-24.6 280,-23.7 287,-22.8 293,-21.7 300,-20.6 307,-19.4 313,-18.2 320,-16.9 327,-15.6 333,-14.3 340,-13.1 347,-11.9 353,-10.7 360,-9.6 367,-8.5 373,-7.5 380,-6.6 387,-5.8 393,-5.0 400,-4.3 407,-3.7 413,-3.2 420,-2.7 427,-2.2 433,-1.9 440,-1.6"/>
<text class="s m" x="160" y="-54" text-anchor="middle">P</text><text class="s m" x="320" y="-54" text-anchor="middle">P</text>
<text class="s ac" x="240" y="-36" text-anchor="middle">Q</text>
<text class="s wa" x="240" y="18" text-anchor="middle">Q puts mass in the empty gap</text>
</g>
<text class="h" x="30" y="184">reverse KL(Q ‖ P): mode-seeking</text>
<g transform="translate(0,300)">
<line class="ln" x1="30" y1="0" x2="450" y2="0"/>
<polyline class="ln" points="40,-0.0 47,-0.0 53,-0.0 60,-0.0 67,-0.0 73,-0.1 80,-0.2 87,-0.4 93,-1.0 100,-2.0 107,-3.9 113,-7.0 120,-11.6 127,-17.7 133,-25.1 140,-32.9 147,-39.9 153,-44.7 160,-46.5 167,-44.7 173,-39.9 180,-32.9 187,-25.1 193,-17.7 200,-11.6 207,-7.0 213,-3.9 220,-2.1 227,-1.0 233,-0.5 240,-0.4 247,-0.5 253,-1.0 260,-2.1 267,-3.9 273,-7.0 280,-11.6 287,-17.7 293,-25.1 300,-32.9 307,-39.9 313,-44.7 320,-46.5 327,-44.7 333,-39.9 340,-32.9 347,-25.1 353,-17.7 360,-11.6 367,-7.0 373,-3.9 380,-2.0 387,-1.0 393,-0.4 400,-0.2 407,-0.1 413,-0.0 420,-0.0 427,-0.0 433,-0.0 440,-0.0"/>
<polyline class="la" points="40,-0.0 47,-0.0 53,-0.0 60,-0.0 67,-0.1 73,-0.2 80,-0.5 87,-1.1 93,-2.4 100,-4.8 107,-8.9 113,-15.3 120,-24.5 127,-36.5 133,-50.5 140,-65.0 147,-77.9 153,-86.8 160,-90.0 167,-86.8 173,-77.9 180,-65.0 187,-50.5 193,-36.5 200,-24.5 207,-15.3 213,-8.9 220,-4.8 227,-2.4 233,-1.1 240,-0.5 247,-0.2 253,-0.1 260,-0.0 267,-0.0 273,-0.0 280,-0.0 287,-0.0 293,-0.0 300,-0.0 307,-0.0 313,-0.0 320,-0.0 327,-0.0 333,-0.0 340,-0.0 347,-0.0 353,-0.0 360,-0.0 367,-0.0 373,-0.0 380,-0.0 387,-0.0 393,-0.0 400,-0.0 407,-0.0 413,-0.0 420,-0.0 427,-0.0 433,-0.0 440,-0.0"/>
<text class="s ac" x="184" y="-72">Q</text>
<text class="s m" x="320" y="-54" text-anchor="middle">P</text>
<text class="s wa" x="320" y="-80" text-anchor="middle">this peak ignored</text>
</g>
</svg>
<figcaption>Forward KL makes one Gaussian Q blanket both peaks; reverse KL makes Q sit tightly on one peak.</figcaption>
</figure>

This is why variational inference often produces posteriors that are too narrow. It uses reverse KL. Approximate posterior would rather be confidently wrong about some modes than place probability where true posterior is low.

Let's see this concretely with our weather app:

```python
import numpy as np

# True weather distribution (two distinct seasonal patterns blended)
P = np.array([0.4, 0.35, 0.25])  # sunny, rainy, cloudy

# Model A: spreads probability broadly (mode-covering behavior)
Q_cover = np.array([0.33, 0.34, 0.33])

# Model B: locks onto the dominant mode (mode-seeking behavior)
Q_seek = np.array([0.7, 0.2, 0.1])

def kl_divergence(p, q):
    # Only where p > 0
    mask = p > 0
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))

print(f"Forward KL(P ‖ Q_cover): {kl_divergence(P, Q_cover):.4f} nats")
print(f"Forward KL(P ‖ Q_seek):  {kl_divergence(P, Q_seek):.4f} nats")
print(f"Reverse KL(Q_cover ‖ P): {kl_divergence(Q_cover, P):.4f} nats")
print(f"Reverse KL(Q_seek ‖ P):  {kl_divergence(Q_seek, P):.4f} nats")
# Notice: the two directions rank the models differently
```

KL divergence is *not* distance metric. It violates symmetry and triangle inequality. Say "KL divergence *from* P *to* Q," not "KL distance *between* P and Q." Direction encodes design choice about model behavior.

Where does KL divergence show up in practice? Everywhere. In **VAEs**, ELBO loss includes KL term that pushes encoder's approximate posterior toward standard Gaussian prior. In **knowledge distillation**, you minimize KL divergence between teacher soft outputs and student predictions. In **PPO** and **TRPO**, KL penalty keeps new policy from drifting too far from old one. Same leash each time: do not let Q wander too far from reference.

### Jensen-Shannon Divergence

KL divergence asymmetry can be problem. **Jensen-Shannon divergence** (JSD) fixes it by averaging both directions through midpoint distribution M = ½(P + Q):

`JSD(P ‖ Q) = ½ D_KL(P ‖ M) + ½ D_KL(Q ‖ M)`

JSD is symmetric, bounded between 0 and 1 with log base 2, and its square root is proper metric. Original GAN discriminator loss implicitly estimates JSD between real and generated data. Elegant, but practical problem appears early in training: if real and generated distributions do not overlap, JSD saturates and gives no useful gradient. Wasserstein GANs were built for this. Wasserstein distance still gives meaningful gradients when distributions are disjoint.

Phrasebook analogy extends here. KL divergence asks how much harder it is for you, speaking model-Q-language, to communicate in country-P. JSD seats both speakers at one table and measures total miscommunication in both directions. Wasserstein distance asks different question: how much physical effort does it take to rearrange one language into other?

## Mutual Information: What Do These Variables Share?

So far, model Q was compared to truth P. Sometimes question changes. You have two variables, like barometer readings and tomorrow's weather. How much does one tell you about other?

**Mutual information** I(X; Y) answers that question: how much does knowing X reduce uncertainty about Y?

`I(X; Y) = H(Y) - H(Y|X)`

That is formula. Start with uncertainty about Y. Subtract uncertainty left after observing X. Difference is information X gives about Y. Equivalent form is `I(X; Y) = H(X) + H(Y) - H(X, Y)`. Symmetry is real: X tells as much about Y as Y tells about X.

If X and Y are independent, I(X; Y) = 0. Knowing one tells you nothing about other. Broken barometer has zero mutual information with weather. If X completely determines Y, then I(X; Y) = H(Y). All uncertainty disappears. Perfect barometer has mutual information equal to weather's entropy.

Venn diagram gives clear picture. Draw two overlapping circles: H(X) and H(Y). Overlap is mutual information: shared uncertainty. Total area of both circles is joint entropy H(X, Y). Part of Y that does not overlap with X is conditional entropy H(Y|X). Information-theoretic relationships become statements about circle areas.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Two overlapping circles H of X and H of Y. The overlap is the mutual information I of X and Y. The left-only part is H of X given Y, the right-only part is H of Y given X. Both circles together are the joint entropy H of X and Y."><title>Two overlapping circles H of X and H of Y. The overlap is the mutual information I of X and Y. The left-only part is H of X given Y, the right-only part is H of Y given X. Both circles together are the joint entropy H of X and Y.</title><desc>Mutual information is the overlap: the part of Y's uncertainty that X also holds.</desc>
<text class="s ac" x="160" y="24" text-anchor="middle">H(X)</text><text class="s ac" x="320" y="24" text-anchor="middle">H(Y)</text>
<circle class="bxa" cx="190" cy="120" r="90"/>
<circle class="bxa" cx="290" cy="120" r="90"/>
<path class="bxo" d="M240,45.2 A90,90 0 0,1 240,194.8 A90,90 0 0,1 240,45.2 Z"/>
<text class="s" x="148" y="116" text-anchor="middle">H(X|Y)</text><text class="s m" x="148" y="134" text-anchor="middle">X only</text>
<text class="s ok" x="240" y="116" text-anchor="middle">I(X;Y)</text><text class="s m" x="240" y="134" text-anchor="middle">shared</text>
<text class="s" x="332" y="116" text-anchor="middle">H(Y|X)</text><text class="s m" x="332" y="134" text-anchor="middle">Y only</text>
<path class="ln" d="M100,222 v8 h280 v-8"/>
<text class="s" x="240" y="250" text-anchor="middle">both circles: H(X,Y)</text>
<text class="s m" x="20" y="250">I = H(Y) − H(Y|X)</text>
</svg>
<figcaption>Mutual information is the overlap: the part of Y's uncertainty that X also holds.</figcaption>
</figure>

### Feature Selection That Actually Works

Why mutual information matters in practical ML: Pearson correlation measures *linear* relationships. If Y = X² and X is symmetric around zero, Pearson correlation between X and Y is exactly zero. It misses relationship completely. Mutual information sees full picture because it captures *any* statistical dependency, linear or not.

Scikit-learn's `mutual_info_classif` and `mutual_info_regression` use this directly. They estimate mutual information between each feature and target, giving feature-importance score that still works for nonlinear relationships where correlation fails silently.

```python
import numpy as np
from sklearn.feature_selection import mutual_info_classif

# Feature X1: linearly related to target
# Feature X2: nonlinearly related (X2 determines target, but nonlinearly)
# Feature X3: pure noise
np.random.seed(42)
n = 1000
X1 = np.random.randn(n)
X2 = np.random.randn(n)
X3 = np.random.randn(n)

# Target depends on X1 linearly and X2 quadratically
target = 2*X1 + 3*(X2**2) + 0.5*np.random.randn(n)
y = (target > np.median(target)).astype(int)

X = np.column_stack([X1, X2, X3])
mi = mutual_info_classif(X, y, random_state=42)

# Pearson correlation for comparison
corr = [np.abs(np.corrcoef(X[:, i], y)[0, 1]) for i in range(3)]

print("Feature | Mutual Info | |Correlation|")
for i, name in enumerate(["Linear", "Nonlinear", "Noise"]):
    print(f"  {name:10s} | {mi[i]:.3f}       | {corr[i]:.3f}")
# MI catches the nonlinear feature. Correlation misses it.
```

Estimation is hard part. Exact mutual information needs true joint distribution, and we never have that. In practice, k-nearest-neighbor estimators (Kraskov method) approximate it from samples. Works reasonably well in low dimensions, then struggles as dimensionality grows. Curse of dimensionality hits MI estimation hard.

### Contrastive Learning and InfoNCE

Modern contrastive learning (SimCLR, CPC, CLIP) has clean information-theoretic interpretation. **InfoNCE loss**, introduced by van den Oord et al. in 2018, is lower bound on mutual information between two views of same data point. When CLIP aligns image and text embeddings, it maximizes mutual information between visual and linguistic representations of same concept.

In **InfoGAN**, generator maximizes mutual information between subset of latent codes and generated output. Result: those latent codes learn to control interpretable, disentangled factors like rotation, thickness, and style. High mutual information means code actually *determines* variation.

## The Data Processing Inequality

One profound result fits in one line. If X → Y → Z form chain, so Z depends on X only through Y, then:

`I(X; Z) ≤ I(X; Y)`

**Processing data can only destroy information, never create it.** Every transformation, function, and neural-network layer can only lose information about original input. If preprocessing throws away detail from raw signal, no downstream model can recover it. Ever.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="A chain X to Y to Z: raw input, layer 1, layer 2. Below, a bar for I of X and Y and a shorter bar for I of X and Z. Information about X can only shrink along the chain."><title>A chain X to Y to Z: raw input, layer 1, layer 2. Below, a bar for I of X and Y and a shorter bar for I of X and Z. Information about X can only shrink along the chain.</title><desc>Each step can keep or lose information about X, never add it; the lost part is gone for every later layer.</desc>
<defs><marker id="b0206f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="30" width="110" height="50" rx="6"/><text class="h" x="75" y="52" text-anchor="middle">X</text><text class="s" x="75" y="70" text-anchor="middle">raw input</text>
<rect class="bxa" x="185" y="30" width="110" height="50" rx="6"/><text class="h" x="240" y="52" text-anchor="middle">Y</text><text class="s" x="240" y="70" text-anchor="middle">layer 1</text>
<rect class="bxa" x="350" y="30" width="110" height="50" rx="6"/><text class="h" x="405" y="52" text-anchor="middle">Z</text><text class="s" x="405" y="70" text-anchor="middle">layer 2</text>
<path class="la" d="M130,55 H183" marker-end="url(#b0206f1)"/><path class="la" d="M295,55 H348" marker-end="url(#b0206f1)"/>
<text class="s m" x="240" y="104" text-anchor="middle">Z sees X only through Y</text>
<text class="s" x="110" y="140" text-anchor="end">I(X; Y)</text>
<rect class="bxo" x="120" y="124" width="280" height="24"/>
<text class="s" x="110" y="178" text-anchor="end">I(X; Z)</text>
<rect class="bxo" x="120" y="162" width="180" height="24"/>
<rect class="bxw" x="300" y="162" width="100" height="24"/><text class="s wa" x="350" y="178" text-anchor="middle">lost</text>
<text class="s" x="240" y="214" text-anchor="middle">I(X; Z) ≤ I(X; Y): no step can win it back</text>
</svg>
<figcaption>Each step can keep or lose information about X, never add it; the lost part is gone for every later layer.</figcaption>
</figure>

This sounds bleak, but it explains deep learning. Good neural network does not try to preserve all information. It tries to throw away *right* information. Photo of dog contains breed, lighting, camera sensor noise, JPEG compression artifacts, and exact background-wall shade. Breed classifier should keep breed information and discard rest aggressively.

Think of filing cabinet again. Massive cabinet holds every document ever generated: raw input. Job is not building bigger cabinet. Job is building smaller one that keeps documents needed for task and shreds rest. Each neural-network layer is clerk deciding what to keep and what to shred. Data processing inequality says clerk can never un-shred document.

Practical consequence: **feature engineering sets ceiling**. If noisy, badly processed data enters pipeline, data processing inequality guarantees no model can exceed information inside that input. Clean data and extract good features early to raise ceiling for everything downstream. Fancy architecture cannot recover information destroyed before arrival.

Skip connections in ResNets make sense through this lens. Direct path from earlier layers to later ones lets information bypass potentially destructive transformations. They raise information floor of deep networks.

## The Information Bottleneck

Naftali Tishby and colleagues formalized key idea: goal of learned representation is to **compress input while preserving what matters about target**. Given input X, representation T, and target Y, information bottleneck objective minimizes:

`I(X; T) - β · I(T; Y)`

First term says: compress, reduce how much T remembers about X. Second says: keep parts that predict Y. Parameter β controls tradeoff. High β means prioritize prediction accuracy. Low β means prioritize compression.

In 2017, Shwartz-Ziv and Tishby proposed two distinct phases in deep-network training, visible on information plane plotting I(T; X) vs I(T; Y) for each layer over training. First comes **fitting phase**: mutual information with target Y rises as network learns prediction. Then comes **compression phase**: mutual information with input X falls as network forgets irrelevant details.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="The information plane: horizontal axis I of T and X, vertical axis I of T and Y. A layer's path first goes up and right during fitting, then turns left while staying high during compression."><title>The information plane: horizontal axis I of T and X, vertical axis I of T and Y. A layer's path first goes up and right during fitting, then turns left while staying high during compression.</title><desc>Proposed training path of a layer: it first learns about the target, then forgets details of the input.</desc>
<defs><marker id="b0206g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0206g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0206g3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="60" y="22">information plane (one layer)</text>
<path class="ln" d="M60,230 H450" marker-end="url(#b0206g1)"/><text class="s m" x="450" y="250" text-anchor="end">I(T; X): memory of input →</text>
<path class="ln" d="M60,230 V40" marker-end="url(#b0206g1)"/><text class="s m" x="68" y="52">I(T; Y)</text><text class="s m" x="68" y="68">target info ↑</text>
<path class="la" d="M90,214 C150,200 260,150 352,88" marker-end="url(#b0206g2)"/>
<circle class="fa" cx="90" cy="214" r="5"/><text class="s m" x="100" y="226">start</text>
<path class="lo" d="M370,80 C330,62 270,60 212,62" marker-end="url(#b0206g3)"/>
<text class="s ac" x="250" y="176">1. fitting: I(T;Y) rises</text>
<text class="s ok" x="440" y="46" text-anchor="end">2. compression: I(T;X) falls</text>
<text class="s wa" x="450" y="270" text-anchor="end">seen with tanh; debated for ReLU</text>
</svg>
<figcaption>Proposed training path of a layer: it first learns about the target, then forgets details of the input.</figcaption>
</figure>

Open question: is this compression phase universal? Evidence is strong for networks with saturating activations like tanh, where gradient noise naturally drives compression. ReLU networks are murkier: some studies find compression, others do not. Information bottleneck remains powerful lens for understanding deep learning, but universality debate is real and still ongoing.

What is not debatable: good representations compress. Embedding that preserves everything is useless because it is input. Embedding that throws away everything is also useless because it is constant. Sweet spot is keeping what task needs and discarding rest. Information bottleneck formalizes that tradeoff.

## Fisher Information

Everything so far — entropy, cross-entropy, KL divergence, mutual information — measures properties of distributions. **Fisher information** asks different question: how sensitive is distribution to changes in its parameters?

`I(θ) = E[(∂/∂θ log p(x; θ))²]`

This is expected squared gradient of log-likelihood. Equivalent form is negative expected second derivative: **curvature** of log-likelihood surface. High Fisher information at parameter value θ means likelihood landscape has sharp curvature there. Data is very informative about θ, and small changes in θ cause large changes in how data looks.

Crude visualization: stand on hilly landscape. Fisher information tells you how steep hills are around you. If terrain is sharply curved, meaning high Fisher information, you can pinpoint position precisely because small step changes altitude noticeably. If terrain is flat, meaning low Fisher information, you can wander far without view changing. Data then tells you little about exact position.

**Cramér-Rao bound** makes this precise: no unbiased estimator of θ can have variance lower than 1/I(θ). More Fisher information means tighter bounds on parameter accuracy. This is fundamental limit on learning from data. Problem sets it, not weakness in algorithm.

In deep learning, Fisher information powers **natural gradient descent**. Ordinary gradient descent treats parameter space as flat, so step size 0.01 means same thing everywhere. Parameter space is not flat. Small weight change in one layer might barely affect output, while same change elsewhere might be catastrophic. Fisher information matrix captures that curved geometry. Natural gradient descent adjusts gradient by inverse Fisher information matrix, so step sizes are measured by change in model *output distribution*, not raw parameter movement. This drives K-FAC and similar second-order optimizers.

**Elastic Weight Consolidation** (EWC) pushes idea further. When training on task B after task A, EWC uses diagonal of Fisher information matrix from task A to identify important parameters. High Fisher information means data was very sensitive to that parameter. Important parameters get penalty for changing during task B training: `L_EWC = L_B + (λ/2) Σ Fᵢ(θᵢ - θ*ᵢ)²`. Parameters old task did not need much, with low Fᵢ, can change freely. Parameters old task depended on, with high Fᵢ, stay pinned. Result is principled defense against catastrophic forgetting, grounded in information geometry.

## The Bigger Picture: Why ML Speaks Information Theory

We started with surprise: unlikely events carry more information than likely ones. From there came entropy, average surprise; cross-entropy, cost of wrong model; and KL divergence, pure waste from being wrong. Everyday loss function turned out to be information-theoretic quantity. Then came mutual information, shared knowledge between variables; data processing inequality, which says destroyed information stays destroyed; information bottleneck, where good representations compress intelligently; and Fisher information, which measures sensitivity to parameter changes.

These are not separate tools sharing old math. They are faces of one insight: **learning is compression**. Model that generalizes well finds compact description of patterns in data, keeping signal and discarding noise.

**Minimum Description Length** (MDL) principle makes this explicit: best model compresses data most efficiently. Total cost is bits for model description plus bits for data given model. Complex model with many parameters costs more to describe but may encode data cheaply. Simple model is cheap to describe but may encode data poorly. MDL says minimize sum. This is bias-variance tradeoff stated in bits. L1/L2 regularization, dropout, and pruning all reduce model description length.

**Variational inference** turns KL divergence into computational tool. Find distribution q(z) that minimizes D\_KL(q(z) ‖ p(z|x)), making approximate posterior as close as possible to true posterior. True posterior is intractable, so we maximize Evidence Lower Bound (ELBO) instead. Math is equivalent. This powers VAEs. Normalizing flows and diffusion models can be viewed as making q(z) more flexible to shrink KL gap.

Recent theoretical work uses mutual information to bound generalization error. Intuition: if learning algorithm output has high mutual information with specific training set, it has memorized training-specific noise and will generalize poorly. Data augmentation, dropout, and noise injection help partly because they reduce this memorization, lowering mutual information between learned model and particular training examples.

Next time you see KL divergence term in loss function, hear "information gain" in decision tree, or wonder why cross-entropy loss plateaus above zero, do not just nod and move on. Recognize information-theoretic machinery underneath. Keep solid mental model of what it is doing and why.

```python
import numpy as np
from scipy.stats import entropy as sp_entropy

def entropy_bits(probs):
    """Entropy in bits."""
    return sp_entropy(probs, base=2)

def cross_entropy(p, q):
    """Cross-entropy H(P, Q) in nats."""
    return -np.sum(p * np.log(q))
def kl_div(p, q):
    """KL divergence D_KL(P ‖ Q) in nats."""
    mask = p > 0
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))

def jsd(p, q):
    """Jensen-Shannon divergence in nats."""
    m = 0.5 * (p + q)
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)

def info_gain(parent, left, right):
    """Information gain for a binary split (decision tree)."""
    n = len(parent)
    h_parent = entropy_bits(np.bincount(parent) / n)
    h_left = entropy_bits(np.bincount(left) / len(left))
    h_right = entropy_bits(np.bincount(right) / len(right))
    return h_parent - (len(left)/n * h_left + len(right)/n * h_right)

# ── Demo: the full information theory toolkit ──

P = np.array([0.7, 0.2, 0.1])    # true weather distribution
Q = np.array([0.5, 0.3, 0.2])    # model's prediction

print("══ Core Quantities ══")
print(f"Entropy H(P):           {sp_entropy(P):.4f} nats")
print(f"Cross-entropy H(P,Q):   {cross_entropy(P, Q):.4f} nats")
print(f"KL divergence D(P‖Q):  {kl_div(P, Q):.4f} nats")
print(f"Verify H(P,Q) = H(P) + KL: {sp_entropy(P) + kl_div(P, Q):.4f} nats")
print(f"JSD(P, Q):              {jsd(P, Q):.4f} nats")

print("\n══ Decision Tree Split ══")
labels = np.array([0, 0, 0, 0, 0, 1, 1, 1])  # 5 sunny, 3 rainy
left = np.array([1, 1, 1, 0])   # high-humidity group
right = np.array([0, 0, 0, 0])  # low-humidity group
print(f"Information gain: {info_gain(labels, left, right):.3f} bits")
```

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Decision tree split from the code. The parent has 5 sunny and 3 rainy days, entropy 0.954 bits. High humidity gets 1 sunny and 3 rainy, entropy 0.811. Low humidity gets 4 sunny, entropy 0. Weighted child entropy is 0.406, so the information gain is 0.549 bits."><title>Decision tree split from the code. The parent has 5 sunny and 3 rainy days, entropy 0.954 bits. High humidity gets 1 sunny and 3 rainy, entropy 0.811. Low humidity gets 4 sunny, entropy 0. Weighted child entropy is 0.406, so the information gain is 0.549 bits.</title><desc>The split leaves one pure group, so it removes 0.549 of the 0.954 bits of uncertainty about the weather.</desc>
<defs><marker id="b0206h1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="14" width="200" height="72" rx="6"/>
<text class="s" x="240" y="34" text-anchor="middle">all 8 days</text>
<circle class="fo" cx="186" cy="52" r="6"/><circle class="fo" cx="202" cy="52" r="6"/><circle class="fo" cx="218" cy="52" r="6"/><circle class="fo" cx="234" cy="52" r="6"/><circle class="fo" cx="250" cy="52" r="6"/><circle class="fw" cx="266" cy="52" r="6"/><circle class="fw" cx="282" cy="52" r="6"/><circle class="fw" cx="298" cy="52" r="6"/>
<text class="s" x="240" y="78" text-anchor="middle">H = 0.954 bits</text>
<path class="ln" d="M200,86 L132,126" marker-end="url(#b0206h1)"/><path class="ln" d="M280,86 L348,126" marker-end="url(#b0206h1)"/>
<text class="s m" x="152" y="104" text-anchor="end">high humidity</text><text class="s m" x="328" y="104">low humidity</text>
<rect class="bxw" x="30" y="128" width="190" height="72" rx="6"/>
<circle class="fo" cx="95" cy="150" r="6"/><circle class="fw" cx="111" cy="150" r="6"/><circle class="fw" cx="127" cy="150" r="6"/><circle class="fw" cx="143" cy="150" r="6"/>
<text class="s" x="125" y="176" text-anchor="middle">4 days, H = 0.811</text>
<text class="s m" x="125" y="194" text-anchor="middle">still mixed</text>
<rect class="bxo" x="260" y="128" width="190" height="72" rx="6"/>
<circle class="fo" cx="331" cy="150" r="6"/><circle class="fo" cx="347" cy="150" r="6"/><circle class="fo" cx="363" cy="150" r="6"/><circle class="fo" cx="379" cy="150" r="6"/>
<text class="s" x="355" y="176" text-anchor="middle">4 days, H = 0</text>
<text class="s m" x="355" y="194" text-anchor="middle">pure</text>
<text class="s" x="30" y="230">children: 4/8·0.811 + 4/8·0 = 0.406</text>
<text class="s ok" x="30" y="254">gain = 0.954 − 0.406 = 0.549 bits</text>
<circle class="fo" cx="36" cy="276" r="6"/><text class="s" x="48" y="281">sunny</text><circle class="fw" cx="116" cy="276" r="6"/><text class="s" x="128" y="281">rainy</text>
</svg>
<figcaption>The split leaves one pure group, so it removes 0.549 of the 0.954 bits of uncertainty about the weather.</figcaption>
</figure>

## Recall

1. Why does information theory use logarithms?
2. What is the relationship between cross-entropy, entropy and KL divergence?
3. How do forward KL and reverse KL behave differently?
4. Why is mutual information better than Pearson correlation for feature selection?
5. What does the data processing inequality say?

<details><summary>Answers</summary>

1. Logs make information additive. Independent events multiply probabilities, and the log turns that product into a sum (two fair coins give 1 bit + 1 bit = 2 bits).
2. H(P, Q) = H(P) + D_KL(P ‖ Q). H(P) is constant in training, so minimizing cross-entropy is the same as minimizing KL divergence.
3. Forward KL D_KL(P ‖ Q) is mode-covering: Q spreads over all of P (MLE does this). Reverse KL D_KL(Q ‖ P) is mode-seeking: Q locks onto one mode (variational inference does this).
4. Pearson only measures linear relationships (for Y = X² with symmetric X it is zero). Mutual information captures any statistical dependency.
5. If X → Y → Z, then I(X; Z) ≤ I(X; Y). Processing can only destroy information, never create it, so feature engineering sets a ceiling.

</details>

## Related on BackpropBytes

- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
- [03 Mathematical Foundations · Full syllabus](../syllabus/03-mathematical-foundations.html)
