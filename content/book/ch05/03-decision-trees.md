# Decision Trees

*CART · Gini & Entropy · Pruning · Feature importance · The variance problem*

## Idea
A decision tree asks yes-or-no questions about features. It picks each question greedily to make the purest child piles. One tree is easy to read but very unstable, and that instability is why ensembles exist.

## Picture
```mermaid
flowchart LR
    accTitle: Decision Trees
    accDescr: Flowchart: All samples at root; Try every feature and threshold; Score: Gini or entropy drop; Pick biggest drop, greedy; Repeat on each child; Prune: max_depth or ccp_alpha; ...
  A["All samples at root"] --> B["Try every feature and threshold"]
  B --> C["Score: Gini or entropy drop"]
  C --> D["Pick biggest drop, greedy"]
  D --> E["Repeat on each child"]
  E --> F["Prune: max_depth or ccp_alpha"]
  F --> G["Leaf predicts class or mean"]
  G --> H["One tree: low bias, high variance"]
  H --> I["Average or boost many trees"]
```

## The Game of Twenty Questions

Decision trees look simple—flowchart as machine learning model. But backbone of tabular winners: Random Forests, XGBoost, LightGBM. Need inside view. Here it is.

Decision trees became formal learning algorithm in 1984 with CART by Leo Breiman and team. Idea came earlier; Ross Quinlan later published ID3 in 1986 and C4.5 in 1993. Today trees power credit scoring, medical diagnosis, fraud detection, recommendation systems. Not strongest alone. Core unit of ensemble methods.

## A Tiny Fruit Stand

Run fruit stand. Customers dump fruit into bin. You sort: apple, orange, lemon. Each fruit has three measurements—color on redness scale 0 to 10, diameter in centimeters, surface texture (smooth = 0, bumpy = 1). Here are six fruits:

| Fruit | Color | Diameter | Texture | Label |
|---|---|---|---|---|
| 1 | 8 | 7.0 | 0 | Apple |
| 2 | 3 | 6.5 | 1 | Orange |
| 3 | 7 | 7.2 | 0 | Apple |
| 4 | 2 | 5.0 | 0 | Lemon |
| 5 | 4 | 6.8 | 1 | Orange |
| 6 | 1 | 4.5 | 0 | Lemon |

Decision tree plays Twenty Questions. Ask one yes-or-no question on one feature. Split fruit into two piles. Ask next question on each pile. Each question narrows options. Each answer sends you down one branch.

For fruit, tree might ask: "Is color > 5?" High-redness fruits (1 and 3, both apples) go left. Rest go right. Then right pile might ask: "Is texture == 1?" Bumpy fruits (2 and 5, both oranges) go one way. Smooth low-color fruits (4 and 6, both lemons) go other way.

```text
Is color > 5?
├── Yes → Apple  (fruits 1, 3)
└── No  → Is texture == 1?
          ├── Yes → Orange  (fruits 2, 5)
          └── No  → Lemon   (fruits 4, 6)
```

That is decision tree. Three questions. Fruit sorted perfectly. Each internal node asks one feature question. Each branch is yes-or-no answer. Each leaf is prediction. Napkin logic. Anyone can follow.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="The fruit tree: root asks color greater than 5; yes gives apple, fruits 1 and 3; no asks texture equals 1; yes gives orange, fruits 2 and 5; no gives lemon, fruits 4 and 6. Below, the same tree cuts the color-texture plane into three boxes."><title>The fruit tree: root asks color greater than 5; yes gives apple, fruits 1 and 3; no asks texture equals 1; yes gives orange, fruits 2 and 5; no gives lemon, fruits 4 and 6. Below, the same tree cuts the color-texture plane into three boxes.</title><desc>Each question is one cut on one feature; three leaves carve the color-texture plane into three pure boxes.</desc>
<defs><marker id="b0503an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="16" width="140" height="38" rx="5"/>
<text x="240" y="39.9" text-anchor="middle">color &gt; 5?</text>
<rect class="bxo" x="46" y="100" width="128" height="46" rx="5"/>
<text x="110" y="119.9" text-anchor="middle">Apple</text>
<text class="s m" x="110" y="136.2" text-anchor="middle">fruits 1, 3</text>
<rect class="bxa" x="270" y="100" width="140" height="38" rx="5"/>
<text x="340" y="123.9" text-anchor="middle">texture = 1?</text>
<rect class="bxo" x="208" y="182" width="120" height="46" rx="5"/>
<text x="268" y="201.9" text-anchor="middle">Orange</text>
<text class="s m" x="268" y="218.2" text-anchor="middle">fruits 2, 5</text>
<rect class="bxo" x="350" y="182" width="120" height="46" rx="5"/>
<text x="410" y="201.9" text-anchor="middle">Lemon</text>
<text class="s m" x="410" y="218.2" text-anchor="middle">fruits 4, 6</text>
<path class="ln" d="M205,54 L130,98" marker-end="url(#b0503an)"/>
<text class="s m" x="152" y="70" text-anchor="end">yes</text>
<path class="ln" d="M275,54 L330,98" marker-end="url(#b0503an)"/>
<text class="s m" x="312" y="70">no</text>
<path class="ln" d="M310,138 L278,180" marker-end="url(#b0503an)"/>
<text class="s m" x="284" y="158" text-anchor="end">yes</text>
<path class="ln" d="M370,138 L402,180" marker-end="url(#b0503an)"/>
<text class="s m" x="394" y="158">no</text>
<text class="s m" x="20" y="262">texture</text>
<rect class="bxo" x="70" y="266" width="190" height="36" rx="0"/>
<text class="s" x="76" y="289">orange</text>
<rect class="bx" x="70" y="316" width="190" height="36" rx="0"/>
<text class="s" x="254" y="339" text-anchor="end">lemon</text>
<rect class="bxa" x="260" y="266" width="190" height="86" rx="0"/>
<text class="s" x="444" y="289" text-anchor="end">apple</text>
<line class="la" x1="260" y1="258" x2="260" y2="360"/>
<text class="s ac" x="260" y="376" text-anchor="middle">color = 5</text>
<text class="s m" x="56" y="288" text-anchor="end">1</text>
<text class="s m" x="56" y="338" text-anchor="end">0</text>
<circle class="fb" cx="374" cy="334" r="9"/>
<circle class="ln" cx="374" cy="334" r="9"/>
<text class="s" x="374" y="338" text-anchor="middle">1</text>
<circle class="fb" cx="184" cy="284" r="9"/>
<circle class="ln" cx="184" cy="284" r="9"/>
<text class="s" x="184" y="288" text-anchor="middle">2</text>
<circle class="fb" cx="336" cy="334" r="9"/>
<circle class="ln" cx="336" cy="334" r="9"/>
<text class="s" x="336" y="338" text-anchor="middle">3</text>
<circle class="fb" cx="146" cy="334" r="9"/>
<circle class="ln" cx="146" cy="334" r="9"/>
<text class="s" x="146" y="338" text-anchor="middle">4</text>
<circle class="fb" cx="222" cy="284" r="9"/>
<circle class="ln" cx="222" cy="284" r="9"/>
<text class="s" x="222" y="288" text-anchor="middle">5</text>
<circle class="fb" cx="108" cy="334" r="9"/>
<circle class="ln" cx="108" cy="334" r="9"/>
<text class="s" x="108" y="338" text-anchor="middle">6</text>
<path class="ln" d="M70,360 H458" marker-end="url(#b0503an)"/>
<text class="s m" x="450" y="394" text-anchor="end">color (0 to 10)</text>
<text class="s m" x="70" y="376" text-anchor="middle">0</text>
<text class="s m" x="450" y="376" text-anchor="middle">10</text>
</svg>
<figcaption>Each question is one cut on one feature; three leaves carve the color-texture plane into three pure boxes.</figcaption>
</figure>

Key question: why ask color first, not diameter? Why threshold 5, not 4 or 6? Tree did not guess. Tried every possible question. Picked cleanest split. Need way to measure mess.

## Measuring Mess: Gini Impurity

Before any question, all six fruits sit in one pile: 2 apples, 2 oranges, 2 lemons. Pile fully mixed. Random grab, random label guess from proportions, many misses. Need number for that mess.

**Gini impurity** measures exactly that. Probability random sample gets misclassified if labeled randomly by class proportions at that node. Formula:

```text
Gini = 1 - Σ(pᵢ²)
```

where pᵢ is class i proportion. For starting pile, three classes, each 2/6 = 1/3.

```text
Gini = 1 - ((1/3)² + (1/3)² + (1/3)²)
     = 1 - (1/9 + 1/9 + 1/9)
     = 1 - 3/9
     = 1 - 0.333
     = 0.667
```

Near maximum mess. Now split on "color > 5." Left child gets fruits 1 and 3—both apples. Its Gini:

```text
Gini_left = 1 - (1.0²) = 0.0
```

Zero. Pure node. One class only. Right child gets fruits 2, 4, 5, 6—two oranges, two lemons.

```text
Gini_right = 1 - ((2/4)² + (2/4)²)
           = 1 - (0.25 + 0.25)
           = 0.5
```

To score split overall, take weighted average of child impurity by sample counts. Left gets 2 of 6. Right gets 4 of 6.

```text
Gini_split = (2/6) × 0.0 + (4/6) × 0.5
           = 0 + 0.333
           = 0.333
```

Start at 0.667. Drop to 0.333. Gini reduction = 0.334. Tree tries every split on every feature, computes this drop, picks biggest one. Goal: cleanest child nodes. Fruit piles close to single class.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Root pile of 2 apples, 2 oranges, 2 lemons has Gini 0.667. Split color greater than 5 gives a left pile of 2 apples with Gini 0 and a right pile of 2 oranges and 2 lemons with Gini 0.5. Weighted Gini is 2/6 times 0 plus 4/6 times 0.5 equals 0.333, a drop of 0.334."><title>Root pile of 2 apples, 2 oranges, 2 lemons has Gini 0.667. Split color greater than 5 gives a left pile of 2 apples with Gini 0 and a right pile of 2 oranges and 2 lemons with Gini 0.5. Weighted Gini is 2/6 times 0 plus 4/6 times 0.5 equals 0.333, a drop of 0.334.</title><desc>Score a split by the size-weighted Gini of its children: 0.667 at the root drops to 0.333.</desc>
<defs><marker id="b0503bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="140" y="14" width="200" height="72" rx="6"/>
<circle class="ln" cx="180" cy="38" r="10"/>
<text class="s" x="180" y="42" text-anchor="middle">A</text>
<circle class="ln" cx="204" cy="38" r="10"/>
<text class="s" x="204" y="42" text-anchor="middle">A</text>
<circle class="ln" cx="228" cy="38" r="10"/>
<text class="s" x="228" y="42" text-anchor="middle">O</text>
<circle class="ln" cx="252" cy="38" r="10"/>
<text class="s" x="252" y="42" text-anchor="middle">O</text>
<circle class="ln" cx="276" cy="38" r="10"/>
<text class="s" x="276" y="42" text-anchor="middle">L</text>
<circle class="ln" cx="300" cy="38" r="10"/>
<text class="s" x="300" y="42" text-anchor="middle">L</text>
<text class="s" x="240" y="74" text-anchor="middle">Gini = 0.667</text>
<path class="ln" d="M200,86 L130,124" marker-end="url(#b0503bn)"/>
<path class="ln" d="M280,86 L350,124" marker-end="url(#b0503bn)"/>
<text class="s ac" x="240" y="110" text-anchor="middle">color &gt; 5?</text>
<rect class="bxo" x="50" y="126" width="140" height="72" rx="6"/>
<circle class="ln" cx="108" cy="150" r="10"/>
<text class="s" x="108" y="154" text-anchor="middle">A</text>
<circle class="ln" cx="132" cy="150" r="10"/>
<text class="s" x="132" y="154" text-anchor="middle">A</text>
<text class="s ok" x="120" y="186" text-anchor="middle">Gini = 0.0</text>
<rect class="bx" x="290" y="126" width="140" height="72" rx="6"/>
<circle class="ln" cx="324" cy="150" r="10"/>
<text class="s" x="324" y="154" text-anchor="middle">O</text>
<circle class="ln" cx="348" cy="150" r="10"/>
<text class="s" x="348" y="154" text-anchor="middle">O</text>
<circle class="ln" cx="372" cy="150" r="10"/>
<text class="s" x="372" y="154" text-anchor="middle">L</text>
<circle class="ln" cx="396" cy="150" r="10"/>
<text class="s" x="396" y="154" text-anchor="middle">L</text>
<text class="s" x="360" y="186" text-anchor="middle">Gini = 0.5</text>
<text class="s m" x="120" y="216" text-anchor="middle">weight 2/6</text>
<text class="s m" x="360" y="216" text-anchor="middle">weight 4/6</text>
<rect class="bxa" x="60" y="230" width="360" height="40" rx="5"/>
<text class="s" x="240" y="254.2" text-anchor="middle">(2/6)·0 + (4/6)·0.5 = 0.333   drop 0.334</text>
</svg>
<figcaption>Score a split by the size-weighted Gini of its children: 0.667 at the root drops to 0.333.</figcaption>
</figure>

Gini 0 means pure node. Gini 0.5 for binary, or higher for multi-class, means maximum confusion. Tree hunts zeros.

## The Other Yardstick: Entropy and Information Gain

Key point: Gini and entropy usually behave same. Entropy still matters because it comes from information theory and shows same idea from another angle.

**Entropy** measures uncertainty. If you might pick any fruit from pile, entropy high. If pile is all apples, outcome known—entropy zero. Formula:

```text
Entropy = -Σ(pᵢ × log₂(pᵢ))
```

For our starting pile of 2 apples, 2 oranges, 2 lemons:

```text
Entropy = -(1/3 × log₂(1/3)) × 3
        = -(1/3 × (-1.585)) × 3
        = 1.585
```

Pure node has entropy 0. Binary 50/50 split has entropy 1.0. Main difference from Gini: scale. Entropy can exceed 1.0 in multi-class problems. Shape stays similar. Both peak when classes are evenly distributed and hit zero when node is pure.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="For two classes, against the share p of one class: entropy peaks at 1.0 and Gini peaks at 0.5, both at p equal 0.5, and both are 0 for a pure node."><title>For two classes, against the share p of one class: entropy peaks at 1.0 and Gini peaks at 0.5, both at p equal 0.5, and both are 0 for a pure node.</title><desc>Same shape, different scale: both are 0 on pure nodes and peak at a 50/50 mix.</desc>
<defs><marker id="b0503cn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M54,210 H444" marker-end="url(#b0503cn)"/>
<path class="ln" d="M54,210 V20" marker-end="url(#b0503cn)"/>
<text class="s m" x="50" y="14">impurity</text>
<path class="la" d="M54,210 L57.2,198.1 L60.3,189 L63.5,181.1 L66.7,173.9 L69.8,167.2 L73,160.9 L76.2,155 L79.3,149.4 L82.5,144.1 L85.7,139.1 L88.8,134.2 L92,129.6 L95.2,125.2 L98.3,120.9 L101.5,116.8 L104.7,112.9 L107.8,109.1 L111,105.5 L114.2,101.9 L117.3,98.6 L120.5,95.3 L123.7,92.2 L126.8,89.2 L130,86.2 L133.2,83.4 L136.3,80.7 L139.5,78.1 L142.7,75.6 L145.8,73.2 L149,70.9 L152.2,68.7 L155.3,66.6 L158.5,64.5 L161.7,62.6 L164.8,60.7 L168,58.9 L171.2,57.2 L174.3,55.6 L177.5,54 L180.7,52.6 L183.8,51.2 L187,49.9 L190.2,48.6 L193.3,47.5 L196.5,46.4 L199.7,45.4 L202.8,44.4 L206,43.6 L209.2,42.8 L212.3,42 L215.5,41.4 L218.7,40.8 L221.8,40.3 L225,39.8 L228.2,39.4 L231.3,39.1 L234.5,38.9 L237.7,38.7 L240.8,38.6 L244,38.6 L247.2,38.6 L250.3,38.7 L253.5,38.9 L256.7,39.1 L259.8,39.4 L263,39.8 L266.2,40.3 L269.3,40.8 L272.5,41.4 L275.7,42 L278.8,42.8 L282,43.6 L285.2,44.4 L288.3,45.4 L291.5,46.4 L294.7,47.5 L297.8,48.6 L301,49.9 L304.2,51.2 L307.3,52.6 L310.5,54 L313.7,55.6 L316.8,57.2 L320,58.9 L323.2,60.7 L326.3,62.6 L329.5,64.5 L332.7,66.6 L335.8,68.7 L339,70.9 L342.2,73.2 L345.3,75.6 L348.5,78.1 L351.7,80.7 L354.8,83.4 L358,86.2 L361.2,89.2 L364.3,92.2 L367.5,95.3 L370.7,98.6 L373.8,101.9 L377,105.5 L380.2,109.1 L383.3,112.9 L386.5,116.8 L389.7,120.9 L392.8,125.2 L396,129.6 L399.2,134.2 L402.3,139.1 L405.5,144.1 L408.7,149.4 L411.8,155 L415,160.9 L418.2,167.2 L421.3,173.9 L424.5,181.1 L427.7,189 L430.8,198.1 L434,210"/>
<path class="lo" d="M54,210 L58.8,205.8 L63.5,201.6 L68.2,197.6 L73,193.7 L77.8,189.9 L82.5,186.2 L87.2,182.6 L92,179.1 L96.8,175.8 L101.5,172.5 L106.2,169.3 L111,166.3 L115.8,163.3 L120.5,160.5 L125.2,157.8 L130,155.1 L134.8,152.6 L139.5,150.2 L144.2,147.9 L149,145.7 L153.8,143.6 L158.5,141.6 L163.2,139.8 L168,138 L172.8,136.3 L177.5,134.8 L182.2,133.3 L187,132 L191.8,130.8 L196.5,129.6 L201.2,128.6 L206,127.7 L210.8,126.9 L215.5,126.2 L220.2,125.6 L225,125.1 L229.8,124.8 L234.5,124.5 L239.2,124.3 L244,124.3 L248.7,124.3 L253.5,124.5 L258.2,124.8 L263,125.1 L267.8,125.6 L272.5,126.2 L277.2,126.9 L282,127.7 L286.8,128.6 L291.5,129.6 L296.2,130.8 L301,132 L305.8,133.3 L310.5,134.8 L315.2,136.3 L320,138 L324.8,139.8 L329.5,141.6 L334.2,143.6 L339,145.7 L343.8,147.9 L348.5,150.2 L353.2,152.6 L358,155.1 L362.8,157.8 L367.5,160.5 L372.2,163.3 L377,166.3 L381.8,169.3 L386.5,172.5 L391.2,175.8 L396,179.1 L400.8,182.6 L405.5,186.2 L410.2,189.9 L415,193.7 L419.8,197.6 L424.5,201.6 L429.2,205.8 L434,210"/>
<text class="s ac" x="244" y="30.6" text-anchor="middle">entropy, max 1.0</text>
<text class="s ok" x="244" y="116.3" text-anchor="middle">Gini, max 0.5</text>
<text class="s m" x="54" y="228" text-anchor="middle">0</text>
<text class="s m" x="244" y="228" text-anchor="middle">0.5</text>
<text class="s m" x="434" y="228" text-anchor="middle">1</text>
<text class="s m" x="48" y="42.6" text-anchor="end">1</text>
<text class="s m" x="48" y="128.3" text-anchor="end">0.5</text>
<text class="s m" x="48" y="214" text-anchor="end">0</text>
<text class="s m" x="244" y="250" text-anchor="middle">p = share of one class in the node</text>
</svg>
<figcaption>Same shape, different scale: both are 0 on pure nodes and peak at a 50/50 mix.</figcaption>
</figure>

**Information gain** = parent entropy minus weighted average of child entropies. It measures uncertainty removed by split. Biggest reduction wins.

Key point: in practice, Gini and entropy produce almost same trees. Research shows chosen split differs in under 2% of cases. Gini is slightly faster because no logarithm. Scikit-learn defaults to Gini. Good default. In interviews, honest answer: choice rarely matters.

Historical wrinkle: Quinlan's ID3 (1986) used information gain, but information gain favors features with many distinct values. Feature like "customer\_id" can get huge information gain by creating tiny pure nodes. Quinlan fixed this in C4.5 (1993) with **gain ratio**—information gain divided by feature's own entropy (split information), penalizing features that scatter data into many small groups. Breiman's CART used Gini impurity instead and avoided much of problem by always making binary splits.

## The CART Algorithm — Greedy and Proud of It

With mess metric ready, algorithm is straightforward. CART—Classification and Regression Trees—came from Breiman, Friedman, Olshen, and Stone in 1984. It still underlies scikit-learn's `DecisionTreeClassifier`.

At each node, CART checks each feature. For continuous feature, it sorts values and tests every midpoint between adjacent values as candidate threshold. For fruit color values [1, 2, 3, 4, 7, 8], thresholds are 1.5, 2.5, 3.5, 5.5, 7.5. For each candidate, it splits data left and right, computes weighted Gini impurity of children, records reduction from parent. After trying every threshold on every feature, it picks feature-threshold pair with biggest impurity reduction. Then it repeats on each child until node is pure or some limit stops growth.

Trace one step. Root has all six fruits. CART tests every possible split:

```text
Feature: Color
  threshold 1.5 → left: {Lemon}  right: {Apple,Orange,Apple,Lemon,Orange}
  threshold 2.5 → left: {Lemon,Lemon}  right: {Apple,Orange,Apple,Orange}
  threshold 3.5 → left: {Orange,Lemon,Lemon}  right: {Apple,Apple,Orange}
  threshold 5.5 → left: {Orange,Lemon,Orange,Lemon}  right: {Apple,Apple}
  ...
Feature: Diameter
  (similarly, tries every midpoint)
Feature: Texture
  threshold 0.5 → left: {Apple,Apple,Lemon,Lemon}  right: {Orange,Orange}
```

For each candidate, CART computes Gini reduction. Split "color > 5.5" makes one pure apple child (Gini = 0) and one child with two oranges and two lemons (Gini = 0.5). Weighted reduction is 0.334, tied for best among candidates. CART breaks tie and picks it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Weighted child Gini for each candidate split. Color 1.5 and 7.5 give 0.533, color 3.5 gives 0.444, and color 2.5, color 5.5 and texture 0.5 all give 0.333, the lowest, against 0.667 at the root."><title>Weighted child Gini for each candidate split. Color 1.5 and 7.5 give 0.533, color 3.5 gives 0.444, and color 2.5, color 5.5 and texture 0.5 all give 0.333, the lowest, against 0.667 at the root.</title><desc>Lower is better. Three candidates tie at 0.333; CART takes one of them (the text uses color &gt; 5.5).</desc>
<text class="s m" x="20" y="24">Weighted Gini of children (lower is better)</text>
<text class="s" x="122" y="57" text-anchor="end">color 1.5</text>
<rect class="bx" x="130" y="40" width="228.429" height="24" rx="2"/>
<text class="s" x="364.429" y="57">0.533</text>
<text class="s" x="122" y="91" text-anchor="end">color 2.5</text>
<rect class="bxo" x="130" y="74" width="142.714" height="24" rx="2"/>
<text class="s ok" x="278.714" y="91">0.333</text>
<text class="s" x="122" y="125" text-anchor="end">color 3.5</text>
<rect class="bx" x="130" y="108" width="190.286" height="24" rx="2"/>
<text class="s" x="326.286" y="125">0.444</text>
<text class="s" x="122" y="159" text-anchor="end">color 5.5</text>
<rect class="bxa" x="130" y="142" width="142.714" height="24" rx="2"/>
<text class="s ok" x="278.714" y="159">0.333</text>
<text class="s" x="122" y="193" text-anchor="end">color 7.5</text>
<rect class="bx" x="130" y="176" width="228.429" height="24" rx="2"/>
<text class="s" x="364.429" y="193">0.533</text>
<text class="s" x="122" y="227" text-anchor="end">texture 0.5</text>
<rect class="bxo" x="130" y="210" width="142.714" height="24" rx="2"/>
<text class="s ok" x="278.714" y="227">0.333</text>
<line class="lw dash" x1="415.857" y1="34" x2="415.857" y2="250"/>
<text class="s wa" x="415.857" y="268" text-anchor="middle">root 0.667</text>
<line class="ln" x1="130" y1="34" x2="130" y2="250"/>
<text class="s m" x="130" y="268" text-anchor="middle">0</text>
<text class="s m" x="20" y="292">Diameter thresholds are scored the same way.</text>
</svg>
<figcaption>Lower is better. Three candidates tie at 0.333; CART takes one of them (the text uses color &gt; 5.5).</figcaption>
</figure>

Process is **greedy**. At each node, CART picks locally best split. Future splits do not matter. Split that looks weak now might enable great split two levels later, but CART never sees that. Finding globally optimal tree is NP-hard (Hyafil and Rivest, 1976). So greedy wins.

Optimal tree is NP-hard. So every trained decision tree is approximation. Good approximation. Still approximation.

Greedy search has big consequence: first split casts long shadow. If one extra sample changes root from "color > 5.5" to "diameter > 6.0," every later split changes too. Whole structure cascades from that first choice. That instability matters later. It becomes core tree property.

## Pruning: The Art of Knowing When to Stop

Without checks, tree keeps splitting until every leaf holds one class—or one sample. On tiny fruit set, that gives perfect accuracy. On real data with ten thousand samples and hundred features, that gives nightmare tree with thousands of leaves, memorizing quirks and noise. Training accuracy: 100%. Test accuracy: garbage.

Think gardener pruning rose bush. Wild branches waste energy, produce no flowers. Pruning cuts excess, keeps signal. Tree pruning does same. Cut branches that learn noise, not pattern.

Two strategies. Two philosophies.

**Pre-pruning**: stop wild growth early. Set limits before training. Main controls: `max_depth`, `min_samples_split`, `min_samples_leaf`. Most important is `max_depth`. Depth 5 means at most 2⁵ = 32 leaves. Depth 20 means over million. Difference: interpretable model vs lookup table.

Risk of pre-pruning: stop too early. Split that looks useless at depth 3 might unlock strong split at depth 4. Hard cutoff hides it.

**Post-pruning** does opposite. Grow full tree first, then cut back. Common version is **cost-complexity pruning**, exposed in scikit-learn by `ccp_alpha`. Idea:

```text
R_α(T) = R(T) + α × |T|
```

where R(T) is tree misclassification rate, |T| is number of leaves, and α is complexity penalty. Larger α means stronger penalty, more pruning, simpler tree. α = 0 means no penalty and full unpruned tree. As α grows, subtrees collapse into leaves when extra accuracy is not worth complexity.

Elegant part: α is not guessed. Scikit-learn's `cost_complexity_pruning_path` computes α values where tree structure changes. Each α gives different tree size. Cross-validation picks best validation performer.

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_breast_cancer
import numpy as np

X, y = load_breast_cancer(return_X_y=True)

# Grow full tree to compute the pruning path
full_tree = DecisionTreeClassifier(random_state=42)
path = full_tree.cost_complexity_pruning_path(X, y)
alphas = path.ccp_alphas[:-1]  # last alpha gives a single-node tree

# Cross-validate each candidate alpha
cv_scores = [
    cross_val_score(
        DecisionTreeClassifier(ccp_alpha=a, random_state=42),
        X, y, cv=5, scoring='accuracy'
    ).mean()
    for a in alphas
]
best_alpha = alphas[np.argmax(cv_scores)]
print(f"Best alpha: {best_alpha:.4f}, CV accuracy: {max(cv_scores):.4f}")

# Train the final pruned tree
tree = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=42)
tree.fit(X, y)
print(f"Depth: {tree.get_depth()}, Leaves: {tree.get_n_leaves()}")
```

This usually gives tree 4–8 levels deep instead of 20+. Pruning path gives menu. Cross-validation picks item. Post-pruning sees whole tree before cutting. Often better than pre-pruning alone.

Common practice: set reasonable `max_depth` (say 10–15) to keep training fast, then use `ccp_alpha` to tune final size.

## Feature Importance — and Its Trap

Each split records impurity reduction. After training, sum total reduction from each feature, normalize to 1.0, rank features by contribution. This is **impurity-based feature importance**. Comes free with trained tree.

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
feature_names = data.feature_names
X_train, y_train = data.data, data.target

tree = DecisionTreeClassifier(max_depth=5, random_state=42)
tree.fit(X_train, y_train)

for name, importance in sorted(
    zip(feature_names, tree.feature_importances_),
    key=lambda x: -x[1]
)[:5]:
    print(f"{name:30s} {importance:.4f}")
```

Useful for quick sense of model drivers. But trap waiting.

**Impurity-based importance is biased toward features with many unique values.** Reason: more unique values mean more candidate split points. More candidates mean more chances for one lucky large impurity drop. Random column with unique values per row—like customer ID—can look "important" because it creates pure single-sample nodes.

Fix: **permutation importance**. After training, shuffle one feature across samples, breaking its link to target. Measure accuracy drop. Big drop means feature truly mattered. Tiny drop means it did not, no matter how many split points it had.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Permutation importance: take the test set, shuffle one column so it no longer matches its rows, score the trained model again, and read the accuracy drop. A useful feature gives a big drop; an ID-like column gives almost none."><title>Permutation importance: take the test set, shuffle one column so it no longer matches its rows, score the trained model again, and read the accuracy drop. A useful feature gives a big drop; an ID-like column gives almost none.</title><desc>Shuffle one column, rescore, and read the drop: a big drop means the model truly used that feature.</desc>
<defs><marker id="b0503fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="86" y="24" text-anchor="middle">test set</text>
<text class="s m" x="40" y="44" text-anchor="middle">f1</text>
<rect class="bx" x="20" y="52" width="40" height="18" rx="2"/>
<rect class="bx" x="20" y="74" width="40" height="18" rx="2"/>
<rect class="bx" x="20" y="96" width="40" height="18" rx="2"/>
<rect class="bx" x="20" y="118" width="40" height="18" rx="2"/>
<rect class="bx" x="20" y="140" width="40" height="18" rx="2"/>
<text class="s m" x="84" y="44" text-anchor="middle">f2</text>
<rect class="bx" x="64" y="52" width="40" height="18" rx="2"/>
<rect class="bx" x="64" y="74" width="40" height="18" rx="2"/>
<rect class="bx" x="64" y="96" width="40" height="18" rx="2"/>
<rect class="bx" x="64" y="118" width="40" height="18" rx="2"/>
<rect class="bx" x="64" y="140" width="40" height="18" rx="2"/>
<text class="s m" x="128" y="44" text-anchor="middle">id</text>
<rect class="bx" x="108" y="52" width="40" height="18" rx="2"/>
<rect class="bx" x="108" y="74" width="40" height="18" rx="2"/>
<rect class="bx" x="108" y="96" width="40" height="18" rx="2"/>
<rect class="bx" x="108" y="118" width="40" height="18" rx="2"/>
<rect class="bx" x="108" y="140" width="40" height="18" rx="2"/>
<text class="s" x="84" y="66" text-anchor="middle">r1</text>
<text class="s" x="84" y="88" text-anchor="middle">r2</text>
<text class="s" x="84" y="110" text-anchor="middle">r3</text>
<text class="s" x="84" y="132" text-anchor="middle">r4</text>
<text class="s" x="84" y="154" text-anchor="middle">r5</text>
<text class="s" x="256" y="24" text-anchor="middle">shuffle f2</text>
<text class="s m" x="210" y="44" text-anchor="middle">f1</text>
<rect class="bx" x="190" y="52" width="40" height="18" rx="2"/>
<rect class="bx" x="190" y="74" width="40" height="18" rx="2"/>
<rect class="bx" x="190" y="96" width="40" height="18" rx="2"/>
<rect class="bx" x="190" y="118" width="40" height="18" rx="2"/>
<rect class="bx" x="190" y="140" width="40" height="18" rx="2"/>
<text class="s m" x="254" y="44" text-anchor="middle">f2</text>
<rect class="bxw" x="234" y="52" width="40" height="18" rx="2"/>
<rect class="bxw" x="234" y="74" width="40" height="18" rx="2"/>
<rect class="bxw" x="234" y="96" width="40" height="18" rx="2"/>
<rect class="bxw" x="234" y="118" width="40" height="18" rx="2"/>
<rect class="bxw" x="234" y="140" width="40" height="18" rx="2"/>
<text class="s m" x="298" y="44" text-anchor="middle">id</text>
<rect class="bx" x="278" y="52" width="40" height="18" rx="2"/>
<rect class="bx" x="278" y="74" width="40" height="18" rx="2"/>
<rect class="bx" x="278" y="96" width="40" height="18" rx="2"/>
<rect class="bx" x="278" y="118" width="40" height="18" rx="2"/>
<rect class="bx" x="278" y="140" width="40" height="18" rx="2"/>
<text class="s" x="254" y="66" text-anchor="middle">r4</text>
<text class="s" x="254" y="88" text-anchor="middle">r1</text>
<text class="s" x="254" y="110" text-anchor="middle">r5</text>
<text class="s" x="254" y="132" text-anchor="middle">r2</text>
<text class="s" x="254" y="154" text-anchor="middle">r3</text>
<path class="la" d="M160,96 H182" marker-end="url(#b0503fa)"/>
<rect class="bxa" x="350" y="62" width="120" height="60" rx="5"/>
<text class="s" x="410" y="88.2" text-anchor="middle">same model</text>
<text class="s" x="410" y="104.2" text-anchor="middle">score again</text>
<path class="la" d="M326,96 H346" marker-end="url(#b0503fa)"/>
<text class="s m" x="20" y="190">drop in accuracy after shuffling:</text>
<text class="s" x="140" y="218" text-anchor="end">f2: useful</text>
<rect class="bxo" x="150" y="202" width="150" height="22" rx="2"/>
<text class="s" x="140" y="248" text-anchor="end">id: many values</text>
<rect class="bx" x="150" y="232" width="8" height="22" rx="2"/>
<text class="s ok" x="310" y="218">big drop: matters</text>
<text class="s m" x="166" y="248">tiny drop: did not matter</text>
</svg>
<figcaption>Shuffle one column, rescore, and read the drop: a big drop means the model truly used that feature.</figcaption>
</figure>

```python
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42)

tree = DecisionTreeClassifier(max_depth=5, random_state=42)
tree.fit(X_train, y_train)

result = permutation_importance(tree, X_test, y_test,
                                n_repeats=10, random_state=42)
for name, importance in sorted(
    zip(feature_names, result.importances_mean),
    key=lambda x: -x[1]
)[:5]:
    print(f"{name:30s} {importance:.4f}")
```

Permutation importance measures real predictive power, not accident of many candidate splits. Best answer to "which features matter?" especially in production, where rankings guide decisions.

Deeper option: **SHAP values** (SHapley Additive exPlanations). They come from game theory and give per-sample, per-feature attribution. For tree models, TreeSHAP computes them in polynomial time, so large datasets stay practical. But permutation importance is strong default for quick, reliable rankings.

## The Variance Problem: Why One Tree Is Never Enough

Most important tree fact. Ensembles, boosting, Kaggle pipelines—all trace back here.

Decision tree is **high-variance, low-bias** learner. It can carve very complex decision boundaries (low bias), but reacts strongly to exact training data (high variance). Remove five samples, add five new ones, and you may get *completely different tree*—different root feature, thresholds, structure, predictions.

Small data change can produce tree that looks nothing like original. Not slightly different. Unrecognizably different.

Reason goes back to greedy algorithm. Root split casts long shadow. If two features are close at root—say Gini reduction 0.334 vs 0.331—a few samples can flip winner. Once root changes, child nodes hold different subsets. Next splits use different data. Cascade continues. By leaves, trees may share almost nothing.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two trees from almost the same data. Tree 1 roots on color greater than 5.5 with a Gini drop of 0.334. After a few samples change, tree 2 roots on diameter greater than 6.0 with 0.331. Every split below differs."><title>Two trees from almost the same data. Tree 1 roots on color greater than 5.5 with a Gini drop of 0.334. After a few samples change, tree 2 roots on diameter greater than 6.0 with 0.331. Every split below differs.</title><desc>Two near-tied root splits: a few changed samples flip the winner, and every split below follows a different path.</desc>
<defs><marker id="b0503gn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="120" y="22" text-anchor="middle">data</text>
<rect class="bxa" x="45" y="32" width="150" height="44" rx="5"/>
<text class="s" x="120" y="50.2" text-anchor="middle">color &gt; 5.5</text>
<text class="s m" x="120" y="66.2" text-anchor="middle">drop 0.334</text>
<path class="ln" d="M120,76 L60,110" marker-end="url(#b0503gn)"/>
<rect class="bx" x="20" y="112" width="80" height="34" rx="5"/>
<text class="s" x="60" y="133.2" text-anchor="middle">ask q₁</text>
<path class="ln" d="M60,146 L38,176" marker-end="url(#b0503gn)"/>
<rect class="bx" x="22" y="178" width="32" height="22" rx="3"/>
<path class="ln" d="M60,146 L82,176" marker-end="url(#b0503gn)"/>
<rect class="bx" x="66" y="178" width="32" height="22" rx="3"/>
<path class="ln" d="M120,76 L180,110" marker-end="url(#b0503gn)"/>
<rect class="bx" x="140" y="112" width="80" height="34" rx="5"/>
<text class="s" x="180" y="133.2" text-anchor="middle">ask q₂</text>
<path class="ln" d="M180,146 L158,176" marker-end="url(#b0503gn)"/>
<rect class="bx" x="142" y="178" width="32" height="22" rx="3"/>
<path class="ln" d="M180,146 L202,176" marker-end="url(#b0503gn)"/>
<rect class="bx" x="186" y="178" width="32" height="22" rx="3"/>
<text class="s m" x="360" y="22" text-anchor="middle">data, 5 rows changed</text>
<rect class="bxw" x="285" y="32" width="150" height="44" rx="5"/>
<text class="s" x="360" y="50.2" text-anchor="middle">diameter &gt; 6.0</text>
<text class="s m" x="360" y="66.2" text-anchor="middle">drop 0.331</text>
<path class="ln" d="M360,76 L300,110" marker-end="url(#b0503gn)"/>
<rect class="bx" x="260" y="112" width="80" height="34" rx="5"/>
<text class="s" x="300" y="133.2" text-anchor="middle">ask q₃</text>
<path class="ln" d="M300,146 L278,176" marker-end="url(#b0503gn)"/>
<rect class="bx" x="262" y="178" width="32" height="22" rx="3"/>
<path class="ln" d="M300,146 L322,176" marker-end="url(#b0503gn)"/>
<rect class="bx" x="306" y="178" width="32" height="22" rx="3"/>
<path class="ln" d="M360,76 L420,110" marker-end="url(#b0503gn)"/>
<rect class="bx" x="380" y="112" width="80" height="34" rx="5"/>
<text class="s" x="420" y="133.2" text-anchor="middle">ask q₄</text>
<path class="ln" d="M420,146 L398,176" marker-end="url(#b0503gn)"/>
<rect class="bx" x="382" y="178" width="32" height="22" rx="3"/>
<path class="ln" d="M420,146 L442,176" marker-end="url(#b0503gn)"/>
<rect class="bx" x="426" y="178" width="32" height="22" rx="3"/>
<line class="gr" x1="240" y1="30" x2="240" y2="210"/>
<text class="s" x="240" y="236" text-anchor="middle">Different root → different subsets → different tree.</text>
<text class="s wa" x="240" y="258" text-anchor="middle">That disagreement is variance.</text>
</svg>
<figcaption>Two near-tied root splits: a few changed samples flip the winner, and every split below follows a different path.</figcaption>
</figure>

Twenty Questions again: change first question from "Is it a mammal?" to "Does it live in water?" Every follow-up changes. Whole game takes different path.

Why this matters: model that changes sharply under small data perturbations is not reliable alone. Two trees trained on different random samples from same population may agree on broad trends but disagree hard on specific predictions. That disagreement *is* variance. Variance means unreliable predictions.

Insight that changed tree ML: **if single trees have low bias and high variance, average many trees.** Averaging independent estimates reduces variance without raising bias. That became Random Forests (Breiman, 2001): train many trees on bootstrap samples, use random feature subsets at each split, average predictions. Individual trees are wild. Average is stable and strong.

Instead of averaging independent trees, build each new tree to fix previous mistakes. That is Gradient Boosting (Friedman, 1999). It powers XGBoost, LightGBM, and CatBoost—the models that dominate structured data in industry and competitions.

Single-tree instability is not defect. Raw material for ensembles. Without variance, nothing to average out. Without diversity, nothing to boost. Weak single tree helps make strong forest.

## What Trees Can't Do

Decision trees have real limits. Know these better than strength lists.

**Trees cannot extrapolate.** Fundamental limit. If training house prices range from $100k to $500k, regression tree will *never* predict $600k. Each leaf predicts mean of training samples in that leaf, and mean of values between 100k and 500k cannot exceed 500k. Linear model can extend beyond training range. So standalone tree fails on time series or any domain where future values exceed history. Same limit hits Random Forests too.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="House price against size. Training prices run from 100k to 500k. The regression tree is a staircase that stays flat at its last leaf beyond the data and never reaches 600k. A linear model keeps rising past 500k."><title>House price against size. Training prices run from 100k to 500k. The regression tree is a staircase that stays flat at its last leaf beyond the data and never reaches 600k. A linear model keeps rising past 500k.</title><desc>Each leaf predicts a mean of training prices, so the tree goes flat past the data; a line keeps going.</desc>
<defs><marker id="b0503hn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,220 H450" marker-end="url(#b0503hn)"/>
<path class="ln" d="M60,220 V20" marker-end="url(#b0503hn)"/>
<text class="s m" x="56" y="14">price ($k)</text>
<rect class="bxw" x="326.0" y="30" width="114" height="190" rx="0"/>
<text class="s wa" x="383" y="160.3" text-anchor="middle">no training</text>
<text class="s wa" x="383" y="176.3" text-anchor="middle">data here</text>
<path class="ln dash" d="M60,192.9 L440,35.4"/>
<path class="la" d="M60,182 139.8,182 L139.8,152.1 215.8,152.1 L215.8,122.3 284.2,122.3 L284.2,92.4 440,92.4"/>
<circle class="fm" cx="79" cy="190.1" r="3.5"/>
<circle class="fm" cx="105.6" cy="179.3" r="3.5"/>
<circle class="fm" cx="128.4" cy="176.6" r="3.5"/>
<circle class="fm" cx="155" cy="160.3" r="3.5"/>
<circle class="fm" cx="174" cy="154.9" r="3.5"/>
<circle class="fm" cx="204.4" cy="141.3" r="3.5"/>
<circle class="fm" cx="227.2" cy="138.6" r="3.5"/>
<circle class="fm" cx="250" cy="122.3" r="3.5"/>
<circle class="fm" cx="272.8" cy="116.9" r="3.5"/>
<circle class="fm" cx="295.6" cy="100.6" r="3.5"/>
<circle class="fm" cx="318.4" cy="84.3" r="3.5"/>
<text class="s m" x="54" y="196.9" text-anchor="end">100</text>
<line class="gr" x1="60" y1="192.9" x2="440" y2="192.9"/>
<text class="s m" x="54" y="88.3" text-anchor="end">500</text>
<line class="gr" x1="60" y1="84.3" x2="440" y2="84.3"/>
<text class="s m" x="54" y="61.1" text-anchor="end">600</text>
<line class="gr" x1="60" y1="57.1" x2="440" y2="57.1"/>
<text class="s m" x="303.2" y="82.1" text-anchor="end">linear</text>
<text class="s ac" x="436.2" y="110.4" text-anchor="end">tree stays flat</text>
<text class="s m" x="250" y="240" text-anchor="middle">house size</text>
<text class="s" x="250" y="262" text-anchor="middle">Tree output never leaves 100k to 500k.</text>
</svg>
<figcaption>Each leaf predicts a mean of training prices, so the tree goes flat past the data; a line keeps going.</figcaption>
</figure>

**Trees draw staircase boundaries.** Each split is perpendicular to one feature axis—"Is color > 5?" gives vertical line in feature space. Tree cannot draw diagonal boundary directly. If true separation runs at 45 degrees through color-diameter space, tree approximates it with staircase: horizontal and vertical cuts zigzagging along real boundary. More depth gives finer staircase, but more overfitting. This is axis-aligned split limitation. Oblique decision trees split on linear combinations of features (like "0.3 × color + 0.7 × diameter > 4") and can draw diagonals with fewer nodes, but they are harder to train, harder to interpret, and rare in practice. Ensembles of axis-aligned trees usually work better.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A true boundary at 45 degrees in color-diameter space. A shallow tree follows it with 3 big steps; a deeper tree uses 8 smaller steps, closer but with more splits and more overfitting risk."><title>A true boundary at 45 degrees in color-diameter space. A shallow tree follows it with 3 big steps; a deeper tree uses 8 smaller steps, closer but with more splits and more overfitting risk.</title><desc>Axis-aligned cuts can only draw a staircase along a diagonal boundary; more depth makes finer steps.</desc>
<text class="s" x="110" y="24" text-anchor="middle">shallow tree</text>
<rect class="bx" x="20" y="40" width="180" height="180" rx="0"/>
<line class="lw dash" x1="20" y1="220" x2="200" y2="40"/>
<path class="la" d="M20.0,190.0 L80.0,190.0 L80.0,130.0 L140.0,130.0 L140.0,70.0 L200.0,70.0"/>
<text class="s ac" x="110" y="238" text-anchor="middle">3 steps</text>
<text class="s" x="350" y="24" text-anchor="middle">deeper tree</text>
<rect class="bx" x="260" y="40" width="180" height="180" rx="0"/>
<line class="lw dash" x1="260" y1="220" x2="440" y2="40"/>
<path class="la" d="M260.0,208.8 L282.5,208.8 L282.5,186.2 L305.0,186.2 L305.0,163.8 L327.5,163.8 L327.5,141.2 L350.0,141.2 L350.0,118.8 L372.5,118.8 L372.5,96.2 L395.0,96.2 L395.0,73.8 L417.5,73.8 L417.5,51.2 L440.0,51.2"/>
<text class="s ac" x="350" y="238" text-anchor="middle">8 steps</text>
<text class="s wa" x="220" y="270" text-anchor="end">dashed: true boundary</text>
<text class="s ac" x="240" y="270">solid: tree cuts</text>
</svg>
<figcaption>Axis-aligned cuts can only draw a staircase along a diagonal boundary; more depth makes finer steps.</figcaption>
</figure>

**Categorical features require encoding in scikit-learn.** `DecisionTreeClassifier` in sklearn cannot handle string categories natively. You must one-hot encode or ordinal encode first. One-hot encoding with 50 categories makes 50 binary columns, fragmenting split decisions and diluting importance. Ordinal encoding adds arbitrary order that tree treats as meaningful. LightGBM and CatBoost handle categorical features natively by finding optimal category groupings at each split. Real advantage.

**Missing values need workarounds.** Sklearn trees cannot handle NaN values. You must impute before training. Original CART had clever fix: **surrogate splits**. For each split, CART finds other feature splits that mimic primary split closely. If sample is missing primary split feature, tree uses best available surrogate to route it. XGBoost and LightGBM do something else: learn **default direction** for missing values at each split, trying left and right during training and keeping lower-loss option. Elegant. Often better than manual imputation.

**No feature scaling needed.** Practical advantage. Trees care about ordering, not magnitude. Income in dollars or millions gives same optimal threshold. No StandardScaler. No MinMaxScaler. Raw features fine.

## Regression Trees: Same Idea, Different Score

So far, examples used classification. CART does regression too. Logic stays same—recursive greedy splitting. Score changes. Instead of Gini impurity or entropy, regression tree minimizes **mean squared error** (MSE) at each split. It chooses split that maximizes *variance reduction* in target.

Each leaf predicts mean of training samples that land there. That is why regression trees cannot extrapolate. Prediction is always mean of training values, never beyond max or min being averaged.

Regression trees are building blocks of gradient boosted regression, arguably strongest method for tabular regression. Trees inside boosting are usually shallow—depth 3 to 6—and each fits residual errors of current ensemble. More on that in ensemble section.

## The History We Inherited

Worth knowing where these algorithms came from. Design choices still echo in every tree trained today.

In 1984, Leo Breiman and three co-authors published CART. CART introduced binary splits, Gini impurity, cost-complexity pruning, and surrogate splits for missing values. It handled classification and regression. First comprehensive, principled tree-building algorithm.

Two years later, Ross Quinlan published ID3. Simpler algorithm. Used information gain (entropy) and multi-way splits for categorical features. Easier to implement, but weaker: no continuous features, no missing values, and split bias toward high-cardinality features.

Quinlan fixed these in C4.5 (1993). It added gain ratio to debias splitting, support for continuous features via thresholds, missing-value handling through probability-based routing, and post-pruning. C4.5 became one of most cited ML algorithms.

Today, scikit-learn follows CART approach: binary splits, Gini or entropy, cost-complexity pruning. Gradient boosting libraries—XGBoost, LightGBM, CatBoost—still build on CART foundation with their own innovations. Tree trained in 2024 is direct descendant of Breiman's 1984 book.

## Recall
1. What is the Gini impurity of a pile with 2 apples, 2 oranges and 2 lemons?
2. Why does CART choose splits greedily instead of searching for the best whole tree?
3. Why is impurity-based feature importance biased, and what is the fix?
4. Why can a regression tree never predict a value above its training maximum?
5. What is the difference between pre-pruning and post-pruning?

<details><summary>Answers</summary>

1. Gini = 1 − ((1/3)² + (1/3)² + (1/3)²) = 1 − 3/9 ≈ 0.667.
2. Finding the globally optimal tree is NP-hard (Hyafil and Rivest, 1976). So every trained tree is a greedy approximation.
3. Features with many unique values have more candidate split points, so more chances of a lucky large impurity drop; an ID-like column can look important. Fix: permutation importance, which shuffles one feature and measures the accuracy drop.
4. Each leaf predicts the mean of the training samples in that leaf, and a mean of values between the minimum and maximum cannot go beyond them.
5. Pre-pruning stops growth early with limits such as `max_depth`, `min_samples_split`, `min_samples_leaf`. Post-pruning grows the full tree and then cuts it back, for example cost-complexity pruning with `ccp_alpha` chosen by cross-validation.

</details>

## Related on BackpropBytes
- [Missing data](../learn/32-missing-data.html)
- [153 — Missing Data — The Kind That Looks Like Data](../topics/153-missing-data-the-kind-that-looks-like-data.html)
- [155 — Categorical, string columns, memory profiling](../topics/155-categorical-string-columns-memory-profiling.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
