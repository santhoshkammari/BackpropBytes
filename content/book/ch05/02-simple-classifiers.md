# Simple Classifiers

*k-NN · Naive Bayes*

## Idea
Two simple, fast classifiers. k-NN predicts by letting the nearest training points vote. Naive Bayes predicts by multiplying per-feature probabilities. Both are strong baselines and teach distance, scaling, dimensionality and probability.

## Picture
```mermaid
flowchart TD
    accTitle: Simple Classifiers
    accDescr: Flowchart: New fruit: 150 g, redness 7; k-NN: which fruits look most similar?; Naive Bayes: which class is most probable?; Standardize features; Distance: Euclidean or Manhattan; ...
  A["New fruit: 150 g, redness 7"] --> B["k-NN: which fruits look most similar?"]
  A --> C["Naive Bayes: which class is most probable?"]
  B --> D["Standardize features"]
  D --> E["Distance: Euclidean or Manhattan"]
  E --> F["k nearest neighbors vote"]
  C --> G["Prior P(class)"]
  C --> H["Per-feature likelihoods, assumed independent"]
  G --> I["Sum log-probabilities, Laplace smoothing"]
  H --> I
  F --> J["Predicted label"]
  I --> J
```

Simple look, big lesson. These two algorithms teach *why* machine learning works. Dig in.

What they are. k-Nearest Neighbors (KNN) predicts by finding training examples most similar to new point, then letting them vote. Naive Bayes predicts with probability theory, combining evidence from multiple features independently. Both old. Both fast. Both have crisp failure modes. Both save hours as baseline models on real problems. Both also teach distance, probability, independence, dimensionality — ideas everywhere in machine learning.

Before dive in. We build both algorithms from scratch with one running example: sorting fruit at farmers' market. Three fruit types — apples, oranges, lemons — each described by two measurements: weight in grams and color-redness score from 0 to 10. Same numbers stay with us across page. Math real. We work every calculation. By code section, nothing should feel mysterious.

Ready. Go.

**What we'll cover**

- Ask your neighbors — the KNN algorithm built from scratch
  - What "close" means — Euclidean and Manhattan distances on real fruit data
  - The Voronoi map — k=1 decision boundaries as territorial ownership
  - Turning the k dial — bias-variance made visible
  - Feature scaling — why unscaled features silently break everything
  - The curse of empty rooms — dimensionality and its consequences
  - Making it fast — KD-trees, ball trees, FAISS, HNSW
- Counting evidence instead — the shift to Naive Bayes
  - Bayes' theorem from scratch — built on the fruit example
  - The naive trick — why independence works for ranking
  - Three flavors — Gaussian, Multinomial, Bernoulli, Complement
  - The zero-probability catastrophe — and Laplace smoothing
  - Surviving the numbers — the log-space trick
  - Text classification: the killer app — NB + TF-IDF
- When simple wins
- Wrap-up

## Ask Your Neighbors

Picture booth at farmers' market. You sort fruit by hand — apples in one bin, oranges in another, lemons in third. Friend hands you unfamiliar fruit and asks what it is. You compare it to fruit already sorted. Find most similar ones. Check labels. If three most similar fruits are oranges, answer "orange." That is k-Nearest Neighbors.

Whole algorithm = neighborhood poll. To classify new point, find *k* training examples most similar to it, count labels, return majority class. For regression — predicting continuous number instead of category — average neighbors' values instead of voting. No traditional training phase. No weights. No optimization. Model memorizes full training set, works at prediction time. Computer scientists call this a **lazy learner**. Name fits.

Numbers now. Three fruits already sorted:

| **Fruit** | **Weight (g)** | **Redness (0–10)** | **Label** |
|---|---|---|---|
| Fruit A | 182 | 8 | apple |
| Fruit B | 130 | 6 | orange |
| Fruit C | 115 | 2 | lemon |

Mystery fruit arrives: weight 150 g, redness 7. Need label. With k=1, answer is whichever training fruit is closest. First need definition of "close."

### What "Close" Means

Most natural closeness measure: straight-line distance from geometry — **Euclidean distance**. Between points (a₁, a₂) and (b₁, b₂), distance is hypotenuse length: `sqrt((a₁ − b₁)² + (a₂ − b₂)²)`. Compute mystery-fruit distance to each known fruit.

Fruit A distance (apple): `sqrt((182 − 150)² + (8 − 7)²) = sqrt(32² + 1²) = sqrt(1025) ≈ 32.0`

Fruit B distance (orange): `sqrt((130 − 150)² + (6 − 7)²) = sqrt(20² + 1²) = sqrt(401) ≈ 20.0`

Fruit C distance (lemon): `sqrt((115 − 150)² + (2 − 7)²) = sqrt(35² + 5²) = sqrt(1250) ≈ 35.4`

Fruit B closest. With k=1, predict **orange**. Mystery fruit is most similar to orange in weight-redness space.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Scatter of weight against redness. The mystery fruit at 150 grams, redness 7, is 32.0 from apple A, 20.0 from orange B and 35.4 from lemon C, so with k equal 1 it is called orange."><title>Scatter of weight against redness. The mystery fruit at 150 grams, redness 7, is 32.0 from apple A, 20.0 from orange B and 35.4 from lemon C, so with k equal 1 it is called orange.</title><desc>The mystery fruit is closest to orange B (20.0), so 1-NN predicts orange.</desc>
<defs><marker id="b0502an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M56,234 H346" marker-end="url(#b0502an)"/>
<path class="ln" d="M56,234 V24" marker-end="url(#b0502an)"/>
<text class="s m" x="52" y="18">redness</text>
<text class="s m" x="56" y="252" text-anchor="middle">100</text>
<text class="s m" x="196" y="252" text-anchor="middle">150</text>
<text class="s m" x="336" y="252" text-anchor="middle">200</text>
<text class="s m" x="196" y="272" text-anchor="middle">weight (g)</text>
<text class="s m" x="50" y="238" text-anchor="end">0</text>
<text class="s m" x="50" y="138" text-anchor="end">5</text>
<text class="s m" x="50" y="38" text-anchor="end">10</text>
<line class="ln dash" x1="196" y1="94" x2="285.6" y2="74"/>
<text class="s" x="240.8" y="74" text-anchor="middle">32.0</text>
<line class="lo" x1="196" y1="94" x2="140" y2="114"/>
<text class="s ok" x="164" y="94" text-anchor="middle">20.0</text>
<line class="ln dash" x1="196" y1="94" x2="98" y2="194"/>
<text class="s" x="121" y="148" text-anchor="middle">35.4</text>
<circle class="fm" cx="285.6" cy="74" r="6"/>
<text class="s" x="295.6" y="64">A apple</text>
<circle class="fm" cx="140" cy="114" r="6"/>
<text class="s" x="130" y="104" text-anchor="end">B orange</text>
<circle class="fm" cx="98" cy="194" r="6"/>
<text class="s" x="108" y="214">C lemon</text>
<circle class="fa" cx="196" cy="94" r="7"/>
<text class="s ac" x="206" y="116">mystery</text>
<rect class="bxo" x="356" y="60" width="116" height="112" rx="5"/>
<text class="s m" x="414" y="103.2" text-anchor="middle">k = 1:</text>
<text class="s" x="414" y="119.2" text-anchor="middle">nearest is B</text>
<text class="ok" x="414" y="136.9" text-anchor="middle">→ orange</text>
</svg>
<figcaption>The mystery fruit is closest to orange B (20.0), so 1-NN predicts orange.</figcaption>
</figure>

Another common option: **Manhattan distance** (L1 distance), named for city-grid travel where you cannot cut through buildings. Add absolute difference on each axis instead of taking hypotenuse: `|a₁ − b₁| + |a₂ − b₂|`. For mystery fruit, Manhattan distances are 33 (apple), 21 (orange), 40 (lemon) — same ranking as Euclidean. Both are **Minkowski distance** cases: Euclidean uses p=2, Manhattan uses p=1. Sklearn exposes this with `p`. Euclidean is usual default. Manhattan can be more robust to extreme outliers because squaring amplifies them, while Manhattan treats them linearly.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="From the mystery fruit to lemon C the straight line is about 35.4 but the grid path is 35 plus 5 equals 40. A table shows both distances to A, B and C give the same ranking."><title>From the mystery fruit to lemon C the straight line is about 35.4 but the grid path is 35 plus 5 equals 40. A table shows both distances to A, B and C give the same ranking.</title><desc>Euclidean cuts across; Manhattan walks the grid. Different numbers, same nearest fruit.</desc>
<text class="s m" x="20" y="24">Mystery → lemon C, axes at true scale</text>
<line class="gr" x1="40" y1="50" x2="40" y2="80"/>
<line class="gr" x1="70" y1="50" x2="70" y2="80"/>
<line class="gr" x1="100" y1="50" x2="100" y2="80"/>
<line class="gr" x1="130" y1="50" x2="130" y2="80"/>
<line class="gr" x1="160" y1="50" x2="160" y2="80"/>
<line class="gr" x1="190" y1="50" x2="190" y2="80"/>
<line class="gr" x1="220" y1="50" x2="220" y2="80"/>
<line class="gr" x1="250" y1="50" x2="250" y2="80"/>
<line class="gr" x1="40" y1="50" x2="250" y2="50"/>
<line class="gr" x1="40" y1="80" x2="250" y2="80"/>
<circle class="fm" cx="40" cy="80" r="6"/>
<text class="s" x="30" y="85" text-anchor="end">C</text>
<circle class="fa" cx="250" cy="50" r="7"/>
<text class="s ac" x="262" y="55">mystery</text>
<path class="lw" d="M40,80 H250 V50"/>
<path class="la" d="M40,80 L250,50"/>
<text class="s wa" x="145" y="100" text-anchor="middle">Manhattan: 35 + 5 = 40</text>
<text class="s ac" x="131" y="42" text-anchor="middle">Euclidean: √1250 ≈ 35.4</text>
<text class="s m" x="70" y="136" text-anchor="middle">fruit</text>
<text class="s m" x="200" y="136" text-anchor="middle">Euclidean (p=2)</text>
<text class="s m" x="320" y="136" text-anchor="middle">Manhattan (p=1)</text>
<rect class="bx" x="20" y="146" width="380" height="26" rx="3"/>
<text class="s" x="70" y="164" text-anchor="middle">A apple</text>
<text class="s" x="200" y="164" text-anchor="middle">32.0</text>
<text class="s" x="320" y="164" text-anchor="middle">33</text>
<rect class="bxo" x="20" y="176" width="380" height="26" rx="3"/>
<text class="s" x="70" y="194" text-anchor="middle">B orange</text>
<text class="s" x="200" y="194" text-anchor="middle">20.0</text>
<text class="s" x="320" y="194" text-anchor="middle">21</text>
<rect class="bx" x="20" y="206" width="380" height="26" rx="3"/>
<text class="s" x="70" y="224" text-anchor="middle">C lemon</text>
<text class="s" x="200" y="224" text-anchor="middle">35.4</text>
<text class="s" x="320" y="224" text-anchor="middle">40</text>
<text class="s ok" x="406" y="194">← nearest</text>
<text class="s m" x="20" y="244">Both rank B first, then A, then C.</text>
</svg>
<figcaption>Euclidean cuts across; Manhattan walks the grid. Different numbers, same nearest fruit.</figcaption>
</figure>

### The Voronoi Map

With k=1, one geometric thing happens. Every training point "owns" region of feature space: every point in that region is closer to this training example than any other. On 2D plot, these territories form a **Voronoi diagram**. Decision boundary between two class regions is set of points equidistant from their training examples.

Voronoi diagram makes model visible. You can see prediction for every possible input in one picture. Drop mystery fruit into map. It lands in one territory. Territory label is prediction. Whole classifier, visible at once.

Catch: with k=1, boundaries are jagged. They snake around individual training points. If one apple was mislabeled "orange" during data collection, its Voronoi territory cuts small orange island inside apple region. Future points in that island get misclassified. Model memorized noise — high *variance*, high sensitivity to quirks of training set.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Points on a line: apples at 1, 2, 3 and 5, a mislabeled orange at 4, oranges at 7, 8, 9. With k equal 1 the mislabeled point makes an orange island from 3.5 to 4.5. With k equal 3 the island is gone and one boundary sits near 5."><title>Points on a line: apples at 1, 2, 3 and 5, a mislabeled orange at 4, oranges at 7, 8, 9. With k equal 1 the mislabeled point makes an orange island from 3.5 to 4.5. With k equal 3 the island is gone and one boundary sits near 5.</title><desc>With k = 1 one mislabeled point carves its own island; with k = 3 its neighbors outvote it and the map gets smoother.</desc>
<defs><marker id="b0502cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="fa" cx="30" cy="22" r="6"/>
<text class="s" x="42" y="26">apple</text>
<rect class="bxo" x="104" y="16" width="12" height="12" rx="1"/>
<text class="s" x="124" y="26">orange</text>
<text class="s wa" x="200" y="64" text-anchor="middle">mislabeled</text>
<path class="lw" d="M200,70 V84" marker-end="url(#b0502cw)"/>
<line class="ln" x1="40" y1="100" x2="440" y2="100"/>
<circle class="fa" cx="80" cy="100" r="6"/>
<circle class="fa" cx="120" cy="100" r="6"/>
<circle class="fa" cx="160" cy="100" r="6"/>
<circle class="fa" cx="240" cy="100" r="6"/>
<rect class="bxo" x="314" y="94" width="12" height="12" rx="1"/>
<rect class="bxo" x="354" y="94" width="12" height="12" rx="1"/>
<rect class="bxo" x="394" y="94" width="12" height="12" rx="1"/>
<rect class="bxo" x="194" y="94" width="12" height="12" rx="1"/>
<text class="s m" x="40" y="124" text-anchor="middle">0</text>
<text class="s m" x="240" y="124" text-anchor="middle">5</text>
<text class="s m" x="440" y="124" text-anchor="middle">10</text>
<text class="s ac" x="20" y="152">k = 1</text>
<rect class="bxa" x="40" y="158" width="140" height="22" rx="0"/>
<text class="s" x="110" y="174" text-anchor="middle">apple</text>
<rect class="bxw" x="180" y="158" width="40" height="22" rx="0"/>
<rect class="bxa" x="220" y="158" width="60" height="22" rx="0"/>
<rect class="bxo" x="280" y="158" width="160" height="22" rx="0"/>
<text class="s" x="360" y="174" text-anchor="middle">orange</text>
<text class="s wa" x="200" y="196" text-anchor="middle">island</text>
<text class="s ac" x="20" y="214">k = 3</text>
<rect class="bxa" x="40" y="220" width="200" height="22" rx="0"/>
<text class="s" x="140" y="236" text-anchor="middle">apple</text>
<rect class="bxo" x="240" y="220" width="200" height="22" rx="0"/>
<text class="s" x="340" y="236" text-anchor="middle">orange</text>
</svg>
<figcaption>With k = 1 one mislabeled point carves its own island; with k = 3 its neighbors outvote it and the map gets smoother.</figcaption>
</figure>

### Turning the k Dial

Increase k. Boundaries smooth out. Each prediction averages over larger neighborhood, so one mislabeled point matters less. Boundaries stop chasing single training examples and start tracing broader, saner territories.

Can overdo this. When k equals total training examples, every prediction polls every point, so answer is always dataset majority class. No local structure left. Maximum bias. Zero variance. Useless except for predicting most common class.

Neighborhood-poll analogy helps here. With k=1, you knock on one door and trust answer. With k=100, you survey big neighborhood. One-person poll varies a lot — neighbor may be outlier. Hundred-person survey is stable, but may miss that you stand on boundary between very different neighborhoods. Both extremes fail. Need enough neighbors to smooth noise without erasing signal.

Useful refinement: **weighted KNN**. Closer neighbors get more influence, weighted by inverse distance. Neighbor at distance 2 gets weight 0.5. Neighbor at distance 0.1 gets weight 10. Class with highest total weight wins, not class with most votes. This softens hard cutoff from majority vote and often improves accuracy on real data. In sklearn, set `weights='distance'`. For k: try 3, 5, 7, 11, 15; choose with cross-validation; use odd values for binary classification to avoid ties.

### Feature Scaling

Silent bug could wreck fruit classifier. Weight ranges about 100 to 250 grams. Redness ranges 0 to 10. Euclidean distance treats one-unit weight difference and one-unit redness difference as identical — but they are not. One gram is tiny. One point on ten-point redness scale is one-tenth of full range.

Actual numbers show it. Weight term contributed (32)² = 1024 to squared distance between mystery fruit and Fruit A. Redness term contributed (1)² = 1. Weight dominated by factor of thousand. Redness was functionally invisible. We did not build "nearest fruit" classifier. We built "nearest weight" classifier that accepts redness and ignores it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Drawn with the same unit on both axes, the fruit plot is a thin strip: weight spans about 70 grams, redness only 6 points. In the squared distance from mystery to apple A, weight gives 1024 and redness 1. After standardizing, weight gives about 1.24 and redness about 0.16."><title>Drawn with the same unit on both axes, the fruit plot is a thin strip: weight spans about 70 grams, redness only 6 points. In the squared distance from mystery to apple A, weight gives 1024 and redness 1. After standardizing, weight gives about 1.24 and redness about 0.16.</title><desc>Raw units let weight drown out redness; after standardizing, redness gets a real share of the distance.</desc>
<text class="s m" x="20" y="24">Raw units, same scale on both axes</text>
<line class="ln" x1="40" y1="80" x2="440" y2="80"/>
<line class="ln" x1="40" y1="80" x2="40" y2="40"/>
<circle class="fm" cx="368" cy="48" r="4"/>
<text class="s" x="368" y="40" text-anchor="middle">A</text>
<circle class="fm" cx="160" cy="56" r="4"/>
<text class="s" x="160" y="48" text-anchor="middle">B</text>
<circle class="fm" cx="100" cy="72" r="4"/>
<text class="s" x="100" y="64" text-anchor="middle">C</text>
<circle class="fa" cx="240" cy="52" r="5"/>
<text class="s ac" x="240" y="42" text-anchor="middle">mystery</text>
<text class="s m" x="440" y="98" text-anchor="end">weight 100 to 200 g</text>
<text class="s m" x="34" y="48" text-anchor="end">10</text>
<text class="h" x="20" y="132">Squared distance mystery → A</text>
<text class="s" x="20" y="162">raw</text>
<rect class="bxa" x="120" y="146" width="329.678" height="24" rx="0"/>
<rect class="bxo" x="449.678" y="146" width="0.321951" height="24" rx="0"/>
<text class="s" x="126" y="162">weight 1024</text>
<text class="s ok" x="446" y="190" text-anchor="end">redness 1 (0.1%)</text>
<text class="s" x="20" y="230">scaled</text>
<rect class="bxa" x="120" y="214" width="292.201" height="24" rx="0"/>
<rect class="bxo" x="412.201" y="214" width="37.799" height="24" rx="0"/>
<text class="s" x="126" y="230">weight 1.24</text>
<text class="s ok" x="446" y="258" text-anchor="end">redness 0.16 (11%)</text>
<text class="s m" x="20" y="292">Scaled = (x − mean) / std, fit on the 3 training fruits.</text>
</svg>
<figcaption>Raw units let weight drown out redness; after standardizing, redness gets a real share of the distance.</figcaption>
</figure>

Fix: **standardization**. Transform each feature to mean 0 and standard deviation 1 across training set. After scaling, one-unit shift in any feature means one standard deviation. Features contribute fairly to distance. Formula: `(value − mean) / std`, per feature. Not optional for distance-based methods. KNN, SVMs, PCA all need scaled features. Critical detail: fit scaler on training data only, then apply to test data. If you compute statistics on both sets, test information leaks into preprocessing. Sklearn's `Pipeline` handles this inside each cross-validation fold.

### The Curse of Empty Rooms

Neighborhood poll works because nearby neighbors are similar. As feature count grows, that assumption breaks hard. Name: **curse of dimensionality**.

Picture nearest-neighbor search in studio apartment. Everyone close. Move to ten-room mansion, same number of people, scattered randomly. Still manageable. Now mansion has thousand rooms. Mostly empty. Finding nearest neighbor means searching most of house. Worst part: "nearest" neighbor may be almost as far as most distant one. "Near" stops meaning much.

Math makes it concrete. Suppose you want neighborhood large enough to contain 10% of training data. In 1D, cover 10% of range. In 2D, each axis must cover `0.10^(1/2) ≈ 32%`. In 10D, each axis must cover `0.10^(1/10) ≈ 79%`. By ten features, "local" neighborhood spans most of feature space. Locality assumption behind KNN mostly dissolves. In practice, KNN starts struggling around 20 features and is usually hopeless past 50 unless you apply dimensionality reduction — PCA, UMAP, feature selection — first.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Edge length a cube needs to hold 10 percent of uniform data: 10 percent in 1D, 32 percent in 2D, 79 percent in 10D. Inset: in 2D a square with side 32 percent holds 10 percent of the area."><title>Edge length a cube needs to hold 10 percent of uniform data: 10 percent in 1D, 32 percent in 2D, 79 percent in 10D. Inset: in 2D a square with side 32 percent holds 10 percent of the area.</title><desc>To catch 10% of the data, a neighborhood must span 32% of each axis in 2D and 79% in 10D: nothing is local anymore.</desc>
<defs><marker id="b0502en" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M54,224 H334" marker-end="url(#b0502en)"/>
<path class="ln" d="M54,224 V24" marker-end="url(#b0502en)"/>
<text class="s m" x="50" y="18">edge per axis</text>
<path class="la" d="M54,205 L56.7,196.6 L59.4,188.2 L62.1,180.2 L64.8,172.6 L67.5,165.7 L70.2,159.2 L72.9,153.3 L75.6,147.8 L78.3,142.8 L81,138.1 L83.7,133.8 L86.4,129.8 L89.1,126.1 L91.8,122.7 L94.5,119.5 L97.2,116.5 L99.9,113.8 L102.6,111.1 L105.3,108.7 L108,106.4 L110.7,104.2 L113.4,102.2 L116.1,100.3 L118.8,98.4 L121.5,96.7 L124.2,95.1 L126.9,93.5 L129.6,92 L132.3,90.6 L135,89.3 L137.7,88 L140.4,86.8 L143.1,85.6 L145.8,84.5 L148.5,83.4 L151.2,82.4 L153.9,81.4 L156.6,80.4 L159.3,79.5 L162,78.6 L164.7,77.8 L167.4,77 L170.1,76.2 L172.8,75.4 L175.5,74.7 L178.2,74 L180.9,73.3 L183.6,72.7 L186.3,72 L189,71.4 L191.7,70.8 L194.4,70.2 L197.1,69.7 L199.8,69.1 L202.5,68.6 L205.2,68.1 L207.9,67.6 L210.6,67.1 L213.3,66.7 L216,66.2 L218.7,65.8 L221.4,65.3 L224.1,64.9 L226.8,64.5 L229.5,64.1 L232.2,63.7 L234.9,63.3 L237.6,63 L240.3,62.6 L243,62.3 L245.7,61.9 L248.4,61.6 L251.1,61.3 L253.8,60.9 L256.5,60.6 L259.2,60.3 L261.9,60 L264.6,59.7 L267.3,59.5 L270,59.2 L272.7,58.9 L275.4,58.6 L278.1,58.4 L280.8,58.1 L283.5,57.9 L286.2,57.6 L288.9,57.4 L291.6,57.2 L294.3,56.9 L297,56.7 L299.7,56.5 L302.4,56.3 L305.1,56 L307.8,55.8 L310.5,55.6 L313.2,55.4 L315.9,55.2 L318.6,55 L321.3,54.8 L324,54.7"/>
<circle class="fo" cx="54" cy="205" r="4"/>
<text class="s ok" x="62" y="221">10%</text>
<circle class="fo" cx="68.2" cy="163.9" r="4"/>
<text class="s ok" x="76.2" y="179.9">32%</text>
<circle class="fo" cx="181.9" cy="73.1" r="4"/>
<text class="s ok" x="189.9" y="89.1">79%</text>
<text class="s m" x="54" y="242" text-anchor="middle">1</text>
<text class="s m" x="181.9" y="242" text-anchor="middle">10</text>
<text class="s m" x="324" y="242" text-anchor="middle">20</text>
<text class="s m" x="189" y="262" text-anchor="middle">number of features d</text>
<text class="s m" x="50" y="38" text-anchor="end">1</text>
<text class="s m" x="50" y="228" text-anchor="end">0</text>
<line class="gr dash" x1="54" y1="34" x2="324" y2="34"/>
<rect class="bx" x="356" y="60" width="110" height="110" rx="0"/>
<rect class="bxa" x="356" y="134.8" width="35.2" height="35.2" rx="0"/>
<text class="s m" x="411" y="48" text-anchor="middle">2D</text>
<text class="s" x="411" y="192" text-anchor="middle">side 32%</text>
<text class="s m" x="411" y="208" text-anchor="middle">holds 10% of area</text>
</svg>
<figcaption>To catch 10% of the data, a neighborhood must span 32% of each axis in 2D and 79% in 10D: nothing is local anymore.</figcaption>
</figure>

### Making It Fast

Every KNN prediction scans every training point to find *k* nearest ones. Cost: O(n × d) per prediction — *n* training examples, each with *d* features. Hundred training examples? Fine. Million? Every query needs million distance calculations.

Three speedup paths. **Brute force**: compute all distances, sort, return top k. Fine for small datasets or when d is large enough that spatial indexing gives little help. **KD-trees**: partition feature space recursively with axis-aligned splits — binary search for neighbors. Average query time drops to O(d log n), but degrades toward brute force in high dimensions because bounding boxes stop pruning enough branches above roughly 20 features. **Ball trees**: use hyperspheres instead of hyperrectangles, handle moderate dimensionality somewhat better, support non-Euclidean distance metrics. At very large scale, **approximate nearest neighbor** libraries like FAISS and HNSW trade small, tunable accuracy loss for huge speedups. Sklearn chooses among brute/KD/ball automatically with `algorithm='auto'`. For most learning-phase datasets, default is fine.

### Code: KNN with Scaling

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import numpy as np

# Three fruits: [weight_g, redness_0_to_10]
X_train = np.array([[182, 8], [130, 6], [115, 2]])
y_train = ['apple', 'orange', 'lemon']

pipe = Pipeline([
    ('scaler', StandardScaler()),               # mandatory for KNN
    ('knn', KNeighborsClassifier(
        n_neighbors=1,
        weights='distance'))                    # closer neighbors count more
])

pipe.fit(X_train, y_train)

mystery = np.array([[150, 7]])
print(pipe.predict(mystery))                    # ['orange']
```

The `Pipeline` fits scaler on training data only. No peeking at whatever later goes into `predict`. On larger dataset, change `n_neighbors` and re-run to watch bias-variance tradeoff in accuracy. Compare `weights='distance'` and `weights='uniform'` on noisy data to see when distance weighting helps.

## Counting Evidence Instead

Why KNN fails on text. One email might have 50,000 features — one per vocabulary word, with value equal to count. Nearest-neighbor search in 50,000-dimensional space fails. Curse of dimensionality eats it. Documents end up roughly equally distant. Neighborhood poll returns noise.

Need different idea. Stop asking "which training examples look most like this one?" Start asking "given what we observe here, which class is most probable?" That shift — similarity to probability — leads to Naive Bayes.

### Bayes' Theorem from Scratch

Bayes' theorem tells you how to update belief from evidence. Version that matters for classification:

```text
P(class | features) ∝ P(features | class) × P(class)
```

Read it aloud. Probability that example belongs to class, given observed features, is proportional to likelihood of those features if example really were that class, times how common that class is to begin with. Symbol ∝ means "proportional to." We drop denominator P(features) because it is identical for every class. It cannot change winner.

Walk through fruit example. Suppose market training data contains 40% apples, 35% oranges, 25% lemons. These are **priors**: P(apple) = 0.40, P(orange) = 0.35, P(lemon) = 0.25. Before any measurements, lean apple.

Now mystery fruit arrives: weight 150 g, redness 7. Need P(features | class) — likelihood of these measurements under each class. For continuous features, model with Gaussian bell curve. For each class, track mean and standard deviation of weight and redness across training examples. Suppose training apples average 180 g with standard deviation 15 g, and redness averages 8.0 with standard deviation 1.0. Weight 150 g sits two standard deviations below apple mean — low Gaussian density. Redness 7 sits one standard deviation below — moderate density. Multiply those per-feature likelihoods to get P(features | apple), then multiply by prior 0.40. Repeat for orange and lemon. Largest product wins. That is Gaussian Naive Bayes.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two bell curves for apples. Weight: mean 180, std 15; 150 grams is 2 std below, low density. Redness: mean 8, std 1; 7 is 1 std below, moderate density. Apple score multiplies both densities and the prior 0.40."><title>Two bell curves for apples. Weight: mean 180, std 15; 150 grams is 2 std below, low density. Redness: mean 8, std 1; 7 is 1 std below, moderate density. Apple score multiplies both densities and the prior 0.40.</title><desc>Gaussian NB reads one density per feature from each class bell curve, then multiplies them with the class prior.</desc>
<text class="s" x="123" y="24" text-anchor="middle">apple weight (g)</text>
<line class="ln" x1="30" y1="160" x2="216" y2="160"/>
<path class="la" d="M30,160 L32.3,159.9 L34.6,159.9 L37,159.9 L39.3,159.8 L41.6,159.8 L44,159.7 L46.3,159.6 L48.6,159.4 L50.9,159.2 L53.2,158.9 L55.6,158.5 L57.9,158 L60.2,157.3 L62.5,156.5 L64.9,155.5 L67.2,154.3 L69.5,152.8 L71.8,150.9 L74.2,148.8 L76.5,146.2 L78.8,143.2 L81.2,139.8 L83.5,136 L85.8,131.7 L88.1,126.9 L90.5,121.8 L92.8,116.2 L95.1,110.4 L97.4,104.4 L99.8,98.2 L102.1,92.1 L104.4,86 L106.7,80.3 L109,74.9 L111.4,70.1 L113.7,66 L116,62.6 L118.3,60.2 L120.7,58.7 L123,58.1 L125.3,58.7 L127.7,60.2 L130,62.6 L132.3,66 L134.6,70.1 L136.9,74.9 L139.3,80.3 L141.6,86 L143.9,92.1 L146.2,98.2 L148.6,104.4 L150.9,110.4 L153.2,116.2 L155.6,121.8 L157.9,126.9 L160.2,131.7 L162.5,136 L164.8,139.8 L167.2,143.2 L169.5,146.2 L171.8,148.8 L174.2,150.9 L176.5,152.8 L178.8,154.3 L181.1,155.5 L183.4,156.5 L185.8,157.3 L188.1,158 L190.4,158.5 L192.8,158.9 L195.1,159.2 L197.4,159.4 L199.7,159.6 L202.1,159.7 L204.4,159.8 L206.7,159.8 L209,159.9 L211.3,159.9 L213.7,159.9 L216,160"/>
<line class="gr dash" x1="123" y1="160" x2="123" y2="58.1"/>
<line class="lw" x1="76.5" y1="160" x2="76.5" y2="146.2"/>
<circle class="fw" cx="76.5" cy="146.2" r="4"/>
<text class="s m" x="123" y="178" text-anchor="middle">mean 180</text>
<text class="s wa" x="76.5" y="196" text-anchor="middle">150 g</text>
<text class="s wa" x="70.5" y="136.2" text-anchor="end">−2σ: low</text>
<text class="s" x="357" y="24" text-anchor="middle">apple redness</text>
<line class="ln" x1="264" y1="160" x2="450" y2="160"/>
<path class="la" d="M264,160 L266.3,159.9 L268.6,159.9 L271,159.9 L273.3,159.8 L275.6,159.8 L277.9,159.7 L280.3,159.6 L282.6,159.4 L284.9,159.2 L287.2,158.9 L289.6,158.5 L291.9,158 L294.2,157.3 L296.6,156.5 L298.9,155.5 L301.2,154.3 L303.5,152.8 L305.9,150.9 L308.2,148.8 L310.5,146.2 L312.8,143.2 L315.1,139.8 L317.5,136 L319.8,131.7 L322.1,126.9 L324.4,121.8 L326.8,116.2 L329.1,110.4 L331.4,104.4 L333.8,98.2 L336.1,92.1 L338.4,86 L340.7,80.3 L343.1,74.9 L345.4,70.1 L347.7,66 L350,62.6 L352.4,60.2 L354.7,58.7 L357,58.1 L359.3,58.7 L361.6,60.2 L364,62.6 L366.3,66 L368.6,70.1 L370.9,74.9 L373.3,80.3 L375.6,86 L377.9,92.1 L380.2,98.2 L382.6,104.4 L384.9,110.4 L387.2,116.2 L389.6,121.8 L391.9,126.9 L394.2,131.7 L396.5,136 L398.9,139.8 L401.2,143.2 L403.5,146.2 L405.8,148.8 L408.1,150.9 L410.5,152.8 L412.8,154.3 L415.1,155.5 L417.4,156.5 L419.8,157.3 L422.1,158 L424.4,158.5 L426.8,158.9 L429.1,159.2 L431.4,159.4 L433.7,159.6 L436.1,159.7 L438.4,159.8 L440.7,159.8 L443,159.9 L445.4,159.9 L447.7,159.9 L450,160"/>
<line class="gr dash" x1="357" y1="160" x2="357" y2="58.1"/>
<line class="lw" x1="333.8" y1="160" x2="333.8" y2="98.2"/>
<circle class="fw" cx="333.8" cy="98.2" r="4"/>
<text class="s m" x="357" y="178" text-anchor="middle">mean 8</text>
<text class="s wa" x="333.8" y="196" text-anchor="middle">7</text>
<text class="s wa" x="327.8" y="88.2" text-anchor="end">−1σ: medium</text>
<rect class="bxa" x="30" y="214" width="420" height="34" rx="5"/>
<text class="s" x="240" y="235.2" text-anchor="middle">score(apple) = P(150 | apple) × P(7 | apple) × 0.40</text>
<text class="s m" x="240" y="272" text-anchor="middle">Same for orange (prior 0.35) and lemon (0.25).</text>
<text class="s m" x="240" y="290" text-anchor="middle">Largest score wins.</text>
</svg>
<figcaption>Gaussian NB reads one density per feature from each class bell curve, then multiplies them with the class prior.</figcaption>
</figure>

Full per-feature probability math for continuous features is tedious. Concept matters more. Multiply per-feature likelihoods by class prior. Pick winner. Code handles arithmetic.

### The Naive Trick

Step where we multiplied per-feature likelihoods — P(weight | apple) × P(redness | apple) — is independence assumption. We treated weight and redness as if weight tells us nothing about redness once we know fruit is apple. That is "naive" part. Almost certainly false. Heavier apples may be redder. Features are correlated. Classifier often works anyway.

Reason is subtle. For classification, probability values do not need to be correct. *Ranking* needs to be correct. If true class gets higher score than others, we win — even if score is wildly overconfident. When each feature leans in right direction, multiplying those leans still points right way, even if magnitude is wrong.

Intuition still not perfect here. Best mental model: each feature is witness in courtroom. Witness A says weight suggests apple. Witness B says color suggests apple. We multiply testimony. Witnesses are not truly independent — they talked in hallway, stories share source. But if both lean apple, combined testimony still points apple. Verdict can be right even when stated confidence is inflated.

This also explains Naive Bayes' famously miscalibrated probabilities. Winning class often gets 0.9999 because model multiplied many moderate likelihoods, each slightly favoring that class. Do not treat these numbers as true confidence. Use them for ranking and top-class selection. High-level story explains part of why this works; exact reason it works so well on real data is still not fully settled.

### Three Flavors

GaussianNB, MultinomialNB, and BernoulliNB differ in one thing: probability model for each feature. Match model to data type, results are good. Mismatch it, model runs but answers get weird.

| **Variant** | **Assumes features are…** | **Best for** |
|---|---|---|
| **GaussianNB** | Continuous, approximately normal | Real-valued tabular data — temperatures, heights, scores |
| **MultinomialNB** | Non-negative integer counts | Text (word counts), document classification |
| **BernoulliNB** | Binary presence/absence | Short text, binary feature vectors |
| **ComplementNB** | Non-negative counts (same as Multinomial) | Imbalanced text datasets |

**GaussianNB** estimates mean and variance per feature per class, then evaluates Gaussian density at observed value. No hyperparameters to tune. Often good enough even when features are not perfectly Gaussian. Fruit example above used this variant.

**MultinomialNB** models each class as distribution over feature counts. Classic text classifier: each feature is word, each value is count. Model learns which words appear often in which classes — "free," "offer," and "congratulations" cluster in spam; "meeting," "attached," and "quarterly" cluster in work email. Multiply enough word-frequency likelihoods, correct class wins. **ComplementNB** is variant that learns what is *un*characteristic of each class instead of characteristic. It often beats standard MultinomialNB on imbalanced datasets where one class dominates.

**BernoulliNB** cares only whether feature is present or absent, throwing away frequency. For text: "did this word appear at all?" not "how many times?" Key difference from MultinomialNB: Bernoulli explicitly penalizes absence of features common in class. If "money" appears in 80% of spam emails, non-spam email missing "money" gets likelihood boost under BernoulliNB. MultinomialNB ignores absent words. For short documents where presence matters more than frequency, BernoulliNB often wins.

### The Zero-Probability Catastrophe

Failure mode can silently destroy Naive Bayes model. Suppose spam filter training data contains no legitimate (ham) emails with word "blockchain." So P("blockchain" | ham) = 0. Then legitimate email about cryptocurrency investment arrives and contains "blockchain." Ham-class product becomes zero — zero times anything is zero — no matter what every other word says. One unseen word poisons whole classification.

Fix: **Laplace smoothing** (add-one smoothing), controlled by `alpha`. Instead of raw counts, add `alpha` to every word count before computing probabilities:

```text
P(word | class) = (count(word, class) + α) / (total_words_in_class + α × |vocabulary|)
```

With α = 1, every vocabulary word gets count at least 1 in every class, even if it never appeared in training. Denominator adjusts to keep probabilities normalized. Larger α smooths more aggressively, pushing word probabilities toward uniform and trusting training data less. Smaller α stays closer to raw counts. Default α = 1 works in almost every case. Sometimes slight cross-validation tuning helps on unusual datasets.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Without smoothing, one word never seen with ham has probability 0 and makes the whole ham product 0. With alpha equal 1, its count becomes 0 plus 1 and the product stays small but above 0."><title>Without smoothing, one word never seen with ham has probability 0 and makes the whole ham product 0. With alpha equal 1, its count becomes 0 plus 1 and the product stays small but above 0.</title><desc>One zero factor wipes out the whole product; adding α to every count keeps every factor above zero.</desc>
<defs><marker id="b0502hn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="20" y="26">No smoothing</text>
<rect class="bx" x="20" y="36" width="92" height="44" rx="5"/>
<text class="s" x="66" y="54.2" text-anchor="middle">P(w₁|ham)</text>
<text class="s m" x="66" y="70.2" text-anchor="middle">&gt; 0</text>
<text x="122" y="63" text-anchor="middle">×</text>
<rect class="bx" x="132" y="36" width="92" height="44" rx="5"/>
<text class="s" x="178" y="54.2" text-anchor="middle">P(w₂|ham)</text>
<text class="s m" x="178" y="70.2" text-anchor="middle">&gt; 0</text>
<text class="s" x="236" y="63" text-anchor="middle">×…×</text>
<rect class="bxw" x="256" y="36" width="110" height="44" rx="5"/>
<text class="s" x="311" y="54.2" text-anchor="middle">P(blockchain</text>
<text class="s" x="311" y="70.2" text-anchor="middle">| ham) = 0</text>
<path class="ln" d="M366,58 H382" marker-end="url(#b0502hn)"/>
<rect class="bxw" x="386" y="36" width="84" height="44" rx="5"/>
<text class="s" x="428" y="54.2" text-anchor="middle">ham</text>
<text class="s" x="428" y="70.2" text-anchor="middle">score = 0</text>
<text class="s ac" x="20" y="118">Laplace, α = 1</text>
<rect class="bx" x="20" y="128" width="92" height="44" rx="5"/>
<text class="s" x="66" y="146.2" text-anchor="middle">P(w₁|ham)</text>
<text class="s m" x="66" y="162.2" text-anchor="middle">&gt; 0</text>
<text x="122" y="155" text-anchor="middle">×</text>
<rect class="bx" x="132" y="128" width="92" height="44" rx="5"/>
<text class="s" x="178" y="146.2" text-anchor="middle">P(w₂|ham)</text>
<text class="s m" x="178" y="162.2" text-anchor="middle">&gt; 0</text>
<text class="s" x="236" y="155" text-anchor="middle">×…×</text>
<rect class="bxo" x="256" y="128" width="110" height="44" rx="5"/>
<text class="s" x="311" y="146.2" text-anchor="middle">P(blockchain</text>
<text class="s" x="311" y="162.2" text-anchor="middle">| ham) &gt; 0</text>
<path class="ln" d="M366,150 H382" marker-end="url(#b0502hn)"/>
<rect class="bxo" x="386" y="128" width="84" height="44" rx="5"/>
<text class="s" x="428" y="146.2" text-anchor="middle">ham</text>
<text class="s" x="428" y="162.2" text-anchor="middle">small &gt; 0</text>
<text class="s" x="20" y="200">blockchain: (0 + 1) / (words in ham + |V|)</text>
<text class="s m" x="20" y="220">Other words still decide the verdict.</text>
</svg>
<figcaption>One zero factor wipes out the whole product; adding α to every count keeps every factor above zero.</figcaption>
</figure>

### Surviving the Numbers

One more practical pitfall. Multiply 50,000 probabilities — one per vocabulary word — and each might be around 0.0002. Product gets so close to zero that floating-point arithmetic rounds it to exactly 0.0. This is **numerical underflow**. Classifier breaks.

Fix surprised me first time too. Work in **log space**. Instead of multiplying probabilities, take logarithm of each and sum them:

```text
log P(class | features) ∝ log P(class) + Σᵢ log P(xᵢ | class)
```

Because logarithm is monotonically increasing, class with highest sum of log-probabilities is exactly class that would have highest product of probabilities. Ranking stays same. Numbers stay representable — `log(0.0002) ≈ −8.5`. Sum fifty thousand numbers near −8.5 and you get about −425,000, still ordinary floating-point value. Sklearn handles this internally, so you do not write it yourself. But knowing this explains why `predict_proba()` still returns sensible numbers when raw products would underflow to zero.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Multiplying 50,000 probabilities of about 0.0002 gives about 10 to the minus 184,949, far below the smallest float64, so it rounds to 0.0. Adding their logs, each about minus 8.5, gives about minus 425,000, an ordinary number."><title>Multiplying 50,000 probabilities of about 0.0002 gives about 10 to the minus 184,949, far below the smallest float64, so it rounds to 0.0. Adding their logs, each about minus 8.5, gives about minus 425,000, an ordinary number.</title><desc>Multiplying 50,000 small probabilities underflows to 0.0; adding their logs gives an ordinary number with the same ranking.</desc>
<defs><marker id="b0502in" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0502io" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0502iw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Multiply</text>
<rect class="bx" x="20" y="36" width="196" height="44" rx="5"/>
<text class="s" x="118" y="54.2" text-anchor="middle">0.0002 × 0.0002 × …</text>
<text class="s m" x="118" y="70.2" text-anchor="middle">50,000 factors</text>
<path class="ln" d="M216,58 H236" marker-end="url(#b0502in)"/>
<rect class="bx" x="240" y="36" width="120" height="44" rx="5"/>
<text class="s m" x="300" y="54.2" text-anchor="middle">true value</text>
<text class="s" x="300" y="70.2" text-anchor="middle">≈ 10^−184,949</text>
<path class="lw" d="M360,58 H376" marker-end="url(#b0502iw)"/>
<rect class="bxw" x="380" y="36" width="90" height="44" rx="5"/>
<text class="s" x="425" y="54.2" text-anchor="middle">float64:</text>
<text class="s wa" x="425" y="70.2" text-anchor="middle">0.0</text>
<text class="s wa" x="20" y="102">Smallest float64 ≈ 5 × 10^−324, so it underflows.</text>
<line class="gr" x1="20" y1="120" x2="470" y2="120"/>
<text class="h" x="20" y="146">Add logs</text>
<rect class="bxa" x="20" y="158" width="196" height="44" rx="5"/>
<text class="s" x="118" y="176.2" text-anchor="middle">(−8.5) + (−8.5) + …</text>
<text class="s m" x="118" y="192.2" text-anchor="middle">log(0.0002) ≈ −8.5</text>
<path class="lo" d="M216,180 H376" marker-end="url(#b0502io)"/>
<rect class="bxo" x="380" y="158" width="90" height="44" rx="5"/>
<text class="s" x="425" y="176.2" text-anchor="middle">≈ −425,000</text>
<text class="s ok" x="425" y="192.2" text-anchor="middle">fine</text>
<text class="s m" x="20" y="222">log is increasing, so the class order stays the same.</text>
</svg>
<figcaption>Multiplying 50,000 small probabilities underflows to 0.0; adding their logs gives an ordinary number with the same ranking.</figcaption>
</figure>

### Text Classification: The Killer App

Combine MultinomialNB with TF-IDF vectorization and you get one of most cost-effective classifiers ever built. **TF-IDF** — term frequency–inverse document frequency — turns document into vector where each dimension is word, weighted by how often it appears in this document relative to how often it appears across all documents. Common words like "the" and "is" get low weights. Distinctive, domain-specific words get high weights.

Courtroom analogy returns here. Each word is witness. TF-IDF decides how much credibility each witness gets: witness at every trial (common word) gets less weight than witness distinctive to this case (rare word strongly signaling class). Multiply adjusted testimonies. Pick verdict.

This combination is classic spam filter. Strong baseline for sentiment analysis, topic labeling, language detection, and document routing. On small text datasets — hundreds to few thousand documents — it often matches or beats neural networks and gradient-boosted trees. Not because it is smarter. Because with limited data, simpler model generalizes better. Practical rule: start every text classification project with TF-IDF plus MultinomialNB. If it gives 88% accuracy in five minutes, you now have baseline telling you exactly how much gain a more complex model must deliver to justify training and deployment cost.

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import accuracy_score

# Two categories to keep the example focused
cats = ['rec.sport.hockey', 'sci.space']
train = fetch_20newsgroups(subset='train', categories=cats)
test  = fetch_20newsgroups(subset='test',  categories=cats)

pipe = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.5)),
    ('nb',    MultinomialNB(alpha=1.0))     # alpha=1.0 is Laplace smoothing
])

pipe.fit(train.data, train.target)
preds = pipe.predict(test.data)
print(f"Accuracy: {accuracy_score(test.target, preds):.3f}")
# Accuracy: ~0.970 — two categories, under one second of training
```

Roughly 1,200 training documents. Tens of thousands of features. Classified in under a second. Model itself is a few kilobytes. Fine-tuned transformer will not match that training time.

## When Simple Wins

KNN and Naive Bayes both beat more complex models in specific, predictable settings. Knowing those settings is part of good practice.

KNN wins when dataset is small and feature space is low-dimensional — under a few thousand examples and under twenty features is good rule of thumb. It wins when you need locally interpretable predictions: "this loan application resembles these five applications that defaulted" is story people understand. It wins as quick baseline with almost no distributional assumptions. It also wins when true decision boundaries are irregular in ways parametric models would not assume.

Naive Bayes wins on text — reliably, repeatedly, cheaply. It wins on high-dimensional sparse data. It wins on tiny datasets where complex models overfit, because estimating mean and variance per feature per class needs very few points. It wins when training time is tight — one pass through data is enough. It wins on streaming data where model must update one example at a time; Naive Bayes updates are trivially incremental. It wins when production model must be kilobytes, not gigabytes.

Both algorithms win as *baselines*. Before any complex model on new problem, train KNN and Naive Bayes first. They set floor. If complex model does not beat them clearly, extra complexity, training time, and deployment cost are not worth it. Teams skip this, then spend weeks tuning neural network to match properly set up Naive Bayes in twenty seconds. Do not be those teams.

## Recall
1. In the fruit example, why did redness have almost no effect on distance, and what is the fix?
2. What happens to k-NN decision boundaries when k = 1 and when k equals the number of training examples?
3. Why can Naive Bayes classify well even though its independence assumption is false?
4. What problem does Laplace smoothing solve?
5. Why does Naive Bayes work in log space?

<details><summary>Answers</summary>

1. Weight contributed (32)² = 1024 to the squared distance and redness contributed (1)² = 1, so weight dominated by a factor of a thousand. Fix: standardize each feature to mean 0 and standard deviation 1, fitting the scaler on training data only (for example inside a sklearn `Pipeline`).
2. With k = 1 the boundaries are jagged Voronoi territories that memorize noise (high variance). With k = all points, every prediction is the majority class (maximum bias, zero variance).
3. Classification only needs the correct ranking, not correct probability values. If each feature leans toward the right class, multiplying the leans still points the right way, even if the confidence is inflated.
4. A word never seen with a class gives P(word | class) = 0, which makes the whole product zero no matter what other words say. Adding α to every count gives every word a nonzero probability.
5. Multiplying thousands of small probabilities underflows to 0.0. Summing logs keeps the numbers representable, and because log is monotonic, the ranking stays the same.

</details>

## Related on BackpropBytes
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)
- [109 — Broadcasting in practice: pairwise distances, batch norm](../topics/109-broadcasting-in-practice-pairwise-distances-batch-norm.html)
- [050 — The Log-Sum-Exp Trick](../topics/050-the-log-sum-exp-trick.html)
- [060 — Sparse Matrices — When Your Data is Mostly Nothing](../topics/060-sparse-matrices-when-your-data-is-mostly-nothing.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
