# Nice to Know

*Interesting but not essential — awareness level*

## Idea
A tour of side topics that keep showing up in interviews, old codebases and meetings: association rules, topic models, NMF, density estimation, clustering at scale, soft and deep clustering, semi-supervised learning, and common traps.

## Picture
```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Nice to Know; Association rules support, confidence, lift; Topic modeling LDA vs BERTopic; NMF additive parts; KDE bumps and bandwidth; Spectral graph cut, Fiedler ...
  A["Nice to Know"] --> B["Association rules<br/>support, confidence, lift"]
  A --> C["Topic modeling<br/>LDA vs BERTopic"]
  A --> D["NMF<br/>additive parts"]
  A --> E["KDE<br/>bumps and bandwidth"]
  A --> F["Spectral<br/>graph cut, Fiedler vector"]
  A --> G["At scale<br/>BIRCH, CURE, Mini-Batch"]
  A --> H["Fuzzy C-Means and<br/>deep clustering"]
  A --> I["Semi-supervised<br/>self-training, label propagation"]
  A --> J["Interview gotchas"]
```

These topics sit in awkward middle ground: not core enough for daily workflows, persistent enough to keep showing up in interviews, legacy codebases, product meetings where someone says "lift" and room nods. Ten minutes of real understanding beats ten hours of skimming. Goal: enough depth that when these appear, you don't flinch.

## Association Rules — The "Beer and Diapers" Story

Question sounds trivial, turns useful: which items show up together in shopping carts? Imagine grocery store with million transaction receipts. Each receipt lists items someone bought. Goal: discover patterns by letting data speak, not human stare at receipts.

Classic finding, maybe apocryphal: diapers and beer often get purchased together. Story: young fathers sent on diaper run grab beer on way out. True or not, point stays: look for surprising co-occurrences that reflect real human behavior.

Need three numbers to measure co-occurrences. Relationship between them matters more than any single one.

**Support** answers: how common is combination? If diapers and beer appear together in 5% of transactions, support = 0.05. It tells you whether pattern is frequent enough to matter.

**Confidence** answers: if someone bought diapers, how likely they also bought beer? This is conditional probability — P(beer | diapers). Confidence 0.7 means 70% of diaper-buyers also bought beer. Sounds strong. Trap waits.

First time, this tripped me. Suppose beer already gets purchased by 65% of shoppers. Then 70% confidence barely matters — it barely beats base rate. Here **lift** enters. Lift = confidence / P(beer), base rate of consequent. If lift = 1, items are independent — knowing diapers tells you nothing about beer. Lift > 1 means genuine association. In this example, lift = 0.7 / 0.65 ≈ 1.08 — barely above random. Not dramatic finding.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Bars on a 0 to 1 scale: support of diapers and beer together is 0.05, confidence P of beer given diapers is 0.70, and the base rate P of beer is 0.65. Lift is 0.70 over 0.65, about 1.08, barely above 1."><title>Bars on a 0 to 1 scale: support of diapers and beer together is 0.05, confidence P of beer given diapers is 0.70, and the base rate P of beer is 0.65. Lift is 0.70 over 0.65, about 1.08, barely above 1.</title><desc>Confidence 0.70 looks strong, but beer is already in 65% of carts, so lift is only about 1.08.</desc>
<text class="h" x="20" y="24">Rule: diapers → beer</text>
<text class="s" x="20" y="61">support</text>
<rect class="bx" x="150" y="46" width="300" height="20"/>
<rect class="bxa" x="150" y="46" width="15" height="20"/>
<text class="s" x="171" y="61">0.05</text>
<text class="s" x="20" y="101">confidence</text>
<rect class="bx" x="150" y="86" width="300" height="20"/>
<rect class="bxa" x="150" y="86" width="210" height="20"/>
<text class="s" x="366" y="101">0.70</text>
<text class="s" x="20" y="141">P(beer)</text>
<rect class="bx" x="150" y="126" width="300" height="20"/>
<rect class="bxw" x="150" y="126" width="195" height="20"/>
<text class="s" x="351" y="141">0.65</text>
<line class="lw dash" x1="345" y1="40" x2="345" y2="152"/>
<text class="s m" x="150" y="172" text-anchor="middle">0</text>
<text class="s m" x="450" y="172" text-anchor="middle">1</text>
<text class="s" x="20" y="206">lift = confidence / P(beer)</text>
<text class="s" x="20" y="228">= 0.70 / 0.65 ≈ 1.08</text>
<text class="s m" x="20" y="260">lift = 1: independent</text>
<text class="s ok" x="20" y="280">lift &gt; 1: real association</text>
<text class="s wa" x="190" y="228">barely above 1</text>
</svg>
<figcaption>Confidence 0.70 looks strong, but beer is already in 65% of carts, so lift is only about 1.08.</figcaption>
</figure>

Confidence vs lift is common interview gotcha here. Interviewers love high-confidence rule questions. Strong answer checks lift.

Two algorithms drive rule mining. **Apriori** works bottom-up: start with single items, count frequent pairs, then triples, pruning each level. If item pair is not frequent, no superset will be either — Apriori property. This keeps search tractable. Downside: multiple passes over full transaction database. Scale hurts.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Itemset lattice for items A, B, C and D. Level 1 has 4 single items, level 2 has 6 pairs, level 3 has 4 triples. The pair C D is not frequent, so the triples A C D and B C D that contain it are pruned and never counted."><title>Itemset lattice for items A, B, C and D. Level 1 has 4 single items, level 2 has 6 pairs, level 3 has 4 triples. The pair C D is not frequent, so the triples A C D and B C D that contain it are pruned and never counted.</title><desc>If a pair is rare, every bigger set holding it is rare too, so Apriori never counts those sets.</desc>
<text class="h" x="20" y="24">Apriori: count level by level</text>
<line class="gr" x1="90" y1="76" x2="45" y2="134"/>
<line class="gr" x1="190" y1="76" x2="45" y2="134"/>
<line class="gr" x1="90" y1="76" x2="123" y2="134"/>
<line class="gr" x1="290" y1="76" x2="123" y2="134"/>
<line class="gr" x1="90" y1="76" x2="201" y2="134"/>
<line class="gr" x1="390" y1="76" x2="201" y2="134"/>
<line class="gr" x1="190" y1="76" x2="279" y2="134"/>
<line class="gr" x1="290" y1="76" x2="279" y2="134"/>
<line class="gr" x1="190" y1="76" x2="357" y2="134"/>
<line class="gr" x1="390" y1="76" x2="357" y2="134"/>
<line class="gr" x1="290" y1="76" x2="435" y2="134"/>
<line class="gr" x1="390" y1="76" x2="435" y2="134"/>
<line class="gr" x1="45" y1="166" x2="90" y2="224"/>
<line class="gr" x1="123" y1="166" x2="90" y2="224"/>
<line class="gr" x1="279" y1="166" x2="90" y2="224"/>
<line class="gr" x1="45" y1="166" x2="190" y2="224"/>
<line class="gr" x1="201" y1="166" x2="190" y2="224"/>
<line class="gr" x1="357" y1="166" x2="190" y2="224"/>
<line class="gr dash" x1="123" y1="166" x2="290" y2="224"/>
<line class="gr dash" x1="201" y1="166" x2="290" y2="224"/>
<line class="lw dash" x1="435" y1="166" x2="290" y2="224"/>
<line class="gr dash" x1="279" y1="166" x2="390" y2="224"/>
<line class="gr dash" x1="357" y1="166" x2="390" y2="224"/>
<line class="lw dash" x1="435" y1="166" x2="390" y2="224"/>
<rect class="bxo" x="64" y="44" width="52" height="32" rx="5"/>
<text class="s" x="90" y="63.8" text-anchor="middle">A</text>
<rect class="bxo" x="164" y="44" width="52" height="32" rx="5"/>
<text class="s" x="190" y="63.8" text-anchor="middle">B</text>
<rect class="bxo" x="264" y="44" width="52" height="32" rx="5"/>
<text class="s" x="290" y="63.8" text-anchor="middle">C</text>
<rect class="bxo" x="364" y="44" width="52" height="32" rx="5"/>
<text class="s" x="390" y="63.8" text-anchor="middle">D</text>
<rect class="bxo" x="19" y="134" width="52" height="32" rx="5"/>
<text class="s" x="45" y="153.8" text-anchor="middle">AB</text>
<rect class="bxo" x="97" y="134" width="52" height="32" rx="5"/>
<text class="s" x="123" y="153.8" text-anchor="middle">AC</text>
<rect class="bxo" x="175" y="134" width="52" height="32" rx="5"/>
<text class="s" x="201" y="153.8" text-anchor="middle">AD</text>
<rect class="bxo" x="253" y="134" width="52" height="32" rx="5"/>
<text class="s" x="279" y="153.8" text-anchor="middle">BC</text>
<rect class="bxo" x="331" y="134" width="52" height="32" rx="5"/>
<text class="s" x="357" y="153.8" text-anchor="middle">BD</text>
<rect class="bxw" x="409" y="134" width="52" height="32" rx="5"/>
<text class="s" x="435" y="153.8" text-anchor="middle">CD</text>
<rect class="bx" x="64" y="224" width="52" height="32" rx="5"/>
<text class="s" x="90" y="243.8" text-anchor="middle">ABC</text>
<rect class="bx" x="164" y="224" width="52" height="32" rx="5"/>
<text class="s" x="190" y="243.8" text-anchor="middle">ABD</text>
<rect class="bx dash" x="264" y="224" width="52" height="32" rx="5"/>
<text class="s" x="290" y="243.8" text-anchor="middle">ACD</text>
<rect class="bx dash" x="364" y="224" width="52" height="32" rx="5"/>
<text class="s" x="390" y="243.8" text-anchor="middle">BCD</text>
<text class="s wa" x="460" y="112" text-anchor="end">CD: rare</text>
<text class="s wa" x="20" y="286">ACD, BCD hold CD → pruned, never counted</text>
</svg>
<figcaption>If a pair is rare, every bigger set holding it is rare too, so Apriori never counts those sets.</figcaption>
</figure>

**FP-Growth** uses different path. It compresses transactions into **FP-tree**, then mines patterns directly without generating candidate itemsets. Large datasets run much faster. If someone asks which one for million transactions and ten thousand products, pick FP-Growth.

Practical reality: modern ML pipelines mostly replaced association rules with collaborative filtering and embedding-based approaches. Netflix or Spotify recommendations do not run Apriori. Association rules still appear in retail analytics, fraud pattern detection, interviews. Reason: they test whether you understand subtle metrics.

## Topic Modeling — What Are These Documents About?

Imagine inheriting database with fifty thousand customer support tickets and hearing: "What are main themes?" You can read all. Or use topic modeling — algorithms that discover latent themes in document collection without labels.

Grandfather here: **Latent Dirichlet Allocation**, introduced in 2003. LDA tells generative story for documents. Each document chooses topic mix — maybe 40% "billing issues" and 60% "shipping problems." Then each word picks topic from that mix, then word from that topic vocabulary. "Invoice" comes from billing topic. "Delayed" comes from shipping topic. Algorithm runs story backward — from observed words to hidden topics.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="LDA generative story. A support ticket picks a topic mix, 40 percent billing and 60 percent shipping. For each word it first picks a topic from that mix, then a word from that topic: invoice from billing, delayed from shipping. Fitting runs the story backward."><title>LDA generative story. A support ticket picks a topic mix, 40 percent billing and 60 percent shipping. For each word it first picks a topic from that mix, then a word from that topic: invoice from billing, delayed from shipping. Fitting runs the story backward.</title><desc>Each document is a topic mix and each word comes from one topic; LDA runs this story backward from the words.</desc>
<defs><marker id="b0605c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0605c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0605c3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">How LDA imagines a document</text>
<rect class="bx" x="20" y="44" width="150" height="50" rx="5"/>
<text x="95" y="65.5" text-anchor="middle">ticket</text>
<text class="s m" x="95" y="81.8" text-anchor="middle">topic mix</text>
<rect class="bxa" x="190" y="52" width="112" height="32"/>
<rect class="bxo" x="302" y="52" width="168" height="32"/>
<text class="s" x="246" y="73" text-anchor="middle">billing 40%</text>
<text class="s" x="386" y="73" text-anchor="middle">shipping 60%</text>
<line class="ln" x1="170" y1="69" x2="186" y2="69" marker-end="url(#b0605c1)"/>
<text class="s m" x="20" y="128">for each word:</text>
<rect class="bxa" x="20" y="140" width="200" height="40" rx="5"/>
<text class="s" x="120" y="163.8" text-anchor="middle">1 pick topic: billing</text>
<rect class="bxa" x="250" y="140" width="210" height="40" rx="5"/>
<text class="s" x="355" y="163.8" text-anchor="middle">2 pick word: "invoice"</text>
<rect class="bxo" x="20" y="196" width="200" height="40" rx="5"/>
<text class="s" x="120" y="219.8" text-anchor="middle">1 pick topic: shipping</text>
<rect class="bxo" x="250" y="196" width="210" height="40" rx="5"/>
<text class="s" x="355" y="219.8" text-anchor="middle">2 pick word: "delayed"</text>
<line class="la" x1="220" y1="160" x2="246" y2="160" marker-end="url(#b0605c2)"/>
<line class="lo" x1="220" y1="216" x2="246" y2="216" marker-end="url(#b0605c3)"/>
<text class="s wa" x="20" y="266">Bag of words: order is thrown away.</text>
<text class="s m" x="20" y="288">Fitting goes backward: words → topics.</text>
</svg>
<figcaption>Each document is a topic mix and each word comes from one topic; LDA runs this story backward from the words.</figcaption>
</figure>

Honest take: LDA generative story is elegant, practical outputs can be maddening. Some topics come out coherent ("payment, refund, charge, billing, invoice"). Some come out nonsense ("the, and, system, update, please"). Number of topics needs experimentation. Preprocessing matters hugely — stop word removal, lemmatization, minimum document frequency. Different preprocessing choices produce genuinely different topics. Frustrating. LDA results always carry asterisk: reasonable given these preprocessing choices.

Core LDA assumption — fundamental limitation: documents are bags of words. Word order does not matter. "The dog bit the man" and "the man bit the dog" look identical to LDA. For broad themes across thousands of documents, often fine. For nuance, not fine.

**BERTopic** is modern answer, with completely different path. Instead of generative word model, BERTopic uses semantic understanding inside transformer embeddings. Pipeline has four steps: embed each document with sentence-transformer model, reduce high-dimensional embeddings with **UMAP**, cluster reduced embeddings with **HDBSCAN**, then describe each cluster with cluster-level TF-IDF variant called **c-TF-IDF**.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="BERTopic pipeline: documents go to a sentence-transformer that gives one embedding vector per document, UMAP reduces the vectors to a few dimensions, HDBSCAN groups them into clusters plus noise, and c-TF-IDF picks the top words of each cluster as the topic label."><title>BERTopic pipeline: documents go to a sentence-transformer that gives one embedding vector per document, UMAP reduces the vectors to a few dimensions, HDBSCAN groups them into clusters plus noise, and c-TF-IDF picks the top words of each cluster as the topic label.</title><desc>BERTopic clusters meaning first (embed, UMAP, HDBSCAN), then names each cluster with its top c-TF-IDF words.</desc>
<defs><marker id="b0605d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="14" width="260" height="46" rx="5"/>
<text class="s" x="150" y="32.8" text-anchor="middle">documents</text>
<text class="s m" x="150" y="48.8" text-anchor="middle">n texts</text>
<rect class="bxa" x="20" y="78" width="260" height="46" rx="5"/>
<text class="s" x="150" y="96.8" text-anchor="middle">embed: sentence-transformer</text>
<text class="s m" x="150" y="112.8" text-anchor="middle">(n, d) vectors</text>
<line class="la" x1="150" y1="60" x2="150" y2="76" marker-end="url(#b0605d1)"/>
<rect class="bxa" x="20" y="142" width="260" height="46" rx="5"/>
<text class="s" x="150" y="160.8" text-anchor="middle">UMAP: reduce</text>
<text class="s m" x="150" y="176.8" text-anchor="middle">(n, few dims)</text>
<line class="la" x1="150" y1="124" x2="150" y2="140" marker-end="url(#b0605d1)"/>
<rect class="bxa" x="20" y="206" width="260" height="46" rx="5"/>
<text class="s" x="150" y="224.8" text-anchor="middle">HDBSCAN: cluster</text>
<text class="s m" x="150" y="240.8" text-anchor="middle">labels, −1 = noise</text>
<line class="la" x1="150" y1="188" x2="150" y2="204" marker-end="url(#b0605d1)"/>
<rect class="bxo" x="20" y="270" width="260" height="46" rx="5"/>
<text class="s" x="150" y="288.8" text-anchor="middle">c-TF-IDF: top words</text>
<text class="s m" x="150" y="304.8" text-anchor="middle">one label per topic</text>
<line class="la" x1="150" y1="252" x2="150" y2="268" marker-end="url(#b0605d1)"/>
<text class="s ok" x="300" y="100">synonyms land</text>
<text class="s ok" x="300" y="118">close together</text>
<text class="s m" x="300" y="290">e.g. "refund,</text>
<text class="s m" x="300" y="308">charge, invoice"</text>
<text class="s m" x="300" y="234">auto topic count</text>
</svg>
<figcaption>BERTopic clusters meaning first (embed, UMAP, HDBSCAN), then names each cluster with its top c-TF-IDF words.</figcaption>
</figure>

Result: fundamentally different topic model. Starting from semantic embeddings groups synonyms together. Short texts — tweets, chat messages, support tickets — work well, where LDA would lack word co-occurrence signal. BERTopic also supports dynamic topics and works across languages with right embedding model.

If you're building topic modeling in 2024, start with BERTopic. If you're maintaining legacy system with LDA pipeline, understanding LDA saves debugging time. Know both. Reasons differ.

## NMF — When You Want Parts, Not Directions

Third player in topic modeling often gets overlooked: **Non-negative Matrix Factorization**. Idea looks simple. Take matrix V (documents × words, each cell counts word appearances) and factorize into two smaller matrices: V ≈ W × H. Twist — whole point — every value in W and H must be non-negative. No negative numbers.

Why this constraint matters: ask what PCA does to face image. PCA gives eigenfaces — ghostly full-face images with positive and negative pixels. Components subtract from each other. NMF can only add. So components look like *parts*: eyebrow here, nose there, mouth shape. Each component is recognizable piece. Together they reconstruct whole.

For text data, this means NMF topics are weighted word combinations where every weight is positive — topic can include word strongly or weakly, but cannot "anti-include" word. This makes NMF topics feel more natural and interpretable than PCA components, though maybe less sophisticated than LDA's probabilistic framework.

Beyond text, NMF appears in recommender systems (factorizing user-item matrices), audio source separation (decomposing spectrograms into individual instruments), medical imaging. Workhorse for data that is naturally non-negative and needs additive decomposition.

## Density Estimation — What Shape Is My Data?

Most algorithms in this chapter make implicit assumptions about data density. K-Means assumes clusters are roughly spherical and equally dense. DBSCAN uses density directly to define clusters. But what if we want density itself — answer "how likely is data point in this region?"

**Kernel Density Estimation** is non-parametric way to do this. Intuition: place small smooth bump (**kernel**, usually Gaussian-shaped) on every data point. Sum bumps. Dense regions pile into peaks. Sparse regions stay nearly flat.

Critical parameter: **bandwidth** — width of each bump. Too narrow, estimate gets spiky and noisy, overfitting individual points. Too wide, interesting structure gets smoothed away. Bandwidth selection is tricky. Scott's rule and Silverman's rule give reasonable defaults for roughly Gaussian data. Cross-validation works elsewhere, but slower.

<figure class="dg">
<svg viewBox="0 0 480 356" role="img" aria-label="Kernel density estimate of seven points with three bandwidths. Too narrow: a spike on every point. About right: two clear bumps. Too wide: one flat hill that hides the two groups."><title>Kernel density estimate of seven points with three bandwidths. Too narrow: a spike on every point. About right: two clear bumps. Too wide: one flat hill that hides the two groups.</title><desc>Each point adds one bump; the bandwidth sets the bump width, and with it how much structure survives.</desc>
<line class="ln" x1="40" y1="104" x2="460" y2="104"/>
<line class="ln" x1="86" y1="100" x2="86" y2="108"/>
<line class="ln" x1="113.6" y1="100" x2="113.6" y2="108"/>
<line class="ln" x1="132" y1="100" x2="132" y2="108"/>
<line class="ln" x1="150.4" y1="100" x2="150.4" y2="108"/>
<line class="ln" x1="297.6" y1="100" x2="297.6" y2="108"/>
<line class="ln" x1="320.6" y1="100" x2="320.6" y2="108"/>
<line class="ln" x1="348.2" y1="100" x2="348.2" y2="108"/>
<path class="lw" d="M40,104 L41.9,104 L43.8,104 L45.7,104 L47.6,104 L49.5,104 L51.3,104 L53.2,104 L55.1,104 L57,104 L58.9,104 L60.8,104 L62.7,104 L64.6,104 L66.5,103.9 L68.4,103.6 L70.2,102.8 L72.1,101 L74,97.4 L75.9,90.8 L77.8,80.8 L79.7,67.7 L81.6,53.3 L83.5,41.2 L85.4,34.7 L87.3,36.1 L89.2,44.8 L91,58 L92.9,72.2 L94.8,84.3 L96.7,92.7 L98.6,97.1 L100.5,97.6 L102.4,94.3 L104.3,87 L106.2,75.8 L108.1,61.9 L109.9,48 L111.8,37.7 L113.7,34 L115.6,37.9 L117.5,47.5 L119.4,58.7 L121.3,67 L123.2,69.1 L125.1,64.2 L127,54.3 L128.8,43.2 L130.7,35.4 L132.6,34.2 L134.5,40 L136.4,50.5 L138.3,61.3 L140.2,68.2 L142.1,68.4 L144,62 L145.9,51.3 L147.8,40.7 L149.6,34.5 L151.5,35.6 L153.4,44 L155.3,57.1 L157.2,71.4 L159.1,83.8 L161,92.9 L162.9,98.6 L164.8,101.6 L166.7,103.1 L168.5,103.7 L170.4,103.9 L172.3,104 L174.2,104 L176.1,104 L178,104 L179.9,104 L181.8,104 L183.7,104 L185.6,104 L187.5,104 L189.3,104 L191.2,104 L193.1,104 L195,104 L196.9,104 L198.8,104 L200.7,104 L202.6,104 L204.5,104 L206.4,104 L208.2,104 L210.1,104 L212,104 L213.9,104 L215.8,104 L217.7,104 L219.6,104 L221.5,104 L223.4,104 L225.3,104 L227.2,104 L229,104 L230.9,104 L232.8,104 L234.7,104 L236.6,104 L238.5,104 L240.4,104 L242.3,104 L244.2,104 L246.1,104 L247.9,104 L249.8,104 L251.7,104 L253.6,104 L255.5,104 L257.4,104 L259.3,104 L261.2,104 L263.1,104 L265,104 L266.8,104 L268.7,104 L270.6,104 L272.5,104 L274.4,104 L276.3,104 L278.2,103.9 L280.1,103.5 L282,102.7 L283.9,100.8 L285.8,97 L287.6,90.3 L289.5,80 L291.4,66.7 L293.3,52.4 L295.2,40.5 L297.1,34.6 L299,36.4 L300.9,45.4 L302.8,58.6 L304.7,72.1 L306.5,82.5 L308.4,87.7 L310.3,86.8 L312.2,79.9 L314.1,68.3 L316,54.5 L317.9,42.1 L319.8,35 L321.7,35.6 L323.6,43.6 L325.5,56.6 L327.3,70.9 L329.2,83.3 L331.1,92.1 L333,96.9 L334.9,97.7 L336.8,94.8 L338.7,87.9 L340.6,77 L342.5,63.3 L344.4,49.3 L346.2,38.5 L348.1,34.3 L350,38 L351.9,48.4 L353.8,62.4 L355.7,76.3 L357.6,87.6 L359.5,95.4 L361.4,100 L363.3,102.3 L365.2,103.4 L367,103.8 L368.9,103.9 L370.8,104 L372.7,104 L374.6,104 L376.5,104 L378.4,104 L380.3,104 L382.2,104 L384.1,104 L385.9,104 L387.8,104 L389.7,104 L391.6,104 L393.5,104 L395.4,104 L397.3,104 L399.2,104 L401.1,104 L403,104 L404.8,104 L406.7,104 L408.6,104 L410.5,104 L412.4,104 L414.3,104 L416.2,104 L418.1,104 L420,104 L421.9,104 L423.8,104 L425.6,104 L427.5,104 L429.4,104 L431.3,104 L433.2,104 L435.1,104 L437,104 L438.9,104 L440.8,104 L442.7,104 L444.5,104 L446.4,104 L448.3,104 L450.2,104 L452.1,104 L454,104"/>
<text class="s wa" x="224" y="28" text-anchor="middle">too narrow: spiky</text>
<line class="ln" x1="40" y1="212" x2="460" y2="212"/>
<line class="ln" x1="86" y1="208" x2="86" y2="216"/>
<line class="ln" x1="113.6" y1="208" x2="113.6" y2="216"/>
<line class="ln" x1="132" y1="208" x2="132" y2="216"/>
<line class="ln" x1="150.4" y1="208" x2="150.4" y2="216"/>
<line class="ln" x1="297.6" y1="208" x2="297.6" y2="216"/>
<line class="ln" x1="320.6" y1="208" x2="320.6" y2="216"/>
<line class="ln" x1="348.2" y1="208" x2="348.2" y2="216"/>
<path class="ln dash" d="M40,206 L41.9,205.3 L43.8,204.5 L45.7,203.7 L47.6,202.9 L49.5,202 L51.3,201.1 L53.2,200.1 L55.1,199.1 L57,198.1 L58.9,197.1 L60.8,196.1 L62.7,195.2 L64.6,194.2 L66.5,193.3 L68.4,192.4 L70.2,191.6 L72.1,190.8 L74,190.1 L75.9,189.5 L77.8,189 L79.7,188.6 L81.6,188.3 L83.5,188 L85.4,188 L87.3,188 L89.2,188.1 L91,188.3 L92.9,188.7 L94.8,189.1 L96.7,189.7 L98.6,190.3 L100.5,191 L102.4,191.8 L104.3,192.7 L106.2,193.6 L108.1,194.5 L109.9,195.5 L111.8,196.5 L113.7,197.5 L115.6,198.5 L117.5,199.5 L119.4,200.4 L121.3,201.4 L123.2,202.3 L125.1,203.2 L127,204 L128.8,204.8 L130.7,205.5 L132.6,206.2 L134.5,206.9 L136.4,207.5 L138.3,208 L140.2,208.5 L142.1,208.9 L144,209.4 L145.9,209.7 L147.8,210 L149.6,210.3 L151.5,210.6 L153.4,210.8 L155.3,211 L157.2,211.1 L159.1,211.3 L161,211.4 L162.9,211.5 L164.8,211.6"/>
<path class="ln dash" d="M40,211.3 L41.9,211.2 L43.8,211 L45.7,210.8 L47.6,210.6 L49.5,210.4 L51.3,210.1 L53.2,209.8 L55.1,209.5 L57,209.1 L58.9,208.6 L60.8,208.1 L62.7,207.6 L64.6,207 L66.5,206.4 L68.4,205.7 L70.2,205 L72.1,204.2 L74,203.4 L75.9,202.5 L77.8,201.6 L79.7,200.7 L81.6,199.7 L83.5,198.7 L85.4,197.7 L87.3,196.7 L89.2,195.8 L91,194.8 L92.9,193.8 L94.8,192.9 L96.7,192.1 L98.6,191.2 L100.5,190.5 L102.4,189.9 L104.3,189.3 L106.2,188.8 L108.1,188.4 L109.9,188.2 L111.8,188 L113.7,187.9 L115.6,188 L117.5,188.2 L119.4,188.5 L121.3,188.9 L123.2,189.4 L125.1,189.9 L127,190.6 L128.8,191.4 L130.7,192.2 L132.6,193 L134.5,194 L136.4,194.9 L138.3,195.9 L140.2,196.9 L142.1,197.9 L144,198.9 L145.9,199.9 L147.8,200.8 L149.6,201.7 L151.5,202.6 L153.4,203.5 L155.3,204.3 L157.2,205.1 L159.1,205.8 L161,206.5 L162.9,207.1 L164.8,207.7 L166.7,208.2 L168.5,208.7 L170.4,209.1 L172.3,209.5 L174.2,209.8 L176.1,210.1 L178,210.4 L179.9,210.7 L181.8,210.9 L183.7,211 L185.6,211.2 L187.5,211.3 L189.3,211.4 L191.2,211.5"/>
<path class="ln dash" d="M53.2,211.6 L55.1,211.5 L57,211.4 L58.9,211.3 L60.8,211.1 L62.7,211 L64.6,210.8 L66.5,210.6 L68.4,210.3 L70.2,210 L72.1,209.7 L74,209.4 L75.9,208.9 L77.8,208.5 L79.7,208 L81.6,207.5 L83.5,206.9 L85.4,206.2 L87.3,205.5 L89.2,204.8 L91,204 L92.9,203.2 L94.8,202.3 L96.7,201.4 L98.6,200.4 L100.5,199.5 L102.4,198.5 L104.3,197.5 L106.2,196.5 L108.1,195.5 L109.9,194.5 L111.8,193.6 L113.7,192.7 L115.6,191.8 L117.5,191 L119.4,190.3 L121.3,189.7 L123.2,189.1 L125.1,188.7 L127,188.3 L128.8,188.1 L130.7,188 L132.6,188 L134.5,188 L136.4,188.3 L138.3,188.6 L140.2,189 L142.1,189.5 L144,190.1 L145.9,190.8 L147.8,191.6 L149.6,192.4 L151.5,193.3 L153.4,194.2 L155.3,195.2 L157.2,196.1 L159.1,197.1 L161,198.1 L162.9,199.1 L164.8,200.1 L166.7,201.1 L168.5,202 L170.4,202.9 L172.3,203.7 L174.2,204.5 L176.1,205.3 L178,206 L179.9,206.7 L181.8,207.3 L183.7,207.8 L185.6,208.3 L187.5,208.8 L189.3,209.2 L191.2,209.6 L193.1,209.9 L195,210.2 L196.9,210.5 L198.8,210.7 L200.7,210.9 L202.6,211.1 L204.5,211.2 L206.4,211.4 L208.2,211.5 L210.1,211.6"/>
<path class="ln dash" d="M72.1,211.6 L74,211.5 L75.9,211.4 L77.8,211.2 L79.7,211.1 L81.6,210.9 L83.5,210.7 L85.4,210.5 L87.3,210.2 L89.2,209.9 L91,209.6 L92.9,209.2 L94.8,208.8 L96.7,208.4 L98.6,207.9 L100.5,207.3 L102.4,206.7 L104.3,206 L106.2,205.3 L108.1,204.6 L109.9,203.8 L111.8,202.9 L113.7,202.1 L115.6,201.1 L117.5,200.2 L119.4,199.2 L121.3,198.2 L123.2,197.2 L125.1,196.2 L127,195.2 L128.8,194.3 L130.7,193.3 L132.6,192.4 L134.5,191.6 L136.4,190.8 L138.3,190.2 L140.2,189.5 L142.1,189 L144,188.6 L145.9,188.3 L147.8,188.1 L149.6,188 L151.5,188 L153.4,188.1 L155.3,188.3 L157.2,188.7 L159.1,189.1 L161,189.7 L162.9,190.3 L164.8,191 L166.7,191.8 L168.5,192.6 L170.4,193.5 L172.3,194.5 L174.2,195.4 L176.1,196.4 L178,197.4 L179.9,198.4 L181.8,199.4 L183.7,200.4 L185.6,201.3 L187.5,202.2 L189.3,203.1 L191.2,203.9 L193.1,204.7 L195,205.5 L196.9,206.2 L198.8,206.8 L200.7,207.4 L202.6,208 L204.5,208.5 L206.4,208.9 L208.2,209.3 L210.1,209.7 L212,210 L213.9,210.3 L215.8,210.5 L217.7,210.8 L219.6,211 L221.5,211.1 L223.4,211.3 L225.3,211.4 L227.2,211.5 L229,211.6"/>
<path class="ln dash" d="M219.6,211.6 L221.5,211.5 L223.4,211.4 L225.3,211.2 L227.2,211.1 L229,210.9 L230.9,210.7 L232.8,210.5 L234.7,210.2 L236.6,209.9 L238.5,209.6 L240.4,209.2 L242.3,208.8 L244.2,208.3 L246.1,207.8 L247.9,207.2 L249.8,206.6 L251.7,206 L253.6,205.2 L255.5,204.5 L257.4,203.7 L259.3,202.8 L261.2,201.9 L263.1,201 L265,200 L266.8,199.1 L268.7,198.1 L270.6,197.1 L272.5,196.1 L274.4,195.1 L276.3,194.1 L278.2,193.2 L280.1,192.3 L282,191.5 L283.9,190.7 L285.8,190.1 L287.6,189.5 L289.5,189 L291.4,188.5 L293.3,188.2 L295.2,188 L297.1,188 L299,188 L300.9,188.1 L302.8,188.4 L304.7,188.7 L306.5,189.2 L308.4,189.7 L310.3,190.4 L312.2,191.1 L314.1,191.9 L316,192.7 L317.9,193.6 L319.8,194.6 L321.7,195.6 L323.6,196.5 L325.5,197.5 L327.3,198.5 L329.2,199.5 L331.1,200.5 L333,201.4 L334.9,202.4 L336.8,203.2 L338.7,204.1 L340.6,204.8 L342.5,205.6 L344.4,206.3 L346.2,206.9 L348.1,207.5 L350,208 L351.9,208.5 L353.8,209 L355.7,209.4 L357.6,209.7 L359.5,210.1 L361.4,210.3 L363.3,210.6 L365.2,210.8 L367,211 L368.9,211.1 L370.8,211.3 L372.7,211.4 L374.6,211.5 L376.5,211.6"/>
<path class="ln dash" d="M242.3,211.6 L244.2,211.5 L246.1,211.4 L247.9,211.2 L249.8,211.1 L251.7,210.9 L253.6,210.7 L255.5,210.5 L257.4,210.3 L259.3,210 L261.2,209.6 L263.1,209.3 L265,208.8 L266.8,208.4 L268.7,207.9 L270.6,207.3 L272.5,206.7 L274.4,206.1 L276.3,205.4 L278.2,204.6 L280.1,203.8 L282,203 L283.9,202.1 L285.8,201.2 L287.6,200.2 L289.5,199.2 L291.4,198.2 L293.3,197.2 L295.2,196.2 L297.1,195.3 L299,194.3 L300.9,193.4 L302.8,192.5 L304.7,191.6 L306.5,190.9 L308.4,190.2 L310.3,189.6 L312.2,189 L314.1,188.6 L316,188.3 L317.9,188.1 L319.8,188 L321.7,188 L323.6,188.1 L325.5,188.3 L327.3,188.7 L329.2,189.1 L331.1,189.6 L333,190.3 L334.9,191 L336.8,191.8 L338.7,192.6 L340.6,193.5 L342.5,194.4 L344.4,195.4 L346.2,196.4 L348.1,197.4 L350,198.4 L351.9,199.4 L353.8,200.3 L355.7,201.3 L357.6,202.2 L359.5,203.1 L361.4,203.9 L363.3,204.7 L365.2,205.5 L367,206.2 L368.9,206.8 L370.8,207.4 L372.7,208 L374.6,208.5 L376.5,208.9 L378.4,209.3 L380.3,209.7 L382.2,210 L384.1,210.3 L385.9,210.5 L387.8,210.8 L389.7,211 L391.6,211.1 L393.5,211.3 L395.4,211.4 L397.3,211.5 L399.2,211.6"/>
<path class="ln dash" d="M270.6,211.5 L272.5,211.4 L274.4,211.3 L276.3,211.2 L278.2,211 L280.1,210.9 L282,210.6 L283.9,210.4 L285.8,210.1 L287.6,209.8 L289.5,209.5 L291.4,209.1 L293.3,208.7 L295.2,208.2 L297.1,207.7 L299,207.1 L300.9,206.5 L302.8,205.8 L304.7,205.1 L306.5,204.3 L308.4,203.5 L310.3,202.6 L312.2,201.7 L314.1,200.8 L316,199.8 L317.9,198.8 L319.8,197.8 L321.7,196.8 L323.6,195.9 L325.5,194.9 L327.3,193.9 L329.2,193 L331.1,192.1 L333,191.3 L334.9,190.6 L336.8,189.9 L338.7,189.3 L340.6,188.8 L342.5,188.5 L344.4,188.2 L346.2,188 L348.1,187.9 L350,188 L351.9,188.2 L353.8,188.4 L355.7,188.8 L357.6,189.3 L359.5,189.9 L361.4,190.5 L363.3,191.3 L365.2,192.1 L367,192.9 L368.9,193.9 L370.8,194.8 L372.7,195.8 L374.6,196.8 L376.5,197.8 L378.4,198.8 L380.3,199.8 L382.2,200.7 L384.1,201.7 L385.9,202.6 L387.8,203.4 L389.7,204.2 L391.6,205 L393.5,205.7 L395.4,206.4 L397.3,207.1 L399.2,207.6 L401.1,208.2 L403,208.6 L404.8,209.1 L406.7,209.5 L408.6,209.8 L410.5,210.1 L412.4,210.4 L414.3,210.6 L416.2,210.8 L418.1,211 L420,211.2 L421.9,211.3 L423.8,211.4 L425.6,211.5"/>
<path class="lo" d="M40,205.2 L41.9,204.3 L43.8,203.4 L45.7,202.4 L47.6,201.3 L49.5,200.1 L51.3,198.8 L53.2,197.5 L55.1,196 L57,194.5 L58.9,192.9 L60.8,191.3 L62.7,189.6 L64.6,187.8 L66.5,186 L68.4,184.1 L70.2,182.2 L72.1,180.3 L74,178.3 L75.9,176.3 L77.8,174.4 L79.7,172.4 L81.6,170.4 L83.5,168.4 L85.4,166.4 L87.3,164.5 L89.2,162.6 L91,160.7 L92.9,158.9 L94.8,157.2 L96.7,155.5 L98.6,153.9 L100.5,152.3 L102.4,150.9 L104.3,149.5 L106.2,148.2 L108.1,147 L109.9,146 L111.8,145 L113.7,144.2 L115.6,143.4 L117.5,142.9 L119.4,142.4 L121.3,142.1 L123.2,142 L125.1,142 L127,142.2 L128.8,142.5 L130.7,143 L132.6,143.7 L134.5,144.5 L136.4,145.5 L138.3,146.6 L140.2,147.9 L142.1,149.3 L144,150.9 L145.9,152.6 L147.8,154.5 L149.6,156.4 L151.5,158.5 L153.4,160.6 L155.3,162.8 L157.2,165 L159.1,167.4 L161,169.7 L162.9,172 L164.8,174.4 L166.7,176.7 L168.5,179 L170.4,181.3 L172.3,183.5 L174.2,185.7 L176.1,187.7 L178,189.7 L179.9,191.6 L181.8,193.5 L183.7,195.2 L185.6,196.8 L187.5,198.3 L189.3,199.7 L191.2,201.1 L193.1,202.3 L195,203.4 L196.9,204.4 L198.8,205.3 L200.7,206.1 L202.6,206.9 L204.5,207.5 L206.4,208.1 L208.2,208.6 L210.1,209 L212,209.4 L213.9,209.7 L215.8,210 L217.7,210.2 L219.6,210.3 L221.5,210.4 L223.4,210.5 L225.3,210.5 L227.2,210.4 L229,210.3 L230.9,210.2 L232.8,210 L234.7,209.8 L236.6,209.5 L238.5,209.1 L240.4,208.7 L242.3,208.2 L244.2,207.7 L246.1,207.1 L247.9,206.4 L249.8,205.6 L251.7,204.8 L253.6,203.9 L255.5,202.9 L257.4,201.8 L259.3,200.6 L261.2,199.4 L263.1,198.1 L265,196.6 L266.8,195.1 L268.7,193.6 L270.6,191.9 L272.5,190.2 L274.4,188.5 L276.3,186.7 L278.2,184.9 L280.1,183 L282,181.1 L283.9,179.2 L285.8,177.4 L287.6,175.5 L289.5,173.7 L291.4,171.9 L293.3,170.1 L295.2,168.5 L297.1,166.9 L299,165.4 L300.9,164 L302.8,162.6 L304.7,161.4 L306.5,160.3 L308.4,159.4 L310.3,158.5 L312.2,157.8 L314.1,157.3 L316,156.8 L317.9,156.5 L319.8,156.4 L321.7,156.4 L323.6,156.5 L325.5,156.7 L327.3,157.1 L329.2,157.6 L331.1,158.3 L333,159 L334.9,159.9 L336.8,160.9 L338.7,162 L340.6,163.2 L342.5,164.5 L344.4,165.8 L346.2,167.3 L348.1,168.8 L350,170.4 L351.9,172.1 L353.8,173.8 L355.7,175.5 L357.6,177.2 L359.5,179 L361.4,180.8 L363.3,182.6 L365.2,184.3 L367,186.1 L368.9,187.8 L370.8,189.5 L372.7,191.1 L374.6,192.7 L376.5,194.3 L378.4,195.8 L380.3,197.2 L382.2,198.5 L384.1,199.8 L385.9,201 L387.8,202.1 L389.7,203.1 L391.6,204.1 L393.5,205 L395.4,205.8 L397.3,206.5 L399.2,207.2 L401.1,207.8 L403,208.3 L404.8,208.8 L406.7,209.3 L408.6,209.7 L410.5,210 L412.4,210.3 L414.3,210.6 L416.2,210.8 L418.1,211 L420,211.1 L421.9,211.3 L423.8,211.4 L425.6,211.5 L427.5,211.6 L429.4,211.7 L431.3,211.7 L433.2,211.8 L435.1,211.8 L437,211.9 L438.9,211.9 L440.8,211.9 L442.7,211.9 L444.5,211.9 L446.4,212 L448.3,212 L450.2,212 L452.1,212 L454,212"/>
<text class="s ok" x="224" y="136" text-anchor="middle">about right: 2 bumps</text>
<line class="ln" x1="40" y1="320" x2="460" y2="320"/>
<line class="ln" x1="86" y1="316" x2="86" y2="324"/>
<line class="ln" x1="113.6" y1="316" x2="113.6" y2="324"/>
<line class="ln" x1="132" y1="316" x2="132" y2="324"/>
<line class="ln" x1="150.4" y1="316" x2="150.4" y2="324"/>
<line class="ln" x1="297.6" y1="316" x2="297.6" y2="324"/>
<line class="ln" x1="320.6" y1="316" x2="320.6" y2="324"/>
<line class="ln" x1="348.2" y1="316" x2="348.2" y2="324"/>
<path class="lw" d="M40,273.9 L41.9,273.2 L43.8,272.5 L45.7,271.8 L47.6,271.2 L49.5,270.5 L51.3,269.8 L53.2,269.2 L55.1,268.5 L57,267.9 L58.9,267.2 L60.8,266.6 L62.7,266 L64.6,265.4 L66.5,264.8 L68.4,264.2 L70.2,263.6 L72.1,263 L74,262.5 L75.9,261.9 L77.8,261.4 L79.7,260.8 L81.6,260.3 L83.5,259.8 L85.4,259.3 L87.3,258.8 L89.2,258.3 L91,257.9 L92.9,257.4 L94.8,257 L96.7,256.6 L98.6,256.1 L100.5,255.7 L102.4,255.4 L104.3,255 L106.2,254.6 L108.1,254.3 L109.9,254 L111.8,253.6 L113.7,253.3 L115.6,253.1 L117.5,252.8 L119.4,252.5 L121.3,252.3 L123.2,252 L125.1,251.8 L127,251.6 L128.8,251.4 L130.7,251.2 L132.6,251.1 L134.5,250.9 L136.4,250.8 L138.3,250.7 L140.2,250.5 L142.1,250.4 L144,250.3 L145.9,250.3 L147.8,250.2 L149.6,250.1 L151.5,250.1 L153.4,250 L155.3,250 L157.2,250 L159.1,250 L161,250 L162.9,250 L164.8,250 L166.7,250.1 L168.5,250.1 L170.4,250.2 L172.3,250.2 L174.2,250.3 L176.1,250.3 L178,250.4 L179.9,250.5 L181.8,250.6 L183.7,250.7 L185.6,250.8 L187.5,250.9 L189.3,251 L191.2,251.1 L193.1,251.2 L195,251.4 L196.9,251.5 L198.8,251.6 L200.7,251.8 L202.6,251.9 L204.5,252.1 L206.4,252.2 L208.2,252.3 L210.1,252.5 L212,252.6 L213.9,252.8 L215.8,253 L217.7,253.1 L219.6,253.3 L221.5,253.4 L223.4,253.6 L225.3,253.8 L227.2,253.9 L229,254.1 L230.9,254.3 L232.8,254.4 L234.7,254.6 L236.6,254.8 L238.5,254.9 L240.4,255.1 L242.3,255.3 L244.2,255.4 L246.1,255.6 L247.9,255.8 L249.8,256 L251.7,256.1 L253.6,256.3 L255.5,256.5 L257.4,256.7 L259.3,256.9 L261.2,257 L263.1,257.2 L265,257.4 L266.8,257.6 L268.7,257.8 L270.6,258 L272.5,258.2 L274.4,258.4 L276.3,258.6 L278.2,258.8 L280.1,259 L282,259.2 L283.9,259.4 L285.8,259.6 L287.6,259.9 L289.5,260.1 L291.4,260.3 L293.3,260.6 L295.2,260.8 L297.1,261 L299,261.3 L300.9,261.6 L302.8,261.8 L304.7,262.1 L306.5,262.4 L308.4,262.6 L310.3,262.9 L312.2,263.2 L314.1,263.5 L316,263.8 L317.9,264.1 L319.8,264.4 L321.7,264.8 L323.6,265.1 L325.5,265.4 L327.3,265.8 L329.2,266.1 L331.1,266.5 L333,266.8 L334.9,267.2 L336.8,267.6 L338.7,268 L340.6,268.4 L342.5,268.8 L344.4,269.2 L346.2,269.6 L348.1,270 L350,270.4 L351.9,270.9 L353.8,271.3 L355.7,271.8 L357.6,272.2 L359.5,272.7 L361.4,273.2 L363.3,273.6 L365.2,274.1 L367,274.6 L368.9,275.1 L370.8,275.6 L372.7,276.1 L374.6,276.6 L376.5,277.1 L378.4,277.6 L380.3,278.2 L382.2,278.7 L384.1,279.2 L385.9,279.8 L387.8,280.3 L389.7,280.8 L391.6,281.4 L393.5,281.9 L395.4,282.5 L397.3,283 L399.2,283.6 L401.1,284.1 L403,284.7 L404.8,285.3 L406.7,285.8 L408.6,286.4 L410.5,286.9 L412.4,287.5 L414.3,288.1 L416.2,288.6 L418.1,289.2 L420,289.7 L421.9,290.3 L423.8,290.9 L425.6,291.4 L427.5,292 L429.4,292.5 L431.3,293.1 L433.2,293.6 L435.1,294.1 L437,294.7 L438.9,295.2 L440.8,295.7 L442.7,296.3 L444.5,296.8 L446.4,297.3 L448.3,297.8 L450.2,298.3 L452.1,298.8 L454,299.3"/>
<text class="s wa" x="224" y="244" text-anchor="middle">too wide: one hill</text>
<text class="s m" x="20" y="348">Dashed: one bump per point. Solid: their sum.</text>
</svg>
<figcaption>Each point adds one bump; the bandwidth sets the bump width, and with it how much structure survives.</figcaption>
</figure>

KDE powers Mean-Shift clustering, which finds clusters by climbing density peaks — each point rolls uphill to local maximum, and points reaching same peak share cluster. It also underlies some anomaly detection: estimate density, flag points in low-density regions.

But KDE hits hard wall: dimensionality. In one or two dimensions, beautiful. In five, struggling. Beyond ten, nearly useless unless data amount is enormous. Curse of dimensionality spreads bumps too thin in high-dimensional space, so estimate becomes unreliable. That is why KDE rarely gets used directly on raw feature spaces in modern ML. As visualization tool, density estimator for low-dimensional embeddings after UMAP, and conceptual backbone of density-based methods, it stays indispensable.

## Spectral Clustering — The Graph Theory Angle

We touched on spectral clustering earlier, but mathematical intuition deserves closer look. Reason: it connects to something deeper.

Core idea: build similarity graph where each data point is node and edge weights reflect similarity. Then ask: what is best way to cut graph into groups? "Best" means minimizing total weight of cut edges — tight connections inside groups, loose connections between groups.

This is **graph cut** problem. Exact optimum is NP-hard. Beautiful relaxation exists. Construct **graph Laplacian** — L = D − W, where D is degree matrix (diagonal matrix of row sums) and W is similarity matrix. Eigenvectors of L, especially those for smallest eigenvalues, encode optimal approximate cuts. Second-smallest eigenvector — **Fiedler vector** — gives best binary partition.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Graph of two triangles with edge weight 1 inside, joined by one weak edge of weight 0.1. Cutting that edge costs only 0.1. The Fiedler vector, the second smallest eigenvector of L equals D minus W, is about plus 0.4 on one triangle and minus 0.4 on the other, so its sign gives the cut."><title>Graph of two triangles with edge weight 1 inside, joined by one weak edge of weight 0.1. Cutting that edge costs only 0.1. The Fiedler vector, the second smallest eigenvector of L equals D minus W, is about plus 0.4 on one triangle and minus 0.4 on the other, so its sign gives the cut.</title><desc>The sign of the Fiedler vector splits the graph exactly at the weak 0.1 edge.</desc>
<line class="ln" x1="60" y1="70" x2="60" y2="190"/>
<line class="ln" x1="60" y1="70" x2="160" y2="130"/>
<line class="ln" x1="60" y1="190" x2="160" y2="130"/>
<line class="lw dash" x1="160" y1="130" x2="300" y2="130"/>
<line class="ln" x1="300" y1="130" x2="400" y2="70"/>
<line class="ln" x1="300" y1="130" x2="400" y2="190"/>
<line class="ln" x1="400" y1="70" x2="400" y2="190"/>
<text class="s wa" x="205" y="122" text-anchor="middle">0.1</text>
<line class="lw" x1="230" y1="70" x2="230" y2="196"/>
<text class="s wa" x="230" y="214" text-anchor="middle">cut</text>
<rect class="fb" x="30" y="54" width="60" height="32" rx="14"/>
<rect class="bxa" x="30" y="54" width="60" height="32" rx="14"/>
<text class="s" x="60" y="73.8" text-anchor="middle">+0.42</text>
<rect class="fb" x="30" y="174" width="60" height="32" rx="14"/>
<rect class="bxa" x="30" y="174" width="60" height="32" rx="14"/>
<text class="s" x="60" y="193.8" text-anchor="middle">+0.42</text>
<rect class="fb" x="130" y="114" width="60" height="32" rx="14"/>
<rect class="bxa" x="130" y="114" width="60" height="32" rx="14"/>
<text class="s" x="160" y="133.8" text-anchor="middle">+0.39</text>
<rect class="fb" x="270" y="114" width="60" height="32" rx="14"/>
<rect class="bxo" x="270" y="114" width="60" height="32" rx="14"/>
<text class="s" x="300" y="133.8" text-anchor="middle">-0.39</text>
<rect class="fb" x="370" y="54" width="60" height="32" rx="14"/>
<rect class="bxo" x="370" y="54" width="60" height="32" rx="14"/>
<text class="s" x="400" y="73.8" text-anchor="middle">-0.42</text>
<rect class="fb" x="370" y="174" width="60" height="32" rx="14"/>
<rect class="bxo" x="370" y="174" width="60" height="32" rx="14"/>
<text class="s" x="400" y="193.8" text-anchor="middle">-0.42</text>
<text class="h" x="20" y="24">Fiedler vector values on each node</text>
<text class="s" x="20" y="254">L = D − W. λ₂ ≈ 0.06 (small: one weak link).</text>
<text class="s ac" x="20" y="276">Sign of the Fiedler vector = best 2-way cut.</text>
</svg>
<figcaption>The sign of the Fiedler vector splits the graph exactly at the weak 0.1 edge.</figcaption>
</figure>

Profound part: connection to random walks. Imagine random walker hopping between nodes, with transition probabilities proportional to edge weights. Graph Laplacian eigenvectors reveal where walker gets "trapped" — spending long time in one cluster before jumping to another. Those trapping regions are clusters.

When this matters: clusters are not convex — rings, spirals, irregular shapes where K-Means fails badly. Spectral clustering handles these because it works on graph structure, not raw coordinates.

## Clustering at Scale — BIRCH, CURE, and Mini-Batch

Problem sounds mundane, matters hugely in production: dataset has fifty million points and does not fit in memory. Standard K-Means wants full dataset loaded. Hierarchical clustering needs O(n²) distance matrix. What now?

**BIRCH** (Balanced Iterative Reducing and Clustering using Hierarchies) makes single pass through data, building compact **CF-tree**. Each leaf stores **clustering feature** — number of points, linear sum, squared sum. That is enough to compute centroids and radii without keeping individual points. Stream fifty million points through, tree summarizes incrementally, then cluster leaf summaries. One pass. Bounded memory.

**CURE** (Clustering Using Representatives) solves different problem: cluster shapes. Instead of one centroid per cluster, CURE picks multiple scattered representative points and shrinks them toward cluster center. This lets it handle non-spherical, non-uniform clusters that fool centroid-based methods.

Then pragmatic choice: **Mini-Batch K-Means**. Take small random batch, update centroids from that batch, repeat. It approximates K-Means, converges faster, uses much less memory. It is in scikit-learn. It works. For many practical cases, this is right first try before fancier tools.

Honest advice: if data fits in memory, use standard algorithms. If not, try Mini-Batch K-Means first. If cluster shapes are weird, check CURE. If you need single-pass streaming solution, BIRCH helps. Most times, Mini-Batch K-Means is "good enough," and "good enough" ships products.

## Fuzzy C-Means — When Points Belong Everywhere

K-Means makes hard decision: every point belongs to exactly one cluster. Gaussian Mixture Models make soft decision but assume Gaussian-shaped clusters. **Fuzzy C-Means** sits between them — soft assignments without Gaussian assumption.

Each data point gets **membership degree** for every cluster, and degrees must sum to one. Point deep inside cluster A might have 0.95 in A and 0.05 in B. Boundary point might have 0.55 and 0.45. Algorithm iteratively updates cluster centers (weighted by membership degrees) and recalculates membership degrees (from distance to centers), much like K-Means but with continuous softness.

Fuzziness is controlled by **m** (fuzzifier). When m approaches 1, Fuzzy C-Means collapses into hard K-Means. As m grows, memberships move toward equal — every point belongs equally to every cluster. In practice, m = 2 is default most people use. I rarely see compelling reason to change it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two cluster centers on a line. A point deep in cluster A has membership 0.95 in A and 0.05 in B; a boundary point has 0.55 and 0.45. Below: as the fuzzifier m goes to 1 memberships become hard 1 and 0; m equal 2 is the usual default; large m pushes memberships toward equal."><title>Two cluster centers on a line. A point deep in cluster A has membership 0.95 in A and 0.05 in B; a boundary point has 0.55 and 0.45. Below: as the fuzzifier m goes to 1 memberships become hard 1 and 0; m equal 2 is the usual default; large m pushes memberships toward equal.</title><desc>Every point gets a membership in every cluster, summing to 1; the fuzzifier m sets how soft they are.</desc>
<line class="gr" x1="40" y1="70" x2="440" y2="70"/>
<circle class="bxa" cx="100" cy="70" r="9"/>
<text class="s ac" x="100" y="44" text-anchor="middle">center A</text>
<circle class="bxo" cx="380" cy="70" r="9"/>
<text class="s ok" x="380" y="44" text-anchor="middle">center B</text>
<circle class="fw" cx="130" cy="70" r="5"/>
<text class="s m" x="130" y="96" text-anchor="middle">deep</text>
<circle class="fw" cx="250" cy="70" r="5"/>
<text class="s m" x="250" y="96" text-anchor="middle">boundary</text>
<text class="s" x="20" y="131">deep</text>
<rect class="bxa" x="150" y="116" width="228" height="20"/>
<rect class="bxo" x="378" y="116" width="12" height="20"/>
<text class="s" x="398" y="131">0.95/0.05</text>
<text class="s" x="20" y="161">boundary</text>
<rect class="bxa" x="150" y="146" width="132" height="20"/>
<rect class="bxo" x="282" y="146" width="108" height="20"/>
<text class="s" x="398" y="161">0.55/0.45</text>
<line class="gr" x1="20" y1="186" x2="460" y2="186"/>
<text class="h" x="20" y="212">fuzzifier m</text>
<text class="s" x="20" y="238">m → 1: hard, like K-Means (1 / 0)</text>
<text class="s ac" x="20" y="260">m = 2: the usual default</text>
<text class="s wa" x="20" y="282">m large: every point equal in all</text>
</svg>
<figcaption>Every point gets a membership in every cluster, summing to 1; the fuzzifier m sets how soft they are.</figcaption>
</figure>

Where this appears: medical image segmentation, where tissue boundaries are genuinely fuzzy — pixel might be part brain tissue, part cerebrospinal fluid. Also control systems and pattern recognition in industrial applications. Niche area. Inside those niches, preferred because hard boundaries would lie.

## Deep Clustering — When Features Fail

Sometimes raw features are not good enough for clustering. Data lives in high-dimensional space where distances mean little, and no amount of PCA or UMAP preprocessing gives sensible clusters. Deep clustering starts with question: what if we could *learn* representation optimized for clustering?

**DEC** (Deep Embedded Clustering) does this in two phases. First, pretrain autoencoder — encoder-decoder neural network that learns to compress data and reconstruct it. Encoder bottleneck layer gives lower-dimensional representation. Second — clever part — fine-tune encoder by adding clustering objective. DEC computes soft cluster assignments in embedding space, creates sharpened "target" distribution, and minimizes KL divergence between them. This pulls embeddings toward tighter, more separable clusters.

**DeepCluster** takes alternating path: cluster current representations, use those assignments as pseudo-labels, train network to predict pseudo-labels, repeat. Representations and assignments co-evolve, each improving other.

This is active research area. Honest take: deep clustering works impressively on image data (faces, digits) where autoencoders capture meaningful structure. On tabular data, gains over traditional methods are less clear. If someone says deep clustering "solved" problem, ask what baseline they used. Well-tuned UMAP + HDBSCAN pipeline is strong baseline and does not need neural network training.

## Semi-Supervised Learning — The Space Between

Strictly speaking, semi-supervised learning is not unsupervised. But it lives on boundary, and unsupervised methods are prerequisite for understanding it. Setup: small number of labeled examples, large number of unlabeled examples. This is normal production ML — labels cost money, data is cheap.

**Self-training** is most intuitive approach. Train model on labeled data. Predict labels for unlabeled data. Add high-confidence predictions to training set. Retrain. Repeat. So simple it feels like cheating. That simplicity is strength and danger. If model makes confident-but-wrong predictions early, errors compound — model trains on its own mistakes. This **confirmation bias** is fundamental failure mode. Mitigation is where sophistication enters: confidence thresholds, temperature sharpening, curriculum strategies.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Self-training loop: train on the labeled set, predict the unlabeled set, keep only high-confidence predictions as pseudo-labels, add them to the labeled set and retrain. A confident but wrong label goes back into training and the error compounds."><title>Self-training loop: train on the labeled set, predict the unlabeled set, keep only high-confidence predictions as pseudo-labels, add them to the labeled set and retrain. A confident but wrong label goes back into training and the error compounds.</title><desc>Each round adds the model's own confident guesses; a confident mistake is learned again and again (confirmation bias).</desc>
<defs><marker id="b0605h1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0605h2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="40" width="170" height="50" rx="5"/>
<text x="105" y="61.5" text-anchor="middle">labeled set</text>
<text class="s m" x="105" y="77.8" text-anchor="middle">small</text>
<rect class="bxa" x="290" y="40" width="170" height="50" rx="5"/>
<text x="375" y="69.5" text-anchor="middle">train model</text>
<rect class="bx" x="290" y="150" width="170" height="50" rx="5"/>
<text x="375" y="171.5" text-anchor="middle">predict</text>
<text class="s m" x="375" y="187.8" text-anchor="middle">unlabeled (large)</text>
<rect class="bxo" x="20" y="150" width="170" height="50" rx="5"/>
<text x="105" y="171.5" text-anchor="middle">keep confident</text>
<text class="s m" x="105" y="187.8" text-anchor="middle">pseudo-labels</text>
<line class="la" x1="190" y1="65" x2="288" y2="65" marker-end="url(#b0605h1)"/>
<line class="la" x1="375" y1="90" x2="375" y2="148" marker-end="url(#b0605h1)"/>
<line class="la" x1="290" y1="175" x2="192" y2="175" marker-end="url(#b0605h1)"/>
<line class="lo" x1="105" y1="150" x2="105" y2="92" marker-end="url(#b0605h2)"/>
<text class="s ok" x="112" y="126">add</text>
<text class="h" x="20" y="24">Self-training</text>
<rect class="bxw" x="20" y="236" width="440" height="64" rx="5"/>
<text class="s" x="240" y="255.8" text-anchor="middle">confident but wrong → added as truth</text>
<text class="s" x="240" y="271.8" text-anchor="middle">→ model trains on its own mistake</text>
<text class="s m" x="240" y="287.8" text-anchor="middle">fix: thresholds, sharpening, curriculum</text>
</svg>
<figcaption>Each round adds the model's own confident guesses; a confident mistake is learned again and again (confirmation bias).</figcaption>
</figure>

**Label propagation** uses graph-based approach that connects directly to spectral clustering. Build similarity graph over all data — labeled and unlabeled. Then let labels "flow" through edges to nearby unlabeled points. If labeled point has high similarity to unlabeled point, label propagates. Assumption: nearby points in feature space likely share labels — **smoothness assumption**. This is built into scikit-learn and works well when assumption holds.

Modern deep semi-supervised methods like **FixMatch** combine self-training with data augmentation. Idea: if you augment unlabeled image in two different ways, good model should predict same label for both. This **consistency regularization** gives training signal without labels. Combined with pseudo-labeling for high-confidence predictions, these methods reach strong performance with very few labels.

Interview version: "You have 100 labeled examples and 100,000 unlabeled examples. What do you do?" Strong answer walks through self-training or label propagation first (cheap, interpretable), then modern semi-supervised methods if deep learning infrastructure exists, and keeps confirmation bias risk in view.

## Interview Gotchas — The Things That Trip People Up

Close with traps that catch even experienced practitioners in interviews and production. These are not obscure trivia — these misunderstandings cause real bugs.

**t-SNE and UMAP clusters aren't real clusters.** These visualization algorithms optimize local structure preservation in two dimensions. Beautiful clusters in UMAP plot may not match meaningful groupings in original high-dimensional space. Teams build whole analyses on UMAP boundaries, then wonder why downstream classifier fails. Visualization showed what they wanted to see.

**PCA before clustering can destroy your signal.** PCA finds directions of maximum variance. Maximum variance does not mean maximum cluster separation. If two clusters overlap along highest-variance direction but separate along lower-variance direction, PCA might collapse exact dimension you need. This does not mean PCA is bad preprocessing for clustering — it often helps. But help is not guaranteed, and blind use is mistake.

**K-Means makes assumptions you never agreed to.** Spherical clusters. Equal sizes. Equal density. Features on same scale. If any assumption breaks, K-Means still runs, still converges, still returns centroids. It does not tell you output is nonsense. That silence makes it dangerous — algorithm does not fail loudly.

**Distance metrics change everything.** Euclidean distance and cosine distance can produce genuinely different clusters on same data. For text embeddings, cosine similarity is almost always right. For spatial data, Euclidean makes sense. For mixed-type data, Gower distance exists but brings its own issues. Distance metric may be most important decision in unsupervised learning, and people spend least time on it.

**Evaluating without labels is fundamentally ambiguous.** Silhouette score works for convex clusters but fails for non-convex ones. Elbow method makes you squint at plot and decide where elbow is — ask three people, get three answers. If you have even handful of labeled points, use them for validation. Unsupervised evaluation metrics are useful signals, not ground truth.

**Anomalies can form their own cluster.** If you have group of similar anomalies — say, coordinated fraud ring — clustering algorithm might find small but valid cluster instead of flagging outliers. That is why pure clustering and pure anomaly detection need different tools, even though people often mix them up.

These topics do not demand deep mastery right now. But each one maps to real scenario you will meet — in code reviews, legacy systems, interviews, room where someone names technique and expects nod. Now nod has real understanding behind it, not bluffing. If you need to go deeper, you know where rabbit hole starts.

## Recall
1. Why can a rule with 70% confidence still be weak, and which metric shows it?
2. Why is FP-Growth faster than Apriori on large data?
3. What are the four steps of BERTopic, and why does it beat LDA on short texts?
4. What does the bandwidth control in KDE, and why does KDE fail in high dimensions?
5. What does BIRCH store in each CF-tree leaf?
6. What does the fuzzifier m do in Fuzzy C-Means?
7. What is the main failure mode of self-training?
8. Why can PCA before clustering destroy your signal?

<details><summary>Answers</summary>

1. If the consequent is already common (beer bought by 65% of shoppers), 70% confidence barely beats the base rate. Lift = confidence / P(consequent) shows it: 0.7 / 0.65 ≈ 1.08, close to independence (lift = 1).
2. It compresses transactions into an FP-tree and mines patterns directly, without generating candidate itemsets and without many passes over the database.
3. Embed documents with a sentence-transformer, reduce with UMAP, cluster with HDBSCAN, describe clusters with c-TF-IDF. Semantic embeddings group synonyms, so short texts work even without much word co-occurrence signal.
4. The width of each bump: too narrow gives a spiky, overfit estimate; too wide smooths away structure. In high dimensions the bumps spread too thin, so the estimate becomes unreliable.
5. A clustering feature: number of points, linear sum and squared sum — enough to compute centroids and radii without keeping the points.
6. It sets how soft memberships are: as m approaches 1 it becomes hard K-Means; as m grows, memberships move toward equal. m = 2 is the usual default.
7. Confirmation bias: confident-but-wrong early predictions get added to the training set, so the model trains on its own mistakes and errors compound.
8. PCA keeps directions of maximum variance, not maximum cluster separation. If clusters separate only along a low-variance direction, PCA can drop exactly that direction.

</details>

## Related on BackpropBytes
- [138 — Truncated SVD — Extracting Signal from Sparse Chaos](../topics/138-truncated-svd-extracting-signal-from-sparse-chaos.html)
- [060 — Sparse Matrices — When Your Data is Mostly Nothing](../topics/060-sparse-matrices-when-your-data-is-mostly-nothing.html)
- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
- [08 NLP & Applications](../parts/08-nlp-applications.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
