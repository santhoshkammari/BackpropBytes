# Anomaly Detection

*Finding the weird stuff in your data*

## Idea
Bad cases are rare and keep changing, so we learn what "normal" looks like and flag what does not fit. This section goes from the one-line z-score to autoencoders, then to fair evaluation and life in production.

## Picture
```mermaid
flowchart LR
    accTitle: Anomaly Detection
    accDescr: Flowchart: Lots of normal data few anomalies; Learn normal; Z-score one feature; Mahalanobis correlated features; Isolation Forest short path = anomaly; LOF local density; ...
  A["Lots of normal data<br/>few anomalies"] --> B["Learn normal"]
  B --> C["Z-score<br/>one feature"]
  B --> D["Mahalanobis<br/>correlated features"]
  B --> E["Isolation Forest<br/>short path = anomaly"]
  B --> F["LOF<br/>local density"]
  B --> G["One-Class SVM<br/>kernel boundary"]
  B --> H["Autoencoder<br/>high reconstruction error"]
  C --> I["Score and threshold"]
  D --> I
  E --> I
  F --> I
  G --> I
  H --> I
  I --> J["Evaluate: PR-AUC, Precision at k"]
  J --> K["Production: drift, retrain, recalibrate"]
```

Anomaly detection fits poorly in supervised-learning box. No tidy train/test split, no clear loss function, no accuracy target. Still shows up in real work — manufacturing alerts, fraud pipelines, ML model health checks. Here comes dive.

Anomaly detection — also called outlier detection or novelty detection — identifies data points that deviate meaningfully from expected pattern. Field gained momentum in late 1990s and early 2000s because credit-card fraud, network intrusion, and industrial monitoring needed automated detection. Today it powers fraudulent-transaction detection, defective-product flagging, and sensor-drift detection in IoT systems.

## The Core Flip — Learning Normal to Find Abnormal

Most machine learning learns target: given features, predict label. Anomaly detection flips script. We learn what **normal** looks like, then flag points that do not fit. Reason: cannot collect all bad stuff. Fraudsters invent new tricks. Manufacturing defects appear in unseen forms. Sensor failures produce readings no engineer put in training set. Abnormal space is huge and shifting; normal space is more stable and well sampled.

Concrete example. Small factory has packaging machine with three temperature sensors — motor, sealing head, conveyor belt. Healthy day: motor near 70°C, sealing head near 150°C, conveyor near 35°C. We have thousands of hours of normal data. We have maybe two true overheating incidents in past year. Binary classifier with two positive examples fails. Model that memorizes shape of normal and screams on difference works.

Core idea: learn normal, flag different. This thread connects every method in this section, from one-line z-score to deep autoencoder. Keep it in mind. It's compass.

## Z-Score — The Simplest Detector

Z-score sits in every statistician's pocket. It measures how many standard deviations point lies from mean: **z = (x − μ) / σ**, where μ is mean and σ is standard deviation. z = 0 means reading sits at average. z = 3 means three standard deviations above. Classic rule: flag anything with |z| > 3 as anomalous.

Factory example. Motor-temperature sensor has five recent readings: 69, 71, 70, 72, 68. Mean is 70. Standard deviation is about 1.58. New reading 74 gives z = (74 − 70) / 1.58 ≈ 2.53 — elevated but within bounds. Reading 85 gives z ≈ 9.49 — far outside seen range. That one deserves alert.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Number line of motor temperatures. Five readings 68 to 72, mean 70, standard deviation 1.58. The band within 3 standard deviations runs from about 65.3 to 74.7. Reading 74 has z 2.53 and stays inside; reading 85 has z 9.49 and is flagged."><title>Number line of motor temperatures. Five readings 68 to 72, mean 70, standard deviation 1.58. The band within 3 standard deviations runs from about 65.3 to 74.7. Reading 74 has z 2.53 and stays inside; reading 85 has z 9.49 and is flagged.</title><desc>Inside the ±3σ band (65.3 to 74.7) is normal; 74 stays in at z = 2.53, 85 is far out at z = 9.49.</desc>
<text class="h" x="20" y="24">Motor sensor, °C</text>
<rect class="bxo" x="61.4" y="98" width="161.2" height="44"/>
<text class="s ok" x="142" y="90" text-anchor="middle">|z| ≤ 3: normal band</text>
<line class="ln" x1="40" y1="120" x2="448" y2="120"/>
<line class="ln" x1="40" y1="142" x2="40" y2="148"/>
<text class="s m" x="40" y="164" text-anchor="middle">64</text>
<line class="ln" x1="108" y1="142" x2="108" y2="148"/>
<text class="s m" x="108" y="164" text-anchor="middle">68</text>
<line class="ln" x1="176" y1="142" x2="176" y2="148"/>
<text class="s m" x="176" y="164" text-anchor="middle">72</text>
<line class="ln" x1="244" y1="142" x2="244" y2="148"/>
<text class="s m" x="244" y="164" text-anchor="middle">76</text>
<line class="ln" x1="312" y1="142" x2="312" y2="148"/>
<text class="s m" x="312" y="164" text-anchor="middle">80</text>
<line class="ln" x1="380" y1="142" x2="380" y2="148"/>
<text class="s m" x="380" y="164" text-anchor="middle">84</text>
<line class="ln" x1="448" y1="142" x2="448" y2="148"/>
<text class="s m" x="448" y="164" text-anchor="middle">88</text>
<circle class="fm" cx="108" cy="120" r="5"/>
<circle class="fm" cx="125" cy="120" r="5"/>
<circle class="fm" cx="142" cy="120" r="5"/>
<circle class="fm" cx="159" cy="120" r="5"/>
<circle class="fm" cx="176" cy="120" r="5"/>
<line class="ln dash" x1="142" y1="98" x2="142" y2="142"/>
<text class="s" x="142" y="64" text-anchor="middle">μ = 70</text>
<circle class="fa" cx="210" cy="120" r="6"/>
<text class="s ac" x="210" y="188" text-anchor="middle">74: z = 2.53</text>
<line class="la dash" x1="210" y1="128" x2="210" y2="174"/>
<circle class="fw" cx="397" cy="120" r="7"/>
<text class="s wa" x="397" y="90" text-anchor="middle">85: z = 9.49</text>
<text class="s wa" x="397" y="188" text-anchor="middle">alert</text>
<text class="s" x="20" y="224">z = (x − μ) / σ, with σ = 1.58</text>
<text class="s m" x="20" y="242">from readings 69, 71, 70, 72, 68</text>
</svg>
<figcaption>Inside the ±3σ band (65.3 to 74.7) is normal; 74 stays in at z = 2.53, 85 is far out at z = 9.49.</figcaption>
</figure>

Z-score is univariate. It looks at one feature at time. It also assumes data is roughly Gaussian. If sensor readings are skewed or heavy-tailed, ±3 threshold misfires — too many false alarms or missed anomalies. Still, for quick sanity check on one well-behaved measurement, nothing beats it for simplicity and interpretability.

#### 💡 When z-scores break

Multiple modes break z-scores. Mean and standard deviation stop being useful summaries. Reading between two humps can get low z-score even when region holds no real data. For multimodal data, use density-based methods farther down page.

## Mahalanobis Distance — Handling Correlated Features

Here z-score breaks. Factory has three sensors, not one. Motor temperature and sealing-head temperature are correlated because both share heating element. Z-score checks each sensor alone, so 78°C on motor and 160°C on sealing head may look only mildly high. Combination can still be danger sign — motor unusually cool relative to sealing head. We need distance measure that follows shape and orientation of data cloud, not one that isolates each dimension.

Mahalanobis distance does this. Formula:

**D(x) = √( (x − μ)ᵀΣ⁻¹ (x − μ) )**

Piece breakdown. **x** is point we score — vector of three sensor readings. **μ** is mean vector, one average per sensor. **Σ** is covariance matrix; it captures how much each sensor varies and how sensors vary *together*. **Σ⁻¹** is inverse; it effectively "un-correlates" features. **(x − μ)ᵀ** turns column vector into row so matrix multiplication works. Square root brings result back to distance units.

Intuition matters. Imagine normal data as elongated ellipse in 2D — cigar tilted 45 degrees. Euclidean distance, or independent z-scores, draws circles around center, so tip-of-cigar point looks as far away as point far off to side. Tip point is normal. Mahalanobis distance draws ellipses that match actual data shape. Tip gets small distance. Side point gets large distance. Same idea: measure "how many standard deviations away" along data's natural axes, not coordinate axes.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A data cloud shaped like a cigar tilted 45 degrees. A Euclidean circle around the center passes through tip point T and side point S, so both look equally far. The Mahalanobis ellipse follows the cloud: T is inside, S is far outside."><title>A data cloud shaped like a cigar tilted 45 degrees. A Euclidean circle around the center passes through tip point T and side point S, so both look equally far. The Mahalanobis ellipse follows the cloud: T is inside, S is far outside.</title><desc>Same Euclidean distance, very different Mahalanobis distance: the ellipse follows the shape of normal data.</desc>
<circle class="fm" cx="227.4" cy="96" r="2.5"/>
<circle class="fm" cx="187.2" cy="170.6" r="2.5"/>
<circle class="fm" cx="163.2" cy="172.1" r="2.5"/>
<circle class="fm" cx="171.9" cy="167.5" r="2.5"/>
<circle class="fm" cx="172.1" cy="165.1" r="2.5"/>
<circle class="fm" cx="118.8" cy="198" r="2.5"/>
<circle class="fm" cx="187.1" cy="117.3" r="2.5"/>
<circle class="fm" cx="174.7" cy="161.3" r="2.5"/>
<circle class="fm" cx="163" cy="190.1" r="2.5"/>
<circle class="fm" cx="211.6" cy="134.9" r="2.5"/>
<circle class="fm" cx="131.3" cy="201.8" r="2.5"/>
<circle class="fm" cx="218.7" cy="107.8" r="2.5"/>
<circle class="fm" cx="140.6" cy="200.1" r="2.5"/>
<circle class="fm" cx="192.4" cy="140" r="2.5"/>
<circle class="fm" cx="145.6" cy="187.8" r="2.5"/>
<circle class="fm" cx="180.5" cy="120" r="2.5"/>
<circle class="fm" cx="132.5" cy="206.9" r="2.5"/>
<circle class="fm" cx="160.8" cy="205.3" r="2.5"/>
<circle class="fm" cx="146.3" cy="199" r="2.5"/>
<circle class="fm" cx="209.1" cy="122.8" r="2.5"/>
<circle class="fm" cx="110.1" cy="210.3" r="2.5"/>
<circle class="fm" cx="170.9" cy="185.1" r="2.5"/>
<circle class="fm" cx="154.1" cy="184.6" r="2.5"/>
<circle class="fm" cx="140.1" cy="189.4" r="2.5"/>
<circle class="fm" cx="95.7" cy="238.3" r="2.5"/>
<circle class="fm" cx="198" cy="119.2" r="2.5"/>
<circle class="fm" cx="199.3" cy="114" r="2.5"/>
<circle class="fm" cx="228.8" cy="117.9" r="2.5"/>
<circle class="fm" cx="212.6" cy="145.2" r="2.5"/>
<circle class="fm" cx="163.8" cy="194.8" r="2.5"/>
<circle class="fm" cx="195.6" cy="114.5" r="2.5"/>
<circle class="fm" cx="150" cy="153.4" r="2.5"/>
<circle class="fm" cx="146" cy="181.8" r="2.5"/>
<circle class="fm" cx="183.1" cy="162.8" r="2.5"/>
<circle class="fm" cx="170.4" cy="130.7" r="2.5"/>
<circle class="fm" cx="128.5" cy="188.1" r="2.5"/>
<circle class="fm" cx="151.5" cy="152" r="2.5"/>
<circle class="fm" cx="181.4" cy="138.5" r="2.5"/>
<circle class="fm" cx="190" cy="136.3" r="2.5"/>
<circle class="fm" cx="112.2" cy="197" r="2.5"/>
<circle class="fm" cx="121.7" cy="204.7" r="2.5"/>
<circle class="fm" cx="197.1" cy="145.4" r="2.5"/>
<circle class="fm" cx="166.2" cy="146.4" r="2.5"/>
<circle class="fm" cx="175.8" cy="167.5" r="2.5"/>
<circle class="fm" cx="153.8" cy="183.9" r="2.5"/>
<circle class="fm" cx="134.6" cy="189.8" r="2.5"/>
<circle class="fm" cx="151.3" cy="180.3" r="2.5"/>
<circle class="fm" cx="199.4" cy="143.3" r="2.5"/>
<circle class="fm" cx="143.7" cy="154.1" r="2.5"/>
<circle class="fm" cx="209.3" cy="140" r="2.5"/>
<circle class="fm" cx="163.1" cy="158.5" r="2.5"/>
<circle class="fm" cx="210.8" cy="117" r="2.5"/>
<circle class="fm" cx="157.4" cy="183.5" r="2.5"/>
<circle class="fm" cx="189.6" cy="135.8" r="2.5"/>
<circle class="fm" cx="153.9" cy="178.9" r="2.5"/>
<circle class="fm" cx="150.5" cy="168.7" r="2.5"/>
<circle class="fm" cx="142.9" cy="179.8" r="2.5"/>
<circle class="fm" cx="195.3" cy="127.5" r="2.5"/>
<circle class="fm" cx="131.6" cy="178.3" r="2.5"/>
<ellipse class="la" cx="170" cy="160" rx="120" ry="26" transform="rotate(-45 170 160)"/>
<circle class="ln dash" cx="170" cy="160" r="80"/>
<circle class="fo" cx="226.6" cy="103.4" r="6"/>
<circle class="fw" cx="226.6" cy="216.6" r="6"/>
<line class="lo" x1="232.6" y1="105.4" x2="262.6" y2="109.4"/>
<text class="s ok" x="266.6" y="113.4">T (tip)</text>
<text class="s wa" x="236.6" y="230.6">S (side)</text>
<circle class="fa" cx="170" cy="160" r="3.5"/>
<text class="s m" x="330" y="60">dashed circle:</text>
<text class="s m" x="330" y="78">Euclidean</text>
<text class="s m" x="330" y="96">T and S equal</text>
<text class="s ac" x="330" y="140">ellipse:</text>
<text class="s ac" x="330" y="158">Mahalanobis</text>
<text class="s ok" x="330" y="182">T: small</text>
<text class="s wa" x="330" y="200">S: large</text>
<text class="h" x="20" y="24">D(x) = √((x − μ)ᵀ Σ⁻¹ (x − μ))</text>
</svg>
<figcaption>Same Euclidean distance, very different Mahalanobis distance: the ellipse follows the shape of normal data.</figcaption>
</figure>

Practical gotcha. Estimating covariance matrix Σ needs enough data for number of features. If training data contains outliers, those outliers drag covariance toward themselves and look less anomalous. Chicken-and-egg problem. Fix: **Minimum Covariance Determinant (MCD)**, robust estimator that finds subset of points — typically 50–75% of data — whose covariance matrix has smallest determinant, effectively ignoring extreme points when computing covariance. Scikit-learn provides this via `sklearn.covariance.MinCovDet`.

## Isolation Forest — The Workhorse

Statistical methods start journey, but real data breaks distributional assumptions. We want tool with no shape assumptions and easy handling for fifty features or three. Isolation Forest, published by Liu, Ting, and Zhou in 2008, fits job. Industry uses it as default first anomaly detector for good reason.

### Random Chopping: The Core Intuition

Core intuition: random chopping. Whole log needs many chops; small twig gets isolated fast. Anomalies are twigs. Normal points are log chunks. Number of random chops needed to isolate point becomes anomaly score.

More precise view. Isolation Forest builds ensemble of **isolation trees**. Each tree repeatedly picks random feature and random split value between current minimum and maximum, then partitions data. Process stops when each point sits alone in leaf or tree hits maximum depth. Point isolated after few splits has short **path length**. Point inside dense cluster needs many splits and gets long path length.

### A Tiny Walk-Through

Tiny example. Six 2D points: five in tight cluster around (5, 5), one outlier at (−3, 8). Build one isolation tree. First split: feature x₁, split value 1.0. Outlier goes left alone. Path length: 1. Normal points go right and need several more splits, giving path lengths of 3–5. Average across many trees. Outlier keeps shortest path.

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="Left: five points near 5,5 and one outlier at minus 3, 8. A random split at x1 equal 1.0 separates the outlier. Right: the tree; the outlier lands in a leaf at depth 1, while the normal points need 3 to 5 splits."><title>Left: five points near 5,5 and one outlier at minus 3, 8. A random split at x1 equal 1.0 separates the outlier. Right: the tree; the outlier lands in a leaf at depth 1, while the normal points need 3 to 5 splits.</title><desc>One random cut isolates the outlier at depth 1; the clustered points need 3 to 5 cuts each.</desc>
<defs><marker id="b0603c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0603c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="ln" x1="30" y1="250" x2="210" y2="250"/>
<line class="ln" x1="30" y1="250" x2="30" y2="80"/>
<text class="s m" x="210" y="268" text-anchor="end">x₁</text>
<text class="s m" x="36" y="88">x₂</text>
<circle class="fa" cx="192" cy="160" r="4"/>
<circle class="fa" cx="199.2" cy="154.6" r="4"/>
<circle class="fa" cx="184.8" cy="163.6" r="4"/>
<circle class="fa" cx="195.6" cy="169" r="4"/>
<circle class="fa" cx="188.4" cy="151" r="4"/>
<circle class="fw" cx="48" cy="106" r="5"/>
<text class="s wa" x="57" y="110">(−3, 8)</text>
<line class="lw dash" x1="120" y1="80" x2="120" y2="250"/>
<text class="s wa" x="124" y="74" text-anchor="middle">x₁ = 1.0</text>
<text class="s m" x="192" y="190" text-anchor="middle">(5, 5)</text>
<rect class="bxa" x="300" y="40" width="120" height="34" rx="5"/>
<text class="s" x="360" y="60.8" text-anchor="middle">x₁ &lt; 1.0 ?</text>
<rect class="bxw" x="250" y="120" width="84" height="34" rx="5"/>
<text class="s" x="292" y="140.8" text-anchor="middle">outlier</text>
<rect class="bx" x="370" y="120" width="84" height="34" rx="5"/>
<text class="s" x="412" y="140.8" text-anchor="middle">5 points</text>
<line class="lw" x1="330" y1="74" x2="301.1" y2="116.3" marker-end="url(#b0603c1)"/>
<line class="la" x1="390" y1="74" x2="404.4" y2="116.1" marker-end="url(#b0603c2)"/>
<text class="s m" x="306" y="96" text-anchor="end">yes</text>
<text class="s m" x="404" y="96">no</text>
<text class="s wa" x="292" y="176" text-anchor="middle">depth 1</text>
<path class="ln dash" d="M412,154 L392,184 M412,154 L432,184 M432,184 L418,214 M432,184 L446,214"/>
<text class="s ac" x="412" y="236" text-anchor="middle">depth 3–5</text>
<text class="s" x="20" y="292">Short path = easy to isolate = anomaly.</text>
</svg>
<figcaption>One random cut isolates the outlier at depth 1; the clustered points need 3 to 5 cuts each.</figcaption>
</figure>

### The Scoring Formula

Raw path lengths become score between 0 and 1:

**s(x, n) = 2^(−E(h(x)) / c(n))**

Score pieces. **E(h(x))** is average path length of point x across forest. **c(n)** is average path length of unsuccessful search in Binary Search Tree (BST) with n points; it normalizes scores across dataset sizes. s near 1 means very short paths and likely anomaly. s near 0.5 means average path length and blended-in point. Scores near 0 mean points deeper than average and solidly normal. BST normalization stays because it gives well-calibrated scores across very different datasets.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Curve of the anomaly score s equals 2 to the power minus E of h over c of n. Path ratio 0 gives s 1, ratio 1 gives 0.5, ratio 2 gives 0.25. Short paths give scores near 1, average paths give 0.5, long paths give scores near 0."><title>Curve of the anomaly score s equals 2 to the power minus E of h over c of n. Path ratio 0 gives s 1, ratio 1 gives 0.5, ratio 2 gives 0.25. Short paths give scores near 1, average paths give 0.5, long paths give scores near 0.</title><desc>Divide the average path by c(n): shorter than average pushes s toward 1 (anomaly), longer pushes it toward 0.</desc>
<line class="ln" x1="70" y1="220" x2="440" y2="220"/>
<line class="ln" x1="70" y1="220" x2="70" y2="40"/>
<text class="h" x="20" y="24">s = 2^(−E(h(x)) / c(n))</text>
<text class="s m" x="70" y="238" text-anchor="middle">0</text>
<text class="s m" x="190" y="238" text-anchor="middle">1</text>
<text class="s m" x="310" y="238" text-anchor="middle">2</text>
<text class="s m" x="430" y="238" text-anchor="middle">3</text>
<text class="s m" x="440" y="258" text-anchor="end">E(h) / c(n)</text>
<text class="s m" x="62" y="54" text-anchor="end">1</text>
<text class="s m" x="62" y="139" text-anchor="end">0.5</text>
<path class="la" d="M70,50 L73.6,53.5 L77.3,57 L80.9,60.4 L84.5,63.7 L88.2,66.9 L91.8,70.1 L95.5,73.2 L99.1,76.3 L102.7,79.3 L106.4,82.2 L110,85.1 L113.6,87.9 L117.3,90.6 L120.9,93.3 L124.5,95.9 L128.2,98.5 L131.8,101 L135.5,103.5 L139.1,105.9 L142.7,108.3 L146.4,110.6 L150,112.9 L153.6,115.1 L157.3,117.3 L160.9,119.4 L164.5,121.5 L168.2,123.6 L171.8,125.6 L175.5,127.5 L179.1,129.5 L182.7,131.4 L186.4,133.2 L190,135 L193.6,136.8 L197.3,138.5 L200.9,140.2 L204.5,141.8 L208.2,143.5 L211.8,145.1 L215.5,146.6 L219.1,148.1 L222.7,149.6 L226.4,151.1 L230,152.5 L233.6,153.9 L237.3,155.3 L240.9,156.7 L244.5,158 L248.2,159.3 L251.8,160.5 L255.5,161.8 L259.1,163 L262.7,164.2 L266.4,165.3 L270,166.5 L273.6,167.6 L277.3,168.7 L280.9,169.7 L284.5,170.8 L288.2,171.8 L291.8,172.8 L295.5,173.8 L299.1,174.7 L302.7,175.7 L306.4,176.6 L310,177.5 L313.6,178.4 L317.3,179.2 L320.9,180.1 L324.5,180.9 L328.2,181.7 L331.8,182.5 L335.5,183.3 L339.1,184.1 L342.7,184.8 L346.4,185.6 L350,186.3 L353.6,187 L357.3,187.7 L360.9,188.3 L364.5,189 L368.2,189.6 L371.8,190.3 L375.5,190.9 L379.1,191.5 L382.7,192.1 L386.4,192.7 L390,193.2 L393.6,193.8 L397.3,194.3 L400.9,194.9 L404.5,195.4 L408.2,195.9 L411.8,196.4 L415.5,196.9 L419.1,197.4 L422.7,197.8 L426.4,198.3 L430,198.8"/>
<line class="gr" x1="70" y1="135" x2="190" y2="135"/>
<line class="gr" x1="190" y1="135" x2="190" y2="220"/>
<circle class="fw" cx="70" cy="50" r="5"/>
<circle class="fa" cx="190" cy="135" r="5"/>
<circle class="fo" cx="382" cy="192" r="5"/>
<text class="s wa" x="84" y="54">short path: anomaly</text>
<text class="s ac" x="202" y="127">average: 0.5, blends in</text>
<text class="s ok" x="382" y="176" text-anchor="middle">long: normal</text>
</svg>
<figcaption>Divide the average path by c(n): shorter than average pushes s toward 1 (anomaly), longer pushes it toward 0.</figcaption>
</figure>

### The contamination Parameter — The One Knob That Matters

Key knob: `contamination`. In scikit-learn `IsolationForest`, it tells model what fraction of training data you believe is anomalous. It shifts decision threshold on internal anomaly scores: too high flags normal points, too low misses real anomalies. Use domain knowledge. If fraud is about 0.1% of transactions, set `contamination=0.001`. If you do not know, set `contamination="auto"` and work with raw `decision_function` scores, then choose threshold from cost of false positives vs missed detections.

Factory data goes through it now.

```python
import numpy as np
from sklearn.ensemble import IsolationForest

# Five normal readings from 3 sensors: [motor, sealing_head, conveyor]
X_normal = np.array([
    [70, 150, 35],
    [69, 148, 34],
    [71, 152, 36],
    [70, 149, 35],
    [72, 151, 34],
])
# Simulate more normal data by adding small noise
rng = np.random.RandomState(42)
X_train = X_normal[rng.choice(5, size=200)] + rng.normal(0, 1.5, (200, 3))

# New readings to score — one normal, one suspicious
X_test = np.array([
    [71, 150, 35],   # looks perfectly normal
    [85, 140, 50],   # motor and conveyor running hot, sealing head cool
])

iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
iso.fit(X_train)

scores = iso.decision_function(X_test)  # higher = more normal
preds = iso.predict(X_test)             # 1 = normal, -1 = anomaly
for i, (s, p) in enumerate(zip(scores, preds)):
    label = "normal" if p == 1 else "ANOMALY"
    print(f"Reading {i}: score={s:.3f}  → {label}")
```

First reading scores positive; it sits well inside normal cloud. Second reading has hot motor, cool sealing head, and warm conveyor, so score goes negative and detector flags it. Two hundred trees and one `fit` call give working detector.

#### 💡 Extended Isolation Forest

Classic Isolation Forest uses one-axis splits, so decision boundaries are axis-aligned. Bias appears when anomalies lie along diagonal directions in feature space. **Extended Isolation Forest** (Hariri et al., 2019) uses random hyperplane cuts instead, so it captures anomalies in any orientation better. PyPI package `eif` provides implementation.

## Local Outlier Factor — Density-Aware Detection

Isolation Forest is powerful, but blind spot exists: it applies same suspicion across whole feature space. Normal data can live in clusters with very different densities. Factory may have daytime mode with tight cluster and nighttime "low-power" mode with wider spread. Point between clusters may not get short isolation path, but region still has no real data. Need density-aware method.

This is **Local Outlier Factor (LOF)**. Use **neighborhood watch** intuition. Each data point is house. LOF asks: "Is this house's neighborhood as densely populated as its neighbors' neighborhoods?" If nearby streets are crowded but your immediate area is empty, you stand out — even if city center is close.

### The Mechanics, Step by Step

LOF uses three layers. First, find **k nearest neighbors** for each point, usually k = 10–50. Next, compute **reachability distance** from A to B: max(actual distance A→B, B's k-distance). This prevents tiny distances inside very tight clusters and smooths local density estimate.

Next, compute **Local Reachability Density (LRD)** of each point: inverse of average reachability distance to its k neighbors. High LRD means dense neighborhood. Low LRD means spread-out neighbors. Finally, compute **LOF score**: average ratio of neighbors' LRDs to point's own LRD. Score near 1.0 means density matches neighbors; point fits in. Score well above 1.0 means local neighborhood is much sparser than neighbors' neighborhoods; point stands out.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A dense cluster and a sparse cluster. Point P sits in the empty gap next to the dense cluster: its neighbors have high local density and P has low density, so LOF is much greater than 1. Point Q inside the sparse cluster has neighbors of similar density, so LOF is about 1."><title>A dense cluster and a sparse cluster. Point P sits in the empty gap next to the dense cluster: its neighbors have high local density and P has low density, so LOF is much greater than 1. Point Q inside the sparse cluster has neighbors of similar density, so LOF is about 1.</title><desc>LOF compares a point's density with its neighbors' density: P is sparse next to a dense crowd, so it stands out; Q is sparse among sparse, so it fits.</desc>
<circle class="fa" cx="128.6" cy="144.9" r="3"/>
<circle class="fa" cx="110.4" cy="154.5" r="3"/>
<circle class="fa" cx="101.3" cy="150" r="3"/>
<circle class="fa" cx="110" cy="130.7" r="3"/>
<circle class="fa" cx="121.2" cy="156.6" r="3"/>
<circle class="fa" cx="103.1" cy="148.1" r="3"/>
<circle class="fa" cx="115.6" cy="147.1" r="3"/>
<circle class="fa" cx="107.3" cy="134" r="3"/>
<circle class="fa" cx="116.1" cy="151.4" r="3"/>
<circle class="fa" cx="113" cy="133.2" r="3"/>
<circle class="fa" cx="128.2" cy="151.7" r="3"/>
<circle class="fa" cx="105.7" cy="172.3" r="3"/>
<circle class="fa" cx="109.5" cy="134" r="3"/>
<circle class="fa" cx="105.5" cy="124.8" r="3"/>
<circle class="fa" cx="121.5" cy="145.4" r="3"/>
<circle class="fa" cx="101.8" cy="161.8" r="3"/>
<circle class="fa" cx="91.8" cy="155.9" r="3"/>
<circle class="fa" cx="87.3" cy="142.7" r="3"/>
<circle class="fa" cx="96.8" cy="166.1" r="3"/>
<circle class="fa" cx="129.4" cy="146.4" r="3"/>
<circle class="fa" cx="119.2" cy="148" r="3"/>
<circle class="fa" cx="116.2" cy="141.7" r="3"/>
<circle class="fo" cx="291.9" cy="88.7" r="3.5"/>
<circle class="fo" cx="363" cy="226.4" r="3.5"/>
<circle class="fo" cx="359.2" cy="132.2" r="3.5"/>
<circle class="fo" cx="415" cy="158.1" r="3.5"/>
<circle class="fo" cx="353.4" cy="158.6" r="3.5"/>
<circle class="fo" cx="345.5" cy="139.5" r="3.5"/>
<circle class="fo" cx="301.2" cy="167.1" r="3.5"/>
<circle class="fo" cx="346.8" cy="190.6" r="3.5"/>
<circle class="fo" cx="337.5" cy="85.2" r="3.5"/>
<circle class="fo" cx="346.6" cy="207.8" r="3.5"/>
<circle class="fo" cx="337" cy="119.7" r="3.5"/>
<circle class="fo" cx="309.4" cy="114.3" r="3.5"/>
<circle class="fw" cx="168" cy="118" r="6"/>
<text class="s wa" x="178" y="112">P</text>
<line class="lw dash" x1="168" y1="118" x2="128.6" y2="144.9"/>
<line class="lw dash" x1="168" y1="118" x2="129.4" y2="146.4"/>
<line class="lw dash" x1="168" y1="118" x2="128.2" y2="151.7"/>
<circle class="bxo" cx="353.4" cy="158.6" r="6"/>
<text class="s ok" x="363.4" y="150.6">Q</text>
<text class="s ac" x="110" y="40" text-anchor="middle">dense: high LRD</text>
<text class="s ok" x="350" y="40" text-anchor="middle">sparse: low LRD</text>
<text class="s" x="20" y="236">LOF = mean LRD of neighbors / own LRD</text>
<text class="s wa" x="20" y="262">P: neighbors dense, P sparse → LOF ≫ 1</text>
<text class="s ok" x="20" y="284">Q: same density as neighbors → LOF ≈ 1</text>
</svg>
<figcaption>LOF compares a point's density with its neighbors' density: P is sparse next to a dense crowd, so it stands out; Q is sparse among sparse, so it fits.</figcaption>
</figure>

```python
from sklearn.neighbors import LocalOutlierFactor

# Same factory data as before
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.05,
    novelty=False  # scoring the training data itself
)
lof_preds = lof.fit_predict(X_train)
lof_scores = lof.negative_outlier_factor_  # more negative = more anomalous

n_anomalies = (lof_preds == -1).sum()
print(f"LOF flagged {n_anomalies} points out of {len(X_train)}")
```

Code scores every point in training set. Points deep inside dense regions get scores close to −1, which scikit-learn confusingly treats as normal. Points in sparse regions get much more negative scores.

#### ⚙️ novelty=True vs novelty=False

With `novelty=False`, LOF runs in **transductive** mode and scores training data itself. Call `fit_predict`; get label for every training point. With `novelty=True`, LOF runs in **inductive** mode. Train on clean data, then call `predict` on new unseen points. Production usually wants this: train on yesterday's known-good sensor readings, then score today's stream.

LOF shines on clusters with different densities. That is exactly where Isolation Forest struggles. Cost exists. Distance computations degrade in high dimensions — "curse of dimensionality" — and naive implementation is O(n²) in memory and time without spatial indexing. Beyond about 100K points, use approximate nearest neighbors or choose different method.

## One-Class SVM — A Boundary in Kernel Space

One-Class SVM takes different path. Instead of distances, densities, or path lengths, it learns **decision boundary** that wraps around normal data. Points outside boundary are anomalous.

Mechanics borrow from classic Support Vector Machine. Algorithm maps data into high-dimensional space with **kernel function**, usually Radial Basis Function or RBF kernel, then finds hyperplane that separates data from origin with maximum margin. Key parameter is **ν (nu)**. It controls trade-off: `nu=0.05` allows up to 5% of training points outside boundary. It is also upper bound on outlier fraction and lower bound on support-vector fraction.

One-Class SVM works on small, clean datasets with sharp boundary between normal and abnormal. Training cost scales between O(n²) and O(n³), so method becomes impractical past about 10,000 points. For larger data, Isolation Forest is almost always better. Literature and legacy codebases still use One-Class SVM, and some niche cases — small sensor datasets with very clean training data — still fit it well.

## Autoencoders — The Photocopier That Catches Imposters

Autoencoder intuition. Train photocopier only on cat pictures. Cat photos reconstruct well — whiskers, ears, tails. Feed dog photo. Output looks wrong: blurry ears, curled tail, wrong snout. **Reconstruction error** goes high. High error becomes anomaly signal.

An **autoencoder** is neural network trained to reconstruct its own input. Encoder compresses input into low-dimensional **latent representation**; decoder reconstructs original input from bottleneck. Train on normal data. Network learns patterns of normality in bottleneck. At inference time, normal inputs reconstruct with low error, while anomalous inputs — patterns unseen during training — reconstruct poorly and produce high error.

Threshold setting is hard. One approach: compute reconstruction errors on validation set of known-normal data, then set threshold at 95th or 99th percentile. Another: use handful of known anomalies for calibration. Strong starting point: plot reconstruction-error distribution and look for natural gap between normal and anomalous regions. Human judgment still matters.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Autoencoder: input x goes through the encoder to a small bottleneck and the decoder gives x hat. Error is the gap between x and x hat. Below, a histogram of errors on known-normal data with a threshold at the 99th percentile; an anomaly has error far to the right."><title>Autoencoder: input x goes through the encoder to a small bottleneck and the decoder gives x hat. Error is the gap between x and x hat. Below, a histogram of errors on known-normal data with a threshold at the 99th percentile; an anomaly has error far to the right.</title><desc>Trained on normal data only, the network copies normal inputs well; a big reconstruction error past the percentile threshold is the alarm.</desc>
<rect class="bx" x="20" y="40" width="70" height="90" rx="5"/>
<text x="55" y="81.5" text-anchor="middle">x</text>
<text class="s m" x="55" y="97.8" text-anchor="middle">input</text>
<path class="la" d="M100,40 L170,65 L170,105 L100,130 Z"/>
<text class="s m" x="135" y="150" text-anchor="middle">encoder</text>
<rect class="bxa" x="180" y="65" width="44" height="40" rx="5"/>
<text x="202" y="89.5" text-anchor="middle">z</text>
<text class="s ac" x="202" y="124" text-anchor="middle">bottleneck</text>
<path class="la" d="M234,65 L304,40 L304,130 L234,105 Z"/>
<text class="s m" x="269" y="150" text-anchor="middle">decoder</text>
<rect class="bx" x="314" y="40" width="70" height="90" rx="5"/>
<text x="349" y="81.5" text-anchor="middle">x̂</text>
<text class="s m" x="349" y="97.8" text-anchor="middle">output</text>
<text class="s" x="400" y="74">error =</text>
<text class="s" x="400" y="92">‖x − x̂‖²</text>
<text class="h" x="20" y="24">Copy the input through a narrow middle</text>
<line class="ln" x1="40" y1="290" x2="460" y2="290"/>
<rect class="bxo" x="44" y="282" width="20" height="8"/>
<rect class="bxo" x="66" y="264" width="20" height="26"/>
<rect class="bxo" x="88" y="246" width="20" height="44"/>
<rect class="bxo" x="110" y="238" width="20" height="52"/>
<rect class="bxo" x="132" y="244" width="20" height="46"/>
<rect class="bxo" x="154" y="256" width="20" height="34"/>
<rect class="bxo" x="176" y="268" width="20" height="22"/>
<rect class="bxo" x="198" y="277" width="20" height="13"/>
<rect class="bxo" x="220" y="283" width="20" height="7"/>
<rect class="bxo" x="242" y="286" width="20" height="4"/>
<rect class="bxo" x="264" y="288" width="20" height="2"/>
<line class="lw dash" x1="255.2" y1="190" x2="255.2" y2="290"/>
<text class="s wa" x="261.2" y="202">99th percentile</text>
<text class="s wa" x="261.2" y="218">of normal errors</text>
<rect class="bxw" x="420" y="280" width="16" height="10"/>
<text class="s wa" x="428" y="272" text-anchor="middle">anomaly</text>
<text class="s ok" x="100" y="200">normal errors</text>
<text class="s m" x="460" y="310" text-anchor="end">reconstruction error</text>
</svg>
<figcaption>Trained on normal data only, the network copies normal inputs well; a big reconstruction error past the percentile threshold is the alarm.</figcaption>
</figure>

Two variants matter. **LSTM autoencoders** use Long Short-Term Memory recurrent layers in encoder and decoder, so they fit time-series anomaly detection well — exactly what factory sensors produce. They reconstruct windows of sequential readings, catching unusual temporal patterns instead of only unusual single values. **Variational Autoencoders (VAEs)** add probabilistic view: each input maps to distribution in latent space, not single point. That gives natural anomaly score — reconstruction probability — instead of raw error, which can be easier to calibrate.

## Evaluation — Why This Is Harder Than Classification

Evaluation is harder than classification. Core reason: anomalies are rare, often below 1% of data. This rarity breaks evaluation tools built for balanced classification.

### The Accuracy Trap

Accuracy is trap. Model that predicts "normal" for every input can reach 99.97% accuracy on credit-card fraud data. Number is useless. It says nothing about finding 0.03% that matters. Use metrics that focus on rare positives.

### PR-AUC over ROC-AUC

**ROC-AUC** measures trade-off between true positive rate and false positive rate. Balanced classification uses it often, but anomaly detection suffers from it. When positive class is tiny, even mediocre model can keep false positive rate low in relative terms and inflate ROC-AUC. Model that catches 50% of frauds while flagging 1% of normal transactions looks good on ROC-AUC. In operations, 1% of million normal transactions means 10,000 false alarms. Terrible result.

**PR-AUC** is more honest. Precision asks: "Of flagged points, how many are real anomalies?" Recall asks: "Of real anomalies, how many did model catch?" PR curve plots precision against recall across thresholds, and area under curve penalizes many false positives. When anomaly rate is below 1%, PR-AUC gives more realistic picture of real-world performance.

### Precision@k — The Operational Metric

Operational teams care about top alerts, not whole ranking. Fraud team that can review 200 alerts per day needs quality in top 200. **Precision@k** asks: of k most anomalous points, how many are truly anomalous? If 180 of top 200 are real, Precision@200 is 0.9 and team wins. If only 40 are real, team wastes 80% of time no matter what PR-AUC says.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: a model that flags 1 percent of 1,000,000 normal transactions creates 10,000 false alarms, though its false positive rate looks small. Bottom: two teams review the top 200 alerts; 180 real gives precision at 200 of 0.9, 40 real gives 0.2."><title>Top: a model that flags 1 percent of 1,000,000 normal transactions creates 10,000 false alarms, though its false positive rate looks small. Bottom: two teams review the top 200 alerts; 180 real gives precision at 200 of 0.9, 40 real gives 0.2.</title><desc>A small false positive rate can still bury the team; Precision@k scores just the alerts people can review.</desc>
<text class="h" x="20" y="24">Why ROC-AUC flatters</text>
<rect class="bx" x="20" y="40" width="440" height="22"/>
<rect class="bxw" x="20" y="40" width="4.4" height="22"/>
<text class="s wa" x="20" y="82">1% of 1,000,000 normal = 10,000 false alarms</text>
<text class="s m" x="20" y="100">FPR 1% looks fine; the queue does not.</text>
<line class="gr" x1="20" y1="122" x2="460" y2="122"/>
<text class="h" x="20" y="150">Precision@200 (team reviews 200 a day)</text>
<rect class="bxo" x="20" y="166" width="396" height="26"/>
<rect class="bxw" x="416" y="166" width="44" height="26"/>
<text class="s ok" x="20" y="210">180 real of 200 → 0.9: team wins</text>
<rect class="bxo" x="20" y="236" width="88" height="26"/>
<rect class="bxw" x="108" y="236" width="352" height="26"/>
<text class="s wa" x="20" y="280">40 real of 200 → 0.2: 80% wasted</text>
<rect class="bxo" x="20" y="300" width="14" height="12"/>
<text class="s" x="40" y="311">real anomaly</text>
<rect class="bxw" x="160" y="300" width="14" height="12"/>
<text class="s" x="180" y="311">false alarm</text>
</svg>
<figcaption>A small false positive rate can still bury the team; Precision@k scores just the alerts people can review.</figcaption>
</figure>

#### 🎯 A practical guideline

Practical rule. Report PR-AUC during development for model comparison. Report Precision@k for stakeholders, with k matching daily review capacity or operational budget. Together they cover model selection and operational readiness.

## Production Reality — Drift, Thresholds, and Retraining

Notebook success is easy. Six months of production success is different challenge. Gap between them kills most projects.

### Concept Drift

Normal changes over time. Factory machine runs cooler in winter and hotter in summer. Fraud model trained on last year's attacks misses this year's schemes. This is **concept drift**: statistical properties shift, and old anomalies can become new normal, or reverse. If you ignore drift, precision degrades until detector misses real anomalies or floods team with false alarms.

### Retraining Strategies

Common strategy: periodic retraining on sliding window of recent data — example, retrain weekly on last 30 days. Works when drift is gradual. Faster drift may need daily retraining or online learning updates. Hard part: keep retraining data clean. Burst of undetected anomalies can contaminate window, and model learns them as normal. Some teams keep human-reviewed "gold standard" dataset updated less often but with higher confidence.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Timeline over 12 months. The typical anomaly score drifts upward while a fixed threshold stays flat, so the alert rate changes by itself. A 30-day window slides forward each week and the model is retrained on it."><title>Timeline over 12 months. The typical anomaly score drifts upward while a fixed threshold stays flat, so the alert rate changes by itself. A 30-day window slides forward each week and the model is retrained on it.</title><desc>Normal drifts; a fixed threshold silently changes the alert rate, so retrain on a sliding window and recalibrate.</desc>
<line class="ln" x1="50" y1="200" x2="460" y2="200"/>
<line class="ln" x1="50" y1="200" x2="50" y2="40"/>
<text class="s m" x="44" y="36">score</text>
<text class="s m" x="460" y="218" text-anchor="end">months</text>
<path class="bxo" d="M60.0,152.0 L94.0,141.0 L128.0,134.5 L162.0,133.2 L196.0,132.5 L230.0,127.8 L264.0,117.7 L298.0,106.1 L332.0,98.1 L366.0,95.5 L400.0,95.3 L434.0,92.0 L434.0,128.0 L400.0,131.3 L366.0,131.5 L332.0,134.1 L298.0,142.1 L264.0,153.7 L230.0,163.8 L196.0,168.5 L162.0,169.2 L128.0,170.5 L94.0,177.0 L60.0,188.0 Z"/>
<path class="lo" d="M60,170 L94,159 L128,152.5 L162,151.2 L196,150.5 L230,145.8 L264,135.7 L298,124.1 L332,116.1 L366,113.5 L400,113.3 L434,110"/>
<text class="s ok" x="128" y="186.5">typical normal scores</text>
<line class="lw dash" x1="50" y1="96" x2="460" y2="96"/>
<text class="s wa" x="458" y="88" text-anchor="end">fixed threshold</text>
<text class="s wa" x="54" y="60">scores drift: alert rate shifts by itself</text>
<rect class="bx" x="372" y="236" width="34" height="9" rx="2"/>
<rect class="bx" x="380" y="248" width="34" height="9" rx="2"/>
<rect class="bxa" x="388" y="260" width="34" height="9" rx="2"/>
<text class="s ac" x="360" y="245" text-anchor="end">train on last 30 days</text>
<text class="s ac" x="360" y="263" text-anchor="end">slide 1 week, retrain</text>
<text class="s m" x="20" y="292">Keep the window clean; recheck the threshold monthly.</text>
</svg>
<figcaption>Normal drifts; a fixed threshold silently changes the alert rate, so retrain on a sliding window and recalibrate.</figcaption>
</figure>

### Threshold Calibration Over Time

Stable model still needs moving threshold. Seasonal patterns, business growth, and data-volume changes can shift anomaly-score distribution. Teams often set threshold once, then forget it. Months later detector flags nothing because score distribution drifted upward. Fix: monitor score distribution continuously, alert on alert rate itself, and recalibrate thresholds monthly or whenever distribution shifts by more than one standard deviation.

## Which Method When?

Method choice depends on data size, dimensionality, density structure, and operational constraints. No single method wins everywhere.

| **Method** | **Best When** | **Avoid When** | **Scales To** | **Key Assumption** |
|---|---|---|---|---|
| **Z-Score** | Single feature, roughly Gaussian | Correlated features, multimodal data | Any size | Unimodal, symmetric distribution |
| **Mahalanobis Distance** | Few correlated features, Gaussian-ish | High dimensions, contaminated training data | Any size (with MCD for robustness) | Elliptical distribution |
| **Isolation Forest** | General default — no distributional assumptions | Variable-density clusters | Millions of rows | Anomalies are few and different |
| **Local Outlier Factor** | Variable-density clusters | High dimensions (>50), very large datasets | ~100K rows | Local density is meaningful |
| **One-Class SVM** | Small data, clean training set, sharp boundary | Large data, messy or overlapping boundaries | ~10K rows | Smooth boundary in kernel space |
| **Autoencoder** | Complex patterns, images, time series, high dimensions | Small data, no deep learning infrastructure | Any size (GPU) | Normal data has learnable structure |

Default workflow: start with Isolation Forest. If data shows multi-density structure, try LOF. If features are low-dimensional and roughly Gaussian, check Mahalanobis distance first for speed and interpretability. Use autoencoders when data is rich enough to justify complexity — sensor time series, images, high-dimensional embeddings. Use One-Class SVM last, for small clean datasets where nothing else fits.

## Recall
1. Why does anomaly detection learn "normal" instead of training a classifier on anomalies?
2. When does the z-score fail, and what does Mahalanobis distance add?
3. How does Isolation Forest score a point, and what does the contamination parameter do?
4. What does an LOF score well above 1.0 mean?
5. How does an autoencoder flag an anomaly, and how can you set its threshold?
6. Why is PR-AUC better than ROC-AUC here, and why report Precision@k?
7. What is concept drift, and how do teams handle it?

<details><summary>Answers</summary>

1. The abnormal space is huge and keeps shifting (new fraud tricks, unseen defects), and there are very few examples of it. Normal space is more stable and well sampled.
2. It looks at one feature at a time and assumes roughly Gaussian, unimodal data; skew, heavy tails or several modes make the ±3 rule misfire. Mahalanobis uses the covariance matrix, so it measures distance along the data's natural, correlated axes (ellipses, not circles).
3. Random splits on random features isolate points; anomalies get isolated in few splits (short average path length), giving a score near 1. Contamination is the fraction of training data you believe is anomalous; it shifts the decision threshold.
4. The point's local neighborhood is much sparser than its neighbors' neighborhoods, so it stands out.
5. Trained only on normal data, it reconstructs normal inputs well and unseen patterns badly, so high reconstruction error is the anomaly signal. Set the threshold at the 95th or 99th percentile of errors on known-normal validation data, calibrate with a few known anomalies, or look for a gap in the error distribution.
6. With a tiny positive class, ROC-AUC stays high even with many false alarms in absolute numbers; PR-AUC penalizes false positives. Precision@k matches what the review team can handle each day (e.g. the top 200 alerts).
7. Normal changes over time (seasons, new attacks). Retrain on a sliding window of recent, clean data, keep a human-reviewed gold set, monitor the score distribution and alert rate, and recalibrate thresholds.

</details>

## Related on BackpropBytes
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)
- [119 — Catastrophic cancellation; fixes: Kahan summation, Welford variance](../topics/119-catastrophic-cancellation-fixes-kahan-summation-welford-variance.html)
- [054 — Solving Systems Without Inverting Matrices](../topics/054-solving-systems-without-inverting-matrices.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [12 MLOps](../parts/12-mlops.html)
