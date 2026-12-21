# Data Visualization

*Deep Dive*

## Idea
A chart encodes data as position, length and color so your eyes find patterns fast. This section explains matplotlib's Figure/Axes/Artist model, how to pick a chart from the question, seaborn, color maps, Plotly, production habits and honest charts.

## Picture
```mermaid
flowchart LR
    accTitle: Data Visualization
    accDescr: Flowchart: Question first; Pick chart type; matplotlib Figure, Axes, Artist; OO interface fig, ax = plt.subplots(); seaborn pairplot, FacetGrid; Color viridis, coolwarm; ...
  A["Question first"] --> B["Pick chart type"]
  B --> C["matplotlib<br/>Figure, Axes, Artist"]
  C --> D["OO interface<br/>fig, ax = plt.subplots()"]
  D --> E["seaborn<br/>pairplot, FacetGrid"]
  D --> F["Color<br/>viridis, coolwarm"]
  D --> G["Plotly<br/>interactive, for others"]
  D --> H["Production<br/>close, Agg, log figures"]
  H --> I["Honest chart<br/>no truncated tricks"]
```

Spotting honest vs. dishonest plots is learnable skill. When figure lies, data usually not wrong; visual encoding is. Here comes dive.

**Data visualization** means encoding data into visual form — positions, lengths, colors, shapes — so human perception finds patterns raw numbers hide. In Python ecosystem, this centers on matplotlib (created by John Hunter in 2003, modeled after MATLAB plotting), with seaborn, Plotly, and Altair layered on top. Field draws on decades of perceptual psychology and statistical graphics theory, especially Edward Tufte's work from 1980s.

## Why We Visualize

You visualize data for two reasons. First: understand data yourself — exploration. Second: communicate findings to someone else — presentation. Different jobs. Different tools. Different standards.

Think napkin sketch vs. mural. Napkin sketch is for you. Messy, unlabeled, three overlapping plots crammed together. Goal: find surprises — is distribution bimodal? Are features correlated? Is cluster here that should not be? Speed matters. Polish does not.

Mural is for everyone else. Every axis needs label. Every color needs legend. Title must tell story, not describe variable. Chart must be honest — not exaggerate, hide, or mislead. We come back to what "honest" means later. More subtle than it looks.

## The Anatomy of a Plot — Figure, Axes, and Artists

Before making plots, understand what matplotlib builds. This matters because many confusing matplotlib errors trace back to not understanding these three layers.

Imagine artist studio. **Figure** is canvas — blank rectangular surface everything lives on. You can have one canvas or many, but each is self-contained world. **Axes** is picture frame nailed to canvas — rectangular region where data gets drawn, with its own coordinate system, tick marks, and labels. One Figure can hold multiple Axes, same way one canvas can hold multiple framed pictures.

Everything you see — every line, dot, text element, tick mark — is an **Artist**. That is matplotlib's name for any visual element. `Line2D` object is Artist. `Text` object is Artist. Even Axes itself is Artist, because it has visible border. Figure is Artist too. Artists all way down.

Hierarchy in practice:

```python
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(8, 5))      # the canvas
ax = fig.add_subplot(111)              # a picture frame on the canvas
line, = ax.plot([1, 2, 3], [1, 4, 9]) # an Artist (Line2D) inside the frame

print(type(fig))   # matplotlib.figure.Figure
print(type(ax))    # matplotlib.axes._subplots.AxesSubplot
print(type(line))  # matplotlib.lines.Line2D
```

When matplotlib renders to screen or file, it walks this tree top-down. Figure tells each Axes to draw itself. Each Axes tells its Artists to draw themselves. Actual pixel work happens through **Renderer** (turns abstract shapes into pixels) and **Canvas** (surface pixels land on — screen, PNG, PDF). Different backends supply different Canvas-Renderer pairs, so same code can produce desktop window, PNG on server, or vector PDF for paper.

<figure class="dg">
<svg viewBox="0 0 480 362" role="img" aria-label="Tree: one Figure holds two Axes; each Axes holds Artists like Line2D, Text and ticks. A Renderer turns them into pixels on a Canvas: screen, PNG or PDF."><title>Tree: one Figure holds two Axes; each Axes holds Artists like Line2D, Text and ticks. A Renderer turns them into pixels on a Canvas: screen, PNG or PDF.</title><desc>The Figure holds Axes, each Axes holds Artists, and the backend's Renderer and Canvas turn the tree into a window, a PNG or a PDF.</desc>
<defs><marker id="b0106aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0106ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="14" width="180" height="44" rx="5"/>
<text x="240" y="31.9" text-anchor="middle">Figure (canvas)</text>
<text class="s m" x="240" y="49.2" text-anchor="middle">savefig, suptitle</text>
<rect class="bx" x="30" y="96" width="190" height="44" rx="5"/>
<text x="125" y="113.9" text-anchor="middle">Axes 1 (frame)</text>
<text class="s m" x="125" y="131.2" text-anchor="middle">set_title, plot</text>
<rect class="bx" x="260" y="96" width="190" height="44" rx="5"/>
<text x="355" y="113.9" text-anchor="middle">Axes 2 (frame)</text>
<text class="s m" x="355" y="131.2" text-anchor="middle">own x/y system</text>
<path class="ln" d="M205,58 L132,94" marker-end="url(#b0106aa)"/>
<path class="ln" d="M275,58 L348,94" marker-end="url(#b0106aa)"/>
<rect class="bx" x="30" y="176" width="58" height="32" rx="5"/>
<text class="s" x="59" y="196.2" text-anchor="middle">Line2D</text>
<rect class="bx" x="96" y="176" width="58" height="32" rx="5"/>
<text class="s" x="125" y="196.2" text-anchor="middle">Text</text>
<rect class="bx" x="162" y="176" width="58" height="32" rx="5"/>
<text class="s" x="191" y="196.2" text-anchor="middle">Ticks</text>
<rect class="bx" x="260" y="176" width="190" height="32" rx="5"/>
<text class="s" x="355" y="196.2" text-anchor="middle">more Artists</text>
<path class="ln" d="M95,140 L62,174" marker-end="url(#b0106aa)"/>
<path class="ln" d="M125,140 V174" marker-end="url(#b0106aa)"/>
<path class="ln" d="M155,140 L188,174" marker-end="url(#b0106aa)"/>
<path class="ln" d="M355,140 V174" marker-end="url(#b0106aa)"/>
<text class="s m" x="240" y="230" text-anchor="middle">all of these are Artists</text>
<rect class="bxa" x="110" y="244" width="260" height="36" rx="5"/>
<text x="240" y="266.9" text-anchor="middle">Renderer: shapes to pixels</text>
<path class="la" d="M125,208 V242" marker-end="url(#b0106ab)"/>
<path class="la" d="M355,208 V242" marker-end="url(#b0106ab)"/>
<rect class="bxo" x="40" y="314" width="120" height="34" rx="5"/>
<text class="s" x="100" y="335.2" text-anchor="middle">screen</text>
<rect class="bxo" x="180" y="314" width="120" height="34" rx="5"/>
<text class="s" x="240" y="335.2" text-anchor="middle">PNG file</text>
<rect class="bxo" x="320" y="314" width="120" height="34" rx="5"/>
<text class="s" x="380" y="335.2" text-anchor="middle">PDF (vector)</text>
<path class="la" d="M200,280 L104,312" marker-end="url(#b0106ab)"/>
<path class="la" d="M240,280 V312" marker-end="url(#b0106ab)"/>
<path class="la" d="M280,280 L376,312" marker-end="url(#b0106ab)"/>
<text class="s m" x="10" y="300">Canvas:</text>
</svg>
<figcaption>The Figure holds Axes, each Axes holds Artists, and the backend's Renderer and Canvas turn the tree into a window, a PNG or a PDF.</figcaption>
</figure>

Reason for hammering this: Figure-Axes-Artist distinction is skeleton key to matplotlib. Once you see it, arbitrary things start making sense. Why both `fig.suptitle()` and `ax.set_title()`? Different hierarchy levels — one labels canvas, other labels frame. Why does `fig.savefig()` live on Figure? Because saving is canvas-level operation.

We return to this canvas-and-frame analogy often. It keeps paying off.

## The State Machine Trap

Matplotlib offers two interfaces. One will betray you.

First interface is one most tutorials teach — **pyplot state machine**. You call `plt.plot()`, `plt.title()`, `plt.xlabel()`, and matplotlib keeps hidden "current figure" and "current axes" behind scenes. It works like drawing program with one active layer, and every command hits that layer.

```python
plt.plot([1, 2, 3], [1, 4, 9])
plt.title("My Plot")
plt.xlabel("x")
plt.show()
```

This is fine for single one-off plot. Moment you need two plots, or function that creates plot, or loop that generates figures, hidden state becomes trap. Which figure is "current"? Which axes? You get plots on wrong figure, titles on wrong subplot, and no error message explaining it.

Second interface is **object-oriented**. You create Figure and Axes explicitly, and every operation runs on specific object you mean.

```python
fig, ax = plt.subplots()
ax.plot([1, 2, 3], [1, 4, 9])
ax.set_title("My Plot")
ax.set_xlabel("x")
fig.savefig("my_plot.png")
plt.close(fig)
```

Same result, no ambiguity. `ax` object IS specific picture frame you draw on. You can pass it to function, return it, store it in list. It has clear identity, not side-channel to hidden global state.

Back to studio analogy: pyplot style is yelling commands into room and hoping right assistant hears. OO style is handing instructions directly to person doing work. One scales. Other does not.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: plt.plot, plt.title and plt.xlabel all go to a hidden current axes, which may be Figure 1 or Figure 2. Bottom: ax1.plot goes to ax1 and ax2.set_title goes to ax2."><title>Top: plt.plot, plt.title and plt.xlabel all go to a hidden current axes, which may be Figure 1 or Figure 2. Bottom: ax1.plot goes to ax1 and ax2.set_title goes to ax2.</title><desc>pyplot sends every call to a hidden 'current' axes; the OO style sends each call to the exact axes you hold.</desc>
<defs><marker id="b0106ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0106bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0106bc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">pyplot: hidden current axes</text>
<rect class="bx" x="20" y="40" width="130" height="30" rx="5"/>
<text class="s mono" x="85" y="59.2" text-anchor="middle">plt.plot()</text>
<rect class="bx" x="20" y="80" width="130" height="30" rx="5"/>
<text class="s mono" x="85" y="99.2" text-anchor="middle">plt.title()</text>
<rect class="bx" x="20" y="120" width="130" height="30" rx="5"/>
<text class="s mono" x="85" y="139.2" text-anchor="middle">plt.xlabel()</text>
<rect class="bxw" x="195" y="72" width="130" height="46" rx="5"/>
<text x="260" y="90.9" text-anchor="middle">current axes</text>
<text class="s m" x="260" y="108.2" text-anchor="middle">hidden state</text>
<path class="ln" d="M150,55 L193,84" marker-end="url(#b0106ba)"/>
<path class="ln" d="M150,95 H193" marker-end="url(#b0106ba)"/>
<path class="ln" d="M150,135 L193,106" marker-end="url(#b0106ba)"/>
<rect class="bx" x="370" y="50" width="95" height="34" rx="5"/>
<text class="s" x="417.5" y="71.2" text-anchor="middle">Figure 1</text>
<rect class="bx" x="370" y="106" width="95" height="34" rx="5"/>
<text class="s" x="417.5" y="127.2" text-anchor="middle">Figure 2</text>
<path class="lw" d="M325,86 L368,70" marker-end="url(#b0106bb)"/>
<path class="lw dash" d="M325,104 L368,120" marker-end="url(#b0106bb)"/>
<text class="wa" x="352" y="100" text-anchor="middle">?</text>
<text class="s wa" x="20" y="168">plot lands on the wrong axes, no error</text>
<path class="gr" d="M10,184 H470"/>
<text class="h" x="20" y="212">OO: you name the target</text>
<rect class="bx" x="20" y="226" width="150" height="30" rx="5"/>
<text class="s mono" x="95" y="245.2" text-anchor="middle">ax1.plot()</text>
<rect class="bx" x="20" y="266" width="150" height="30" rx="5"/>
<text class="s mono" x="95" y="285.2" text-anchor="middle">ax2.set_title()</text>
<rect class="bxo" x="300" y="226" width="110" height="30" rx="5"/>
<text class="s" x="355" y="245.2" text-anchor="middle">ax1</text>
<rect class="bxo" x="300" y="266" width="110" height="30" rx="5"/>
<text class="s" x="355" y="285.2" text-anchor="middle">ax2</text>
<path class="lo" d="M170,241 H298" marker-end="url(#b0106bc)"/>
<path class="lo" d="M170,281 H298" marker-end="url(#b0106bc)"/>
<text class="s ok" x="20" y="318">each call hits the object you hold</text>
</svg>
<figcaption>pyplot sends every call to a hidden 'current' axes; the OO style sends each call to the exact axes you hold.</figcaption>
</figure>

For rest of this section, we use OO interface only. If you keep one thing, keep this: `fig, ax = plt.subplots()` is line separating code that works from code that works until it does not.

## Our Running Example — Predicting House Prices

Need concrete scenario. Imagine building model to predict house prices from dataset of 500 homes. Dataset has five features: square footage, number of bedrooms, year built, distance to city center, and target — sale price. Data is loaded into pandas DataFrame called `df`.

First instinct: understand data. Not by staring at rows of numbers — by visualizing.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df["sqft"], df["price"], alpha=0.5, s=15)
ax.set_xlabel("Square Footage")
ax.set_ylabel("Sale Price ($)")
ax.set_title("House Prices vs. Size")
plt.close(fig)
```

Scatter plot. Square footage on x-axis, price on y-axis. Each dot is house. We immediately see what summary statistic would miss — cluster of expensive small homes near city center, and few suspiciously cheap large homes that may be data errors. Two seconds of looking teaches more than five minutes of `df.describe()`.

That is power of visualization. Not chart itself — speed of perception. Visual cortex processes spatial patterns in milliseconds; verbal brain may take minutes. Visualization outsources computation to fastest processor you have: your eyes.

We keep returning to this house price dataset while exploring chart types and tools.

## Choosing the Right Chart

Real data visualization skill has nothing to do with code. Ask right question first. Then pick chart that answers it.

When we stare at house price data, we should not think "I want histogram." We should think "How is price distributed? Is it normal? Is it skewed?" Chart type follows question. Sounds obvious, but people grab scatter plots by reflex, like carpenter grabbing hammer. Not everything is nail.

Back to houses. We want price distribution. Histogram chops price range into bins and counts how many houses fall into each. It answers "what is common and what is rare?"

```python
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df["price"], bins=30, edgecolor="white", alpha=0.8)
ax.set_xlabel("Sale Price ($)")
ax.set_ylabel("Count")
ax.set_title("Distribution of House Prices")
plt.close(fig)
```

Now we see right skew — most houses cluster in $200k–$400k range, with long tail of expensive outliers. That skew matters. It suggests log-transforming target before feeding it to linear model.

<figure class="dg">
<svg viewBox="0 0 440 250" role="img" aria-label="Sketch of a histogram of house prices: tall bars in the 200k to 400k dollar range, then a long tail of a few expensive houses to the right."><title>Sketch of a histogram of house prices: tall bars in the 200k to 400k dollar range, then a long tail of a few expensive houses to the right.</title><desc>Most prices sit in the $200k–$400k bins; the long right tail is why we log-transform the target.</desc>
<defs><marker id="b0106ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M50,200 H420 M50,200 V30"/>
<rect class="bx" x="56" y="180" width="22" height="20"/>
<rect class="bxa" x="80" y="145" width="22" height="55"/>
<rect class="bxa" x="104" y="100" width="22" height="100"/>
<rect class="bxa" x="128" y="70" width="22" height="130"/>
<rect class="bxa" x="152" y="80" width="22" height="120"/>
<rect class="bxa" x="176" y="110" width="22" height="90"/>
<rect class="bx" x="200" y="138" width="22" height="62"/>
<rect class="bx" x="224" y="158" width="22" height="42"/>
<rect class="bx" x="248" y="170" width="22" height="30"/>
<rect class="bx" x="272" y="180" width="22" height="20"/>
<rect class="bx" x="296" y="186" width="22" height="14"/>
<rect class="bx" x="320" y="190" width="22" height="10"/>
<rect class="bx" x="344" y="193" width="22" height="7"/>
<rect class="bx" x="368" y="195" width="22" height="5"/>
<path class="la" d="M80,58 V50 H198 V58"/>
<text class="s ac" x="139" y="44" text-anchor="middle">$200k–$400k</text>
<text class="s wa" x="330" y="140" text-anchor="middle">long tail</text>
<path class="lw" d="M330,148 L372,178" marker-end="url(#b0106ca)"/>
<text class="s m" x="58" y="36">Count</text>
<text class="s m" x="420" y="220" text-anchor="end">Sale Price ($) →</text>
<text class="s ok" x="50" y="242">right skew → log-transform the target</text>
</svg>
<figcaption>Most prices sit in the $200k–$400k bins; the long right tail is why we log-transform the target.</figcaption>
</figure>

What about relationship between every pair of features? We could make scatter plots one at a time, but with five features that means ten combinations. Better question: "are any features strongly correlated?" Right answer: correlation heatmap.

```python
import seaborn as sns

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax)
ax.set_title("Feature Correlations")
plt.close(fig)
```

Heatmap gives matrix of pairwise correlations. Warm colors for positive correlations, cool for negative, white for zero. At glance, we see square footage and price are strongly correlated (0.85), but year built and price are weakly correlated (0.12). If two features are highly correlated with each other but not target, one may be redundant.

What if we want to see how price differs between houses with 2, 3, and 4 bedrooms? Then we need box plot — it shows median, quartiles, and outliers for numeric variable split by categorical one.

```python
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="bedrooms", y="price", ax=ax)
ax.set_title("Price Distribution by Bedroom Count")
plt.close(fig)
```

Box plot reveals what average would hide: 3-bedroom homes have widest price spread, suggesting bedroom count alone is weak predictor once you are in 3-bedroom category. Outlier dots above whiskers? Those are houses worth investigating one by one.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Box plots of price for 2, 3 and 4 bedrooms. The 3-bedroom box is tallest, the widest spread. Labels on the 4-bedroom box show outlier dots, whisker, Q3, median and Q1."><title>Box plots of price for 2, 3 and 4 bedrooms. The 3-bedroom box is tallest, the widest spread. Labels on the 4-bedroom box show outlier dots, whisker, Q3, median and Q1.</title><desc>Each box shows median and middle 50%; whiskers show the range; dots above are outliers worth a look.</desc>
<path class="ln" d="M60,250 H330 M60,250 V24"/>
<text class="s m" x="64" y="30">price</text>
<path class="ln" d="M110,190 V200 M110,220 V232 M98,190 H122 M98,232 H122"/>
<rect class="bx" x="82" y="200" width="56" height="20"/>
<path class="la" d="M82,212 H138"/>
<path class="ln" d="M200,80 V110 M200,200 V236 M188,80 H212 M188,236 H212"/>
<rect class="bxw" x="172" y="110" width="56" height="90"/>
<path class="la" d="M172,160 H228"/>
<path class="ln" d="M290,60 V80 M290,125 V150 M278,60 H302 M278,150 H302"/>
<rect class="bx" x="262" y="80" width="56" height="45"/>
<path class="la" d="M262,100 H318"/>
<circle class="fa" cx="290" cy="42" r="4"/><circle class="fa" cx="290" cy="32" r="4"/>
<text class="s wa" x="200" y="72" text-anchor="middle">widest spread</text>
<path class="ln" d="M302,37 H338"/>
<text class="s" x="344" y="41">outlier dots</text>
<path class="ln" d="M302,60 H338"/>
<text class="s" x="344" y="64">whisker top</text>
<path class="ln" d="M322,80 H338"/>
<text class="s" x="344" y="84">Q3 (75%)</text>
<path class="ln" d="M322,100 H338"/>
<text class="s" x="344" y="104">median</text>
<path class="ln" d="M322,125 H338"/>
<text class="s" x="344" y="129">Q1 (25%)</text>
<text class="s" x="110" y="270" text-anchor="middle">2 bed</text>
<text class="s" x="200" y="270" text-anchor="middle">3 bed</text>
<text class="s" x="290" y="270" text-anchor="middle">4 bed</text>
</svg>
<figcaption>Each box shows median and middle 50%; whiskers show the range; dots above are outliers worth a look.</figcaption>
</figure>

Mental framework: question determines chart.

| **Your Question** | **Chart Type** | **Why This One** |
|---|---|---|
| How is a single variable distributed? | Histogram / KDE | Shows shape, skew, modes, outliers |
| How do two numeric variables relate? | Scatter plot | Reveals correlation, clusters, outliers |
| How does a numeric variable differ across groups? | Box plot / Violin | Shows median, spread, and outliers per group |
| Which features are correlated? | Heatmap | Matrix view of all pairwise correlations |
| How does something change over time or epochs? | Line plot | Emphasizes trends and changes in order |
| How do categories compare in magnitude? | Bar chart | Position on a common axis; humans compare lengths well |
| What do all pairwise relationships look like? | Pair plot | Grid of scatter plots and histograms for every combination |

<figure class="dg">
<svg viewBox="0 0 460 372" role="img" aria-label="Decision chain: ask each question in turn. Yes leads to a chart: histogram or KDE, scatter, box or violin, line, bar, heatmap, pair plot."><title>Decision chain: ask each question in turn. Yes leads to a chart: histogram or KDE, scatter, box or violin, line, bar, heatmap, pair plot.</title><desc>Start from your question and go down until one says yes; the chart on its right answers it.</desc>
<defs><marker id="b0106ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0106eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">Start: what do you want to know?</text>
<rect class="bx" x="10" y="36" width="250" height="34" rx="5"/>
<text x="135" y="57.9" text-anchor="middle">one variable: its shape?</text>
<rect class="bxo" x="302" y="36" width="150" height="34" rx="5"/>
<text x="377" y="57.9" text-anchor="middle">Histogram / KDE</text>
<path class="lo" d="M260,53 H300" marker-end="url(#b0106ea)"/>
<path class="ln dash" d="M60,70 V82" marker-end="url(#b0106eb)"/>
<rect class="bx" x="10" y="84" width="250" height="34" rx="5"/>
<text x="135" y="105.9" text-anchor="middle">two numbers: related?</text>
<rect class="bxo" x="302" y="84" width="150" height="34" rx="5"/>
<text x="377" y="105.9" text-anchor="middle">Scatter plot</text>
<path class="lo" d="M260,101 H300" marker-end="url(#b0106ea)"/>
<path class="ln dash" d="M60,118 V130" marker-end="url(#b0106eb)"/>
<rect class="bx" x="10" y="132" width="250" height="34" rx="5"/>
<text x="135" y="153.9" text-anchor="middle">a number across groups?</text>
<rect class="bxo" x="302" y="132" width="150" height="34" rx="5"/>
<text x="377" y="153.9" text-anchor="middle">Box / Violin</text>
<path class="lo" d="M260,149 H300" marker-end="url(#b0106ea)"/>
<path class="ln dash" d="M60,166 V178" marker-end="url(#b0106eb)"/>
<rect class="bx" x="10" y="180" width="250" height="34" rx="5"/>
<text x="135" y="201.9" text-anchor="middle">change over time?</text>
<rect class="bxo" x="302" y="180" width="150" height="34" rx="5"/>
<text x="377" y="201.9" text-anchor="middle">Line plot</text>
<path class="lo" d="M260,197 H300" marker-end="url(#b0106ea)"/>
<path class="ln dash" d="M60,214 V226" marker-end="url(#b0106eb)"/>
<rect class="bx" x="10" y="228" width="250" height="34" rx="5"/>
<text x="135" y="249.9" text-anchor="middle">compare category sizes?</text>
<rect class="bxo" x="302" y="228" width="150" height="34" rx="5"/>
<text x="377" y="249.9" text-anchor="middle">Bar chart</text>
<path class="lo" d="M260,245 H300" marker-end="url(#b0106ea)"/>
<path class="ln dash" d="M60,262 V274" marker-end="url(#b0106eb)"/>
<rect class="bx" x="10" y="276" width="250" height="34" rx="5"/>
<text x="135" y="297.9" text-anchor="middle">which features correlate?</text>
<rect class="bxo" x="302" y="276" width="150" height="34" rx="5"/>
<text x="377" y="297.9" text-anchor="middle">Heatmap</text>
<path class="lo" d="M260,293 H300" marker-end="url(#b0106ea)"/>
<path class="ln dash" d="M60,310 V322" marker-end="url(#b0106eb)"/>
<rect class="bx" x="10" y="324" width="250" height="34" rx="5"/>
<text x="135" y="345.9" text-anchor="middle">all pairs at once?</text>
<rect class="bxo" x="302" y="324" width="150" height="34" rx="5"/>
<text x="377" y="345.9" text-anchor="middle">Pair plot</text>
<path class="lo" d="M260,341 H300" marker-end="url(#b0106ea)"/>
<text class="s ok" x="281" y="44" text-anchor="middle">yes</text>
<text class="s m" x="68" y="80">no</text>
</svg>
<figcaption>Start from your question and go down until one says yes; the chart on its right answers it.</figcaption>
</figure>

That is seven chart types. They cover roughly 95% of what you need in ML workflow. Remaining 5% — radar charts, treemaps, Sankey diagrams — are niche enough that you will know when you need them, and not worth memorizing early.

Limitation: this framework only helps pick chart type. It says nothing about whether chart is *honest*. Histogram with 5 bins tells very different story than one with 50 bins, and both are "correct." We face that later.

## Seaborn — Statistical Visualization Without the Suffering

You may ask: if matplotlib can do everything, why does seaborn exist? Because matplotlib is like workshop full of power tools — you can build anything, but simple bookshelf takes fifty operations. Seaborn is bookshelf kit. It knows what you probably want, and gives it in one function call.

Seaborn is built directly on matplotlib. Every seaborn plot is matplotlib Figure with matplotlib Axes and matplotlib Artists. Seaborn does not replace workshop — it provides pre-assembled components you can still customize with raw tools when needed.

Seaborn adds three things. First, it understands pandas DataFrames natively — you pass column names as strings instead of extracting arrays. Second, it computes statistics on fly — confidence intervals on bar plots, kernel density estimates, regression lines. Third, defaults look good. Not "spend hour tweaking" good, but "presentable in meeting" good.

Back to house price data with seaborn. Most useful exploration tool is pair plot:

```python
import seaborn as sns

sns.pairplot(df, hue="bedrooms", height=2.5)
plt.close("all")
```

One line. That produces grid of scatter plots for every pair of features, with histograms on diagonal, colored by bedroom count. Fastest way to get holistic view of dataset. I use it on first day of every project.

`hue` parameter is key insight — it maps categorical variable to color, turning regular scatter plot into one that reveals class structure. In our case, if 4-bedroom houses cluster differently from 2-bedroom houses in sqft-price space, pair plot makes that visible immediately.

Seaborn also has concept borrowed from grammar of graphics: **FacetGrid**. Instead of cramming everything into one plot with color coding, FacetGrid creates grid of separate panels — one per category. Each panel shows same plot type for different subset of data.

```python
g = sns.FacetGrid(df, col="bedrooms", col_wrap=3, height=4)
g.map_dataframe(sns.scatterplot, x="sqft", y="price")
g.set_axis_labels("Square Footage", "Sale Price ($)")
plt.close("all")
```

This gives one scatter plot per bedroom count, side by side. Patterns within each category stay visible without clutter from overlapping colors. I still look up FacetGrid API about once per month — syntax for `map_dataframe` versus `map` trips me every time. Fine. API is consistent enough that documentation gets you unstuck fast.

Under hood, every seaborn function returns matplotlib Axes object (or FacetGrid that contains them). So when seaborn does not give exactly what you want, you can reach through to matplotlib layer:

```python
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(df, x="price", kde=True, ax=ax)
ax.axvline(df["price"].median(), color="red", linestyle="--",
           label=f"Median: ${df['price'].median():,.0f}")
ax.legend()
plt.close(fig)
```

Seaborn draws histogram and KDE curve. Then we reach into matplotlib Axes to add vertical median line — something seaborn does not do alone. Two libraries compose naturally because they share same underlying objects. Canvas-and-frame model still holds: seaborn paints picture, and we add brushstroke to same frame.

Limitation of seaborn is performance. `pairplot` on DataFrame with 100,000 rows and 20 features takes minutes and produces nearly unreadable grid. For large datasets, sample first or switch to aggregated views. Seaborn optimizes for clarity on moderate data, not scalability.

Short version: use viridis for colormaps, Plotly when someone else needs to explore data, and `plt.close(fig)` in every loop. That gets you 80% of way there.

## The Color Problem Nobody Talks About

When you map numbers to colors, equal data steps must look like equal color steps. If going from 0.1 to 0.2 looks tiny but going from 0.7 to 0.8 looks dramatic, your eyes will see patterns that are not in data.

Old default colormap in matplotlib was **jet** — rainbow spectrum from blue through green and yellow to red. Jet is perceptually non-uniform. Some bands make color change look faster (around yellow-green); others make it stall (around cyan). Think ruler with unevenly spaced markings. You can still measure things, but measurements get biased toward noticing some ranges and missing others.

In 2015, matplotlib switched default to **viridis** — colormap designed so equal numerical steps produce equal perceptual steps in color. Change was not cosmetic. It corrected systematic source of visual error.

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="Bars show how much the color seems to change for each equal data step. For jet the bars are uneven: small at cyan, large at yellow-green. For viridis all bars are equal."><title>Bars show how much the color seems to change for each equal data step. For jet the bars are uneven: small at cyan, large at yellow-green. For viridis all bars are equal.</title><desc>With jet, equal data steps look unequal (stall at cyan, jump at yellow-green); with viridis they look equal.</desc>
<text class="h" x="20" y="24">jet (old default)</text>
<path class="ln" d="M50,120 H410"/>
<rect class="bxw" x="60" y="92" width="40" height="28"/>
<rect class="bxw" x="110" y="102" width="40" height="18"/>
<rect class="bxw" x="160" y="112" width="40" height="8"/>
<rect class="bxw" x="210" y="70" width="40" height="50"/>
<rect class="bxw" x="260" y="62" width="40" height="58"/>
<rect class="bxw" x="310" y="90" width="40" height="30"/>
<rect class="bxw" x="360" y="98" width="40" height="22"/>
<text class="s wa" x="180" y="104" text-anchor="middle">stalls</text>
<text class="s wa" x="280" y="54" text-anchor="middle">jumps</text>
<text class="s m" x="80" y="136" text-anchor="middle">blue</text>
<text class="s m" x="180" y="136" text-anchor="middle">cyan</text>
<text class="s m" x="230" y="136" text-anchor="middle">green</text>
<text class="s m" x="280" y="136" text-anchor="middle">yellow</text>
<text class="s m" x="380" y="136" text-anchor="middle">red</text>
<path class="gr" d="M10,154 H450"/>
<text class="h" x="20" y="180">viridis (default since 2015)</text>
<path class="ln" d="M50,270 H410"/>
<rect class="bxo" x="60" y="240" width="40" height="30"/>
<rect class="bxo" x="110" y="240" width="40" height="30"/>
<rect class="bxo" x="160" y="240" width="40" height="30"/>
<rect class="bxo" x="210" y="240" width="40" height="30"/>
<rect class="bxo" x="260" y="240" width="40" height="30"/>
<rect class="bxo" x="310" y="240" width="40" height="30"/>
<rect class="bxo" x="360" y="240" width="40" height="30"/>
<text class="s ok" x="230" y="228" text-anchor="middle">equal steps look equal</text>
<text class="s m" x="80" y="286" text-anchor="middle">purple</text>
<text class="s m" x="380" y="286" text-anchor="middle">yellow</text>
<text class="s m" x="20" y="306">bar: seen color change per equal data step</text>
</svg>
<figcaption>With jet, equal data steps look unequal (stall at cyan, jump at yellow-green); with viridis they look equal.</figcaption>
</figure>

Viridis also solves second problem: colorblind accessibility. About 8% of men and 0.5% of women have some form of color vision deficiency, most often red-green. Jet fails these users — large parts of rainbow merge into muddy bands. Viridis, plus plasma, inferno, magma, and cividis, was designed to stay distinguishable under every common form of color vision deficiency.

Practical rule: for **sequential** data (values going low to high), use viridis or siblings. For **diverging** data (values going both directions from center, like correlation coefficients from -1 to +1), use `coolwarm` or `RdBu` centered at zero. For **categorical** data, use distinct hues — seaborn's default palette handles this well.

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sequential: viridis (perceptually uniform)
sns.heatmap(df.corr().abs(), cmap="viridis", annot=True,
            fmt=".2f", ax=axes[0])
axes[0].set_title("Absolute Correlations (viridis)")

# Diverging: coolwarm centered at zero
sns.heatmap(df.corr(), cmap="coolwarm", center=0, annot=True,
            fmt=".2f", ax=axes[1])
axes[1].set_title("Correlations (coolwarm, centered)")
plt.tight_layout()
plt.close(fig)
```

Back to ruler analogy: viridis is ruler with evenly spaced markings. Jet is ruler made by someone in hurry eyeballing spacing. Both "work," but one gives trustworthy measurements.

## Interactive Visualization — Plotly and When You Actually Need It

Everything we made so far is static. Image. PNG. It cannot be interrogated. If someone sees scatter plot and asks "which specific house is outlier at $1.2M?", they cannot click to find out. For your own EDA in notebook, this is fine — you made plot and can rerun with filter. But once audience is product manager, client, or cross-functional team, static plots hit wall.

**Plotly** renders charts as interactive HTML. Hover over point to see values. Zoom into region. Click legend items to toggle series on and off. Pan, select, export. Chart lives in browser, so it can be embedded in notebooks, dashboards, or standalone HTML files you email to someone without Python installed.

```python
import plotly.express as px

fig = px.scatter(df, x="sqft", y="price", color="bedrooms",
                 hover_data=["year_built", "distance_center"],
                 title="House Prices: Interactive Explorer")
fig.write_html("house_prices_interactive.html")
```

`hover_data` parameter is key. It attaches extra columns to each point's tooltip. Now product manager can hover over outlier and see "Oh, it is 1920s home 0.2 miles from downtown — historical property, not data error." That one interaction replaces back-and-forth email thread.

Plotly Express (`plotly.express`) is high-level API — it mirrors seaborn's one-function-one-plot philosophy. For full control, there is `plotly.graph_objects`, Plotly's equivalent of matplotlib's OO interface. For full web applications with dropdowns, sliders, and dynamic data loading, there is **Dash** — framework built on Plotly that turns Python into dashboard-building language.

When should you use Plotly instead of matplotlib? When audience is not you. When person looking at chart needs to ask their own questions about data, not only see answers you pre-selected. When chart goes into web page, Slack thread, or client report. For your own EDA and publication figures, matplotlib and seaborn remain right tools.

Quick note on Altair, another option worth knowing. Altair takes **declarative** approach — you describe what you want to see ("map sqft to x, price to y, color by bedrooms") and it figures out rendering. It is built on Vega-Lite specification, so charts are defined as JSON and can be rendered anywhere that supports Vega. Mental model differs from matplotlib's imperative "draw this line, then this label" approach. If grammar-of-graphics style clicks for you, Altair is worth exploring. I still develop intuition for when to pick it over Plotly.

## Production Patterns — Viz That Doesn't Break at 3am

Visualization in notebook is one thing. Visualization in production pipeline — generating figures automatically, logging them to experiment trackers, running on server with no display — is different discipline.

First production lesson, learned hard way: **memory leaks**. Each matplotlib Figure object allocates memory. In notebook, `plt.show()` renders and garbage collector can clean up. In script or training loop, if you create figures without closing them, each one stays around. Generate thousand figures — one per training epoch, say — and process bloats until crash. Fix: always close what you open.

<figure class="dg">
<svg viewBox="0 0 440 260" role="img" aria-label="Sketch of process memory over 1000 epochs. Without plt.close the memory climbs steadily until the process crashes. With plt.close each epoch it stays flat."><title>Sketch of process memory over 1000 epochs. Without plt.close the memory climbs steadily until the process crashes. With plt.close each epoch it stays flat.</title><desc>Without plt.close(fig) every epoch adds a Figure and memory climbs to a crash; with it, memory stays flat.</desc>
<defs><marker id="b0106ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M50,210 H410 M50,210 V36"/>
<text class="s m" x="56" y="30">process memory</text>
<path class="lw" d="M50,188 C150,170 260,110 368,56" marker-end="url(#b0106ga)"/>
<text class="s wa" x="378" y="52">crash</text>
<text class="s wa" x="64" y="90">no close: one more</text>
<text class="s wa" x="64" y="106">Figure per epoch</text>
<path class="lo" d="M50,188 H410"/>
<text class="s ok" x="230" y="180" text-anchor="middle">plt.close(fig) every epoch</text>
<text class="s m" x="50" y="228" text-anchor="middle">0</text>
<text class="s m" x="410" y="228" text-anchor="middle">1000</text>
<text class="s m" x="230" y="250" text-anchor="middle">epoch →</text>
</svg>
<figcaption>Without plt.close(fig) every epoch adds a Figure and memory climbs to a crash; with it, memory stays flat.</figcaption>
</figure>

```python
for epoch in range(1000):
    fig, ax = plt.subplots()
    try:
        ax.plot(train_losses[:epoch+1])
        ax.set_title(f"Training Loss — Epoch {epoch}")
        fig.savefig(f"plots/loss_epoch_{epoch:04d}.png",
                    dpi=100, bbox_inches="tight")
    finally:
        plt.close(fig)
```

`try/finally` ensures figure closes even if plotting code throws error. `bbox_inches="tight"` prevents axis labels from getting clipped at edges — universal problem that should be default, but is not. PDF and SVG for papers (vector graphics, infinite zoom). PNG for dashboards and Slack (rasterized, universally supported).

On headless servers — CI/CD pipeline, cloud training job, Docker container — there is no display for matplotlib to draw to. You need Agg backend, which renders to in-memory buffer without screen:

```python
import matplotlib
matplotlib.use("Agg")  # must be before importing pyplot
import matplotlib.pyplot as plt
```

Second production lesson: **log your figures to experiment trackers**. If you use Weights & Biases, MLflow, or TensorBoard, do not take screenshots. Log programmatically.

```python
# Weights & Biases
import wandb
wandb.log({"confusion_matrix": wandb.Image(fig)})

# MLflow
import mlflow
mlflow.log_figure(fig, "confusion_matrix.png")

# TensorBoard (PyTorch)
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter()
writer.add_figure("confusion_matrix", fig, global_step=epoch)
```

Six months later, someone asks "can you regenerate that chart from experiment we ran in March?" If it is logged, you point them to run. If it is screenshot in Slack thread, you spend day recreating it from memory. Manual screenshots do not survive first team rotation.

Third production lesson: **reproducibility**. Any plot involving randomness — t-SNE, UMAP, sampled data, shuffled train/val splits — needs random seed set before operation. Code that produced each figure should be versioned alongside figure itself. Plot is output. Code is recipe. You need both.

## Visualization as Communication (and Deception)

Edward Tufte, godfather of data visualization theory, introduced **data-ink ratio**: proportion of ink on page representing actual data vs. ink spent on decoration. His argument: maximize data-ink and remove everything else — heavy gridlines, 3D effects, ornate borders, background images. He called decorative excess **chartjunk**.

Tufte's principle matters now more than ever, because default output from most visualization tools includes fair amount of chartjunk. Matplotlib's default grid, for example, is heavier than needed. Seaborn's `sns.set_theme()` improves this a lot — rare case where one function call genuinely makes output more honest.

But dishonest charts are not always about decoration. More dangerous forms are structural. Truncated y-axis — starting at 95% instead of 0% — makes 2% improvement look like 40% jump. Cherry-picked time ranges can turn flat trend into hockey stick. Dual y-axes make unrelated metrics look correlated because scales can be adjusted independently to create any visual relationship you want. I have seen all of these in ML papers and production dashboards.

Truncated axis problem is especially common in ML. When reporting accuracy improvement from 96.2% to 97.1%, starting y-axis at 0% makes improvement invisible. Starting it at 95% makes it dramatic. Neither is absolutely "wrong," but second is misleading if audience misses axis. Honest approach: show full axis AND zoomed inset, or explicitly annotate scale.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: accuracy bars 96.2 and 97.1 percent on an axis from 0 to 100 percent look almost equal. Right: the same numbers on an axis from 95 to 98 percent make the new bar look almost twice as tall."><title>Left: accuracy bars 96.2 and 97.1 percent on an axis from 0 to 100 percent look almost equal. Right: the same numbers on an axis from 95 to 98 percent make the new bar look almost twice as tall.</title><desc>Same two numbers: from 0% the gain is small and honest; from 95% it looks almost twice as big.</desc>
<text class="h" x="20" y="20">axis from 0%</text>
<text class="h" x="260" y="20">axis from 95%</text>
<path class="ln" d="M50,230 H200 M50,230 V50 M45,50 H50"/>
<text class="s m" x="40" y="234" text-anchor="end">0%</text>
<text class="s m" x="40" y="54" text-anchor="end">100%</text>
<rect class="bx" x="80" y="56.8" width="40" height="173.2"/>
<text class="s" x="100" y="50.8" text-anchor="middle">96.2</text>
<rect class="bxa" x="140" y="55.2" width="40" height="174.8"/>
<text class="s" x="160" y="49.2" text-anchor="middle">97.1</text>
<path class="ln" d="M300,230 H450 M300,230 V50 M295,50 H300"/>
<text class="s m" x="290" y="234" text-anchor="end">95%</text>
<text class="s m" x="290" y="54" text-anchor="end">98%</text>
<rect class="bx" x="330" y="158" width="40" height="72"/>
<text class="s" x="350" y="152" text-anchor="middle">96.2</text>
<rect class="bxw" x="390" y="104" width="40" height="126"/>
<text class="s" x="410" y="98" text-anchor="middle">97.1</text>
<text class="s m" x="100" y="248" text-anchor="middle">old</text>
<text class="s m" x="350" y="248" text-anchor="middle">old</text>
<text class="s m" x="160" y="248" text-anchor="middle">new</text>
<text class="s m" x="410" y="248" text-anchor="middle">new</text>
<text class="s ok" x="125" y="272" text-anchor="middle">gain looks small</text>
<text class="s wa" x="375" y="272" text-anchor="middle">gain looks huge</text>
</svg>
<figcaption>Same two numbers: from 0% the gain is small and honest; from 95% it looks almost twice as big.</figcaption>
</figure>

For house price model, imagine plotting predicted vs. actual prices. If we show only range where model performs well and crop out tail where it falls apart, chart looks great. Senior interviewer or senior engineer will ask: "What happens outside this range?" If you do not have answer — or worse, cropped it deliberately — conversation ends.

Rule I try to follow: every chart should be hard to misread even by someone glancing for five seconds. If understanding chart requires reading fine print about axis ranges, log scales, or cherry-picked subsets, it failed as communication tool.

## Recall
1. What are Figure, Axes and Artist in matplotlib?
2. Why is the pyplot state machine a trap, and what do you use instead?
3. Which chart answers "how does a numeric variable differ across groups"?
4. Why did matplotlib replace `jet` with `viridis` as its default colormap?
5. When should you pick Plotly over matplotlib?
6. What causes memory leaks when you make figures in a training loop, and how do you prevent them?
7. How can a truncated y-axis mislead, and what is the honest approach?

<details><summary>Answers</summary>

1. Figure is the canvas, Axes is a picture frame on the canvas with its own coordinate system, and an Artist is any visual element (lines, text, even Axes and Figure).
2. It keeps a hidden "current figure" and "current axes", so with many plots you draw on the wrong one with no error. Use the object-oriented interface: `fig, ax = plt.subplots()`.
3. A box plot (or violin plot).
4. `jet` is perceptually non-uniform and fails people with color vision deficiency. `viridis` gives equal perceptual steps for equal data steps and stays readable for colorblind viewers.
5. When the audience is not you: someone needs to explore the data themselves, or the chart goes into a web page, Slack thread or client report.
6. Each Figure allocates memory and stays alive if not closed. Close every figure, with `plt.close(fig)` in a `try/finally`.
7. Starting the axis at 95% makes a small gain look huge. Show the full axis and a zoomed inset, or annotate the scale.

</details>

## Related on BackpropBytes
- [Plotting: matplotlib → seaborn → plotly](../learn/35-plotting-matplotlib-seaborn-plotly.html)
- [167 — The Anatomy of a Plot — Figure, Axes, and Artists](../topics/167-anatomy-of-a-plot-figure-axes-and-artists.html)
- [170 — Choosing the Right Chart](../topics/170-choosing-the-right-chart.html)
- [172 — The Color Problem Nobody Talks About](../topics/172-the-color-problem-nobody-talks-about.html)
- [174 — Production Patterns — Viz That Doesn't Break at 3am](../topics/174-production-patterns-viz-that-doesnt-break-at-3am.html)
- [175 — Visualization as Communication (and Deception)](../topics/175-visualization-as-communication-and-deception.html)
