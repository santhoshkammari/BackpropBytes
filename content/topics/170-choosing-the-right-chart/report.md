# 170 — Choosing the Right Chart

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

How to pick the chart, which is the skill that turns this entire plotting chapter from "learn to draw" into "learn to communicate". The decision rests on three inputs: **the statement the chart must communicate** (what does the reader need to take away), **the variables you have** (string/categorical vs numeric), and **the audience's ability to read the encoding**. The result is a family-by-function list: change over time needs a line or column chart; shares need a bar chart (the pie chart is easy to name but hard to read — a 3-percentage-point difference is "practically invisible" in a pie but "easy to spot" in a bar); absolute comparisons need a bar chart; correlations need a scatter plot. The perceptual evidence behind the ordering comes from Cleveland & McGill (1985), who measured which visual encodings humans find easiest to read: position along a common scale (bar length) is the easiest of all; length is next; angle, area, volume/density/saturation, and color hue get progressively harder. A bar chart is the default for this reason. The house-price data will use exactly these families in sequence: bar chart (counts by style or neighborhood), histogram (distribution of price), scatter (price vs GrLivArea / OverallQual), box plot (price vs category), heatmap (correlation of top features). The rule that ties everything together is the Datawrapper complexity ramp: "introducing readers to a topic with simple visualizations and statements, and only then increase the complexity."

<figure class="dg">
<svg viewBox="0 0 440 262" role="img" aria-label="Chart choice by goal: change over time goes to a line or column chart, shares of a whole go to a bar chart rather than a pie, absolute numbers go to a bar chart, and a correlation goes to a scatter plot."><title>Chart choice by goal: change over time goes to a line or column chart, shares of a whole go to a bar chart rather than a pie, absolute numbers go to a bar chart, and a correlation goes to a scatter plot.</title><desc>Name what the reader must take away first; the goal then picks the chart family.</desc>
<defs><marker id="d169a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="105" y="20" text-anchor="middle">the statement is about…</text>
<text class="s m" x="330" y="20" text-anchor="middle">so draw a…</text>
<rect class="bx" x="20" y="32" width="170" height="44" rx="6"/><text x="105" y="59" text-anchor="middle">change over time</text>
<path class="la" d="M190,54 H238" marker-end="url(#d169a)"/>
<rect class="bxa" x="240" y="32" width="180" height="44" rx="6"/><text x="250" y="59">line, column</text>
<path class="la" d="M368,66 L380,56 L392,60 L408,42"/>
<rect class="bx" x="20" y="88" width="170" height="44" rx="6"/><text x="105" y="115" text-anchor="middle">shares of a whole</text>
<path class="la" d="M190,110 H238" marker-end="url(#d169a)"/>
<rect class="bxa" x="240" y="88" width="180" height="44" rx="6"/><text x="250" y="109">bar</text><text class="s wa" x="250" y="125">pie is harder</text>
<rect class="fa" x="374" y="98" width="34" height="6"/><rect class="fa" x="374" y="108" width="28" height="6"/><rect class="fa" x="374" y="118" width="16" height="6"/>
<rect class="bx" x="20" y="144" width="170" height="44" rx="6"/><text x="105" y="171" text-anchor="middle">absolute numbers</text>
<path class="la" d="M190,166 H238" marker-end="url(#d169a)"/>
<rect class="bxa" x="240" y="144" width="180" height="44" rx="6"/><text x="250" y="171">bar</text>
<rect class="fa" x="374" y="154" width="22" height="6"/><rect class="fa" x="374" y="164" width="34" height="6"/><rect class="fa" x="374" y="174" width="12" height="6"/>
<rect class="bx" x="20" y="200" width="170" height="44" rx="6"/><text x="105" y="227" text-anchor="middle">a correlation</text>
<path class="la" d="M190,222 H238" marker-end="url(#d169a)"/>
<rect class="bxa" x="240" y="200" width="180" height="44" rx="6"/><text x="250" y="227">scatter</text>
<circle class="fa" cx="372" cy="234" r="2.5"/><circle class="fa" cx="380" cy="228" r="2.5"/><circle class="fa" cx="386" cy="230" r="2.5"/><circle class="fa" cx="392" cy="220" r="2.5"/><circle class="fa" cx="400" cy="216" r="2.5"/><circle class="fa" cx="406" cy="210" r="2.5"/>
</svg>
<figcaption>Name what the reader must take away first; the goal then picks the chart family.</figcaption>
</figure>

## Deep reads

### Source 1: UC Berkeley Library — Data Visualization: Choosing a Chart Type
**URL:** https://guides.lib.berkeley.edu/data-visualization/type
- "When selecting the right type of visualization for your data, think about your variables (string/categorical and numeric), the volume of data, and the question you are attempting to answer through the visualization."
- The Cleveland & McGill (1985) perception hierarchy, ordered least difficult to most difficult:
  1. position along a common scale
  2. position along a non-aligned scale
  3. length
  4. angle and slope
  5. area
  6. volume, density, and color saturation
  7. color hue
- "This means that a visualization consisting of differently sized and colored bubbles is more difficult for the human eye to discern than a bar chart (position along a common scale)."
- Bar chart: "illustrate one string and one numeric variable are easy for us to visually read because they use alignment and length."
- Scatterplot: "useful for showing precise, data dense visualizations, correlations, and clusters between two numeric variables" but "large data sets do not work well because dots cover each other up."
- Pie chart: "best used with one string and one numeric variable. They show a part-to-whole relationship" but "Area is difficult for the eye to read."
- Citation: Cleveland, William S., and Robert McGill. 1985. "Graphical perception and graphical methods for analyzing scientific data." *Science* 299(4716):828-833.

<figure class="dg">
<svg viewBox="0 0 460 290" role="img" aria-label="Cleveland and McGill ranking of encodings from easiest to hardest to read: 1 position on a common scale, where bar charts sit; 2 position on a non-aligned scale; 3 length; 4 angle and slope, used by pie charts; 5 area, also used by pie charts; 6 volume, density and color saturation; 7 color hue."><title>Cleveland and McGill ranking of encodings from easiest to hardest to read: 1 position on a common scale, where bar charts sit; 2 position on a non-aligned scale; 3 length; 4 angle and slope, used by pie charts; 5 area, also used by pie charts; 6 volume, density and color saturation; 7 color hue.</title><desc>Bars sit at the top of the ladder because they use position on one shared scale; pies need angle and area, which sit lower.</desc>
<defs><marker id="d169b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ok" x="20" y="18">easier to read</text>
<path class="ln" d="M28,28 V262" marker-end="url(#d169b)"/>
<text class="s wa" x="20" y="284">harder</text>
<text class="s m" x="48" y="48">1</text><path class="ln" d="M66,32 V58 H120"/><circle class="fa" cx="82" cy="50" r="3.5"/><circle class="fa" cx="104" cy="38" r="3.5"/>
<text x="132" y="49">position, common scale</text><text class="s ok" x="378" y="49">bar chart</text>
<text class="s m" x="48" y="82">2</text><path class="ln" d="M66,66 V88 M94,72 V94"/><circle class="fa" cx="74" cy="74" r="3.5"/><circle class="fa" cx="102" cy="80" r="3.5"/>
<text x="132" y="83">position, non-aligned scale</text>
<text class="s m" x="48" y="116">3</text><rect class="fa" x="66" y="104" width="40" height="6"/><rect class="fa" x="80" y="116" width="32" height="6"/>
<text x="132" y="117">length</text>
<text class="s m" x="48" y="150">4</text><path class="la" d="M66,158 H112 M66,158 L104,144 M66,158 L92,136"/>
<text x="132" y="151">angle and slope</text><text class="s wa" x="378" y="151">pie chart</text>
<text class="s m" x="48" y="184">5</text><circle class="fa" cx="76" cy="180" r="6"/><circle class="fa" cx="102" cy="180" r="11"/>
<text x="132" y="185">area</text><text class="s wa" x="378" y="185">pie chart</text>
<text class="s m" x="48" y="218">6</text><rect class="fa" x="66" y="206" width="16" height="16" opacity="0.3"/><rect class="fa" x="92" y="206" width="16" height="16" opacity="0.9"/>
<text x="132" y="219">volume, density, saturation</text>
<text class="s m" x="48" y="252">7</text><rect class="fa" x="66" y="240" width="16" height="16"/><rect class="fo" x="92" y="240" width="16" height="16"/>
<text x="132" y="253">color hue</text>
</svg>
<figcaption>Bars sit at the top of the ladder because they use position on one shared scale; pies need angle and area, which sit lower.</figcaption>
</figure>

### Source 2: Atlassian — Essential chart types for data visualization
**URL:** https://www.atlassian.com/data/charts/essential-chart-types-for-data-visualization
- Stephen Few's framing: "four major encodings for numeric values, indicating positional value via bars, lines, points, and boxes. So we'll start off with four basic chart types, one for each of these value-encoding means."
- Bar chart: "values are indicated by the length of bars... a good option when you have a lot of bars to plot."
- Line chart: "show changes in value across continuous measurements, such as those made over time."
- Scatter plot: "displays values on two numeric variables using points positioned on two axes... great for identifying outlier points and possible gaps in the data."
- Box plot: "summarize the distribution of values within measured groups... most commonly seen when we have multiple groups to compare to one another."
- Histogram: "if the groups depicted in a bar chart are actually continuous numeric ranges, we can push the bars together to generate a histogram... demonstrate the distribution of variables."
- Heatmap: "presents a grid of values based on two variables of interest... an interesting alternative to a scatter plot when there are a lot of data points to plot."
- Specialist: pie ("usually difficult to get a good idea of exact slice sizes" but excels at part-to-whole), funnel, bullet, map-based.

### Source 3: Datawrapper — A friendly guide to choosing a chart type
**URL:** https://www.datawrapper.de/blog/chart-types-guide
- The framing: "The chart's main statement becomes a compass" for picking the type.
- The goal families: developments over time (line, area, column, stacked, grouped), shares (pie's part-to-whole, with "A 3% difference between two categories can be easy to spot in a bar chart, but practically invisible in a pie or donut"), absolute numbers (bar charts "perfect for these kinds of comparisons"), correlations (scatter plots, bubble charts, 2D histograms).
- The complexity ramp (CO₂ example): "Consider introducing readers to a topic with simple visualizations and statements, and only then increase the complexity of your charts." The three charts: line chart (statement), arrow plot (which item changed most), scatter plot (the harder, final chart).
- "Those basic chart types make comparing data really easy. And readers are already used to them, whereas fancy types like stream or slope charts require a bit of a learning curve."

<figure class="dg">
<svg viewBox="0 0 440 166" role="img" aria-label="The complexity ramp from the CO2 example: first a simple line chart that makes the statement, then an arrow plot showing which item changed most, and only last the harder scatter plot."><title>The complexity ramp from the CO2 example: first a simple line chart that makes the statement, then an arrow plot showing which item changed most, and only last the harder scatter plot.</title><desc>Open with the easiest chart that makes the point, and add harder charts only after the reader has the basics.</desc>
<defs><marker id="d169c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d169d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="14" y="20" width="116" height="96" rx="6"/>
<path class="ln" d="M26,32 V104 H120"/><path class="lo" d="M30,96 L50,88 L70,80 L90,64 L114,44"/>
<path class="la" d="M134,68 H156" marker-end="url(#d169c)"/>
<rect class="bx" x="162" y="20" width="116" height="96" rx="6"/>
<circle class="fm" cx="182" cy="40" r="3"/><path class="ln" d="M182,40 H222" marker-end="url(#d169d)"/>
<circle class="fm" cx="190" cy="62" r="3"/><path class="ln" d="M190,62 H210" marker-end="url(#d169d)"/>
<circle class="fa" cx="176" cy="84" r="3"/><path class="la" d="M176,84 H262" marker-end="url(#d169c)"/>
<path class="la" d="M282,68 H304" marker-end="url(#d169c)"/>
<rect class="bxw" x="310" y="20" width="116" height="96" rx="6"/>
<path class="ln" d="M322,32 V104 H416"/>
<circle class="fm" cx="334" cy="92" r="3"/><circle class="fm" cx="346" cy="76" r="3"/><circle class="fm" cx="356" cy="88" r="3"/><circle class="fm" cx="366" cy="60" r="3"/><circle class="fm" cx="378" cy="70" r="3"/><circle class="fm" cx="388" cy="48" r="3"/><circle class="fm" cx="400" cy="56" r="3"/><circle class="fm" cx="406" cy="40" r="3"/>
<text class="s" x="72" y="138" text-anchor="middle">1 line chart</text><text class="s m" x="72" y="156" text-anchor="middle">the statement</text>
<text class="s" x="220" y="138" text-anchor="middle">2 arrow plot</text><text class="s m" x="220" y="156" text-anchor="middle">who changed most</text>
<text class="s" x="368" y="138" text-anchor="middle">3 scatter</text><text class="s m" x="368" y="156" text-anchor="middle">harder, last</text>
</svg>
<figcaption>Open with the easiest chart that makes the point, and add harder charts only after the reader has the basics.</figcaption>
</figure>

## The single fact

**Mechanism of chart selection: identify the statement first (the compass), match it to the goal family with the variables you have (time, shares, absolute numbers, correlations), and then order by the Cleveland–McGill perception scale — position along a common scale (bar length) is the easiest to read of all, color hue the hardest — so the house-price chapter moves from bar chart and histogram (the easiest encodings), through scatter plot and box plot (the relationships asked about the Ames data), and only then to heatmap and scatter groups (the hardest encodings).**

## What is still missing

- The decision tree by exact data shape (one categorical vs one numeric, two categoricals, two numerics) with per-leaf verdicts — the Datawrapper guide and the Berkeley guide point to it; the DataTable flow is covered next (what the chart shows per column type)
- A detailed discussion of which chart fails where (e.g. pie with many categories, scatter with >10k dots) — covered partially in the Berkeley guide.
- The accessibility layer (colorblind-safe palettes, what the exact data needs) — belongs to leaf 172 "The Color Problem Nobody Talks About."

## Next targets

- Item 171: "Seaborn — Statistical Visualization Without the Suffering" (the library that lets you draw these families from the Ames example without matplotlib boilerplate)
- Item 172: "The Color Problem Nobody Talks About" (why color, not shape, is where most chart decisions fail)
- Item 173: "Interactive Visualization — Plotly and When You Actually Need It" (interactivity for the correlations that no static chart shows)
