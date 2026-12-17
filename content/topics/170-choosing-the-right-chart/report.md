# 170 — Choosing the Right Chart

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

How to pick the chart, which is the skill that turns this entire plotting chapter from "learn to draw" into "learn to communicate". The decision rests on three inputs: **the statement the chart must communicate** (what does the reader need to take away), **the variables you have** (string/categorical vs numeric), and **the audience's ability to read the encoding**. The result is a family-by-function list: change over time needs a line or column chart; shares need a bar chart (the pie chart is easy to name but hard to read — a 3-percentage-point difference is "practically invisible" in a pie but "easy to spot" in a bar); absolute comparisons need a bar chart; correlations need a scatter plot. The perceptual evidence behind the ordering comes from Cleveland & McGill (1985), who measured which visual encodings humans find easiest to read: position along a common scale (bar length) is the easiest of all; length is next; angle, area, volume/density/saturation, and color hue get progressively harder. A bar chart is the default for this reason. The house-price data will use exactly these families in sequence: bar chart (counts by style or neighborhood), histogram (distribution of price), scatter (price vs GrLivArea / OverallQual), box plot (price vs category), heatmap (correlation of top features). The rule that ties everything together is the Datawrapper complexity ramp: "introducing readers to a topic with simple visualizations and statements, and only then increase the complexity."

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
