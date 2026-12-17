# 171 — Seaborn — Statistical Visualization Without the Suffering

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The library that lets you draw with the Ames house-price example without writing thousands of lines of matplotlib boilerplate: **seaborn**. The operating fact, stated three ways. Official docs: "Seaborn is a library for making statistical graphics in Python. It builds on top of matplotlib and integrates closely with pandas data structures." GeeksforGeeks: "Conceptualized and built originally at the Stanford University, this library sits on top of matplotlib... Built-in themes aid better visualization; Statistical functions aiding better data insights; Better aesthetics and built-in plots; Helpful documentation with effective examples." Code Labs Academy: "It provides a high-level interface for statistical plots, so you spend less time on boilerplate code and more time understanding your data." Why the title says "without the Suffering": the suffering was the manual thing in matplotlib — setting themes, legend entries, colors, axis labels; seaborn solves it with `sns.set_theme()`, declarative `relplot`/`catplot`/`displot` calls, and automatic statistical aggregation — bootstrapped confidence intervals and regression lines are computed for you inside the call. The library's plotting space is organized into three families: **categorical** (`catplot`: count, bar, strip, swarm, box, violin), **distribution** (`histplot`, `kdeplot`, `ecdfplot`, or `displot`), and **relational** (`relplot`: scatter, line). A single figure carries more variables through `hue` (color), `size`, `style`, and `col`/`row` faceting. In the house-price branch, `relplot` is the scatter, `catplot(kind="box")` is the group-by-neighborhood comparison, `displot(x=SalePrice)` is the distribution, and `pairplot` is the all-pairs view. Every seaborn call ends up drawing through matplotlib — "Behind the scenes, seaborn uses matplotlib to draw its plots" — so the geology of the anatomy chapter (Figure, Axes, Artists) is still there, only now you own the labels and the axes.

## Deep reads

### Source 1: Seaborn official docs — An introduction to seaborn
**URL:** https://seaborn.pydata.org/tutorial/introduction.html
- "Seaborn is a library for making statistical graphics in Python. It builds on top of matplotlib and integrates closely with pandas data structures."
- "Seaborn helps you explore and understand your data. Its plotting functions operate on dataframes and arrays containing whole datasets and internally perform the necessary semantic mapping and statistical aggregation to produce informative plots."
- "Its dataset-oriented, declarative API lets you focus on what the different elements of your plots mean, rather than on the details of how to draw them."
- Single-call example: `sns.relplot(data=tips, x="total_bill", y="tip", col="time", hue="smoker", style="smoker", size="size")` — "we provided only the names of the variables and their roles in the plot. Unlike when using matplotlib directly, it wasn't necessary to specify attributes of the plot elements."
- "Behind the scenes, seaborn uses matplotlib to draw its plots."
- Feature areas: relational plots, distribution plots, categorical plots, regression plots, multi-plot grids, figure theming, color palettes.
- Statistical estimation: "When statistical values are estimated, seaborn will use bootstrapping to compute confidence intervals and draw error bars representing the uncertainty of the estimate." `lmplot` adds a linear regression model and uncertainty.
- Distributional representations: "Classic techniques like histograms and computationally-intensive approaches like kernel density estimation" (`displot`); ECM ("do not depend on bin sizes or bandwidth choice").
- Plots for categorical data: "swarm" (adjusts points so they don't overlap), violin (KDE of sampled distribution), bar (mean + confidence interval).
- Joint views: `jointplot` (single relationship + marginals) and `pairplot` (all pairwise relationships).
- Relationship to matplotlib: "While you can be productive using only seaborn functions, full customization of your graphics will require some knowledge of matplotlib's concepts and API."

### Source 2: GeeksforGeeks — Data Visualisation in Python using Matplotlib and Seaborn
**URL:** https://www.geeksforgeeks.org/data-visualization/data-visualisation-in-python-using-matplotlib-and-seaborn/
- "Conceptualized and built originally at the Stanford University, this library sits on top of matplotlib. In a sense, it has some flavors of matplotlib while from the visualization point, it is much better than matplotlib and has added features as well."
- Seaborn's four advantages: "Built-in themes aid better visualization; Statistical functions aiding better data insights; Better aesthetics and built-in plots; Helpful documentation with effective examples."
- Box plot: "a very good visual representation when it comes to measuring the data distribution. Clearly plots the median values, outliers and the quartiles."
- Scatter plot: "very useful to see if two variables are correlated... Suitable for large data sets; Easier to find data clusters; Better representation of each data point."
- Histogram: "univariate in nature... A bar graph charts actual counts against categories... whereas a histogram displays the same categorical variables in bins."
- Countplot: "a plot between a categorical and a continuous variable... the number of times the categorical is present or simply the frequency; closely linked to a histogram or a bar graph."
- Heatmap: "a multi-variate analysis which comes very handy to have a look at relationship with data points."

### Source 3: Code Labs Academy — Data Visualization in Python with Seaborn
**URL:** https://codelabsacademy.com/en/blog/data-visualization-in-python-with-seaborn/
- "Seaborn is a Python data visualization library built on top of Matplotlib. It provides a high-level interface for statistical plots, so you spend less time on boilerplate code and more time understanding your data."
- "It integrates naturally with Pandas DataFrames and works smoothly with the rest of the scientific Python ecosystem."
- Setup: `sns.set_theme(style="whitegrid")` — "give all plots a clean default style."
- The three families: "Categorical plots compare values between groups or categories... Distribution plots show how a variable is distributed... Relational plots explore relationships between continuous variables."
- Categorical: `catplot` with `kind="count"`, `kind="bar"`, `kind="box"`, `kind="violin"`, `kind="strip"`, `kind="swarm"`.
- Distribution: `histplot` ("groups data into bins and counts how many observations fall into each bin... often the first chart you create for a numeric variable"), `kdeplot` ("very good at revealing multi-modal distributions"), `ecdfplot` ("Every data point contributes directly... they do not depend on bin sizes or bandwidth choice").
- Relational: `relplot` with `kind="scatter"` (correlation, clusters, outliers) and `kind="line"` (time series, sequences).
- More dimensions: "hue maps a third variable to color... size maps a variable to the size of each marker... style maps a categorical variable to marker shape... Faceting with col and row splits the data into multiple small plots, known as facets."

## The single fact

**Seaborn is a thin, declarative layer over matplotlib: `sns.relplot()`, `sns.catplot()`, and `sns.displot()` take a whole DataFrame, map the variable names to the plot, perform the statistical aggregation (mean, bootstrapped CI, regression) internally, and hand the figure to matplotlib to draw so you only manage the question (two categorical, one distribution, one correlation), never the drawing of lines, ticks, or labels.**

## What is still missing

- The seaborn version history — the API has shifted between 0.9 and 0.13 (the GEeksForgeeks article documents 2022-style boxplot/scatter APIs).
- The color palette system — seaborn's palettes are brand new territory; item 172 (The Color Problem) covers them.
- `sns.PairGrid` / `FacetGrid` level control — the official guide covers the lower-level tools, but it's more machinery than our branch needs.

## Next targets

- Item 172: "The Color Problem Nobody Talks About" (why color choice and accessibility are the next problem)
- Item 173: "Interactive Visualization — Plotly and When You Actually Need It" (interactivity for the correlations that no static chart shows)
- Item 174: "Production Patterns — Viz That Doesn't Break at 3am" (saving, sizing, reproducibility)
