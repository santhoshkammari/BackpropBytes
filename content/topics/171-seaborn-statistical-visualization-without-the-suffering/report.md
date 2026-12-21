# 171 — Seaborn — Statistical Visualization Without the Suffering

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The library that lets you draw with the Ames house-price example without writing thousands of lines of matplotlib boilerplate: **seaborn**. The operating fact, stated three ways. Official docs: "Seaborn is a library for making statistical graphics in Python. It builds on top of matplotlib and integrates closely with pandas data structures." GeeksforGeeks: "Conceptualized and built originally at the Stanford University, this library sits on top of matplotlib... Built-in themes aid better visualization; Statistical functions aiding better data insights; Better aesthetics and built-in plots; Helpful documentation with effective examples." Code Labs Academy: "It provides a high-level interface for statistical plots, so you spend less time on boilerplate code and more time understanding your data." Why the title says "without the Suffering": the suffering was the manual thing in matplotlib — setting themes, legend entries, colors, axis labels; seaborn solves it with `sns.set_theme()`, declarative `relplot`/`catplot`/`displot` calls, and automatic statistical aggregation — bootstrapped confidence intervals and regression lines are computed for you inside the call. The library's plotting space is organized into three families: **categorical** (`catplot`: count, bar, strip, swarm, box, violin), **distribution** (`histplot`, `kdeplot`, `ecdfplot`, or `displot`), and **relational** (`relplot`: scatter, line). A single figure carries more variables through `hue` (color), `size`, `style`, and `col`/`row` faceting. In the house-price branch, `relplot` is the scatter, `catplot(kind="box")` is the group-by-neighborhood comparison, `displot(x=SalePrice)` is the distribution, and `pairplot` is the all-pairs view. Every seaborn call ends up drawing through matplotlib — "Behind the scenes, seaborn uses matplotlib to draw its plots" — so the geology of the anatomy chapter (Figure, Axes, Artists) is still there, only now you own the labels and the axes.

<figure class="dg">
<svg viewBox="0 0 430 324" role="img" aria-label="Seaborn layers: you write a pandas DataFrame and one seaborn call such as sns.relplot with column names. Seaborn maps the names to x, y, hue, size and col and computes statistics such as the mean, bootstrapped confidence intervals and regression fits. Matplotlib then draws the Figure, Axes and Artists, giving the plot."><title>Seaborn layers: you write a pandas DataFrame and one seaborn call such as sns.relplot with column names. Seaborn maps the names to x, y, hue, size and col and computes statistics such as the mean, bootstrapped confidence intervals and regression fits. Matplotlib then draws the Figure, Axes and Artists, giving the plot.</title><desc>You give a table and column names; seaborn does the mapping and the statistics, and matplotlib still does the drawing underneath.</desc>
<defs><marker id="d170a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="280" height="34" rx="6"/><text x="160" y="36" text-anchor="middle">pandas DataFrame</text>
<path class="la" d="M160,48 V68" marker-end="url(#d170a)"/>
<rect class="bxa" x="20" y="70" width="280" height="34" rx="6"/><text class="mono" x="160" y="92" text-anchor="middle">sns.relplot(data=df, ...)</text>
<path class="la" d="M160,104 V124" marker-end="url(#d170a)"/>
<rect class="bx" x="20" y="126" width="280" height="76" rx="6"/>
<text class="h" x="30" y="148">seaborn</text>
<text class="s" x="30" y="170">names → x, y, hue, size, col</text>
<text class="s" x="30" y="190">stats: mean, bootstrap CI, fit</text>
<path class="la" d="M160,202 V222" marker-end="url(#d170a)"/>
<rect class="bx" x="20" y="224" width="280" height="54" rx="6"/>
<text class="h" x="30" y="246">matplotlib</text>
<text class="s" x="30" y="266">Figure → Axes → Artists</text>
<path class="la" d="M160,278 V298" marker-end="url(#d170a)"/>
<rect class="bxo" x="100" y="300" width="120" height="20" rx="6"/><text class="s ok" x="160" y="315" text-anchor="middle">the plot</text>
<path class="ln" d="M312,16 H318 V102 H312"/><text class="s ac" x="326" y="56">you write</text><text class="s m" x="326" y="74">names only</text>
<path class="ln" d="M312,128 H318 V276 H312"/><text class="s" x="326" y="196">done for</text><text class="s" x="326" y="214">you</text>
</svg>
<figcaption>You give a table and column names; seaborn does the mapping and the statistics, and matplotlib still does the drawing underneath.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 340" role="img" aria-label="The relplot call on the tips data: total_bill goes to the x axis, tip to the y axis, time to columns so there is one panel for Lunch and one for Dinner, smoker to both color and marker shape, and size to marker size. The result is two scatter panels."><title>The relplot call on the tips data: total_bill goes to the x axis, tip to the y axis, time to columns so there is one panel for Lunch and one for Dinner, smoker to both color and marker shape, and size to marker size. The result is two scatter panels.</title><desc>Each column name gets one job; seaborn picks the colors, shapes, sizes and panels, and you never set a marker by hand.</desc>
<defs><marker id="d170b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="18">column</text><text class="s m" x="160" y="18">role in the plot</text>
<rect class="bxa" x="20" y="28" width="100" height="24" rx="4"/><text class="s mono" x="70" y="45" text-anchor="middle">total_bill</text>
<path class="ln" d="M120,40 H150" marker-end="url(#d170b)"/><text class="s" x="160" y="45">x axis</text>
<rect class="bxa" x="20" y="58" width="100" height="24" rx="4"/><text class="s mono" x="70" y="75" text-anchor="middle">tip</text>
<path class="ln" d="M120,70 H150" marker-end="url(#d170b)"/><text class="s" x="160" y="75">y axis</text>
<rect class="bxa" x="20" y="88" width="100" height="24" rx="4"/><text class="s mono" x="70" y="105" text-anchor="middle">time</text>
<path class="ln" d="M120,100 H150" marker-end="url(#d170b)"/><text class="s" x="160" y="105">col: one panel per value</text>
<rect class="bxa" x="20" y="118" width="100" height="24" rx="4"/><text class="s mono" x="70" y="135" text-anchor="middle">smoker</text>
<path class="ln" d="M120,130 H150" marker-end="url(#d170b)"/><text class="s" x="160" y="135">hue + style: color, shape</text>
<rect class="bxa" x="20" y="148" width="100" height="24" rx="4"/><text class="s mono" x="70" y="165" text-anchor="middle">size</text>
<path class="ln" d="M120,160 H150" marker-end="url(#d170b)"/><text class="s" x="160" y="165">marker size</text>
<text class="s m" x="118" y="198" text-anchor="middle">time = Lunch</text><text class="s m" x="322" y="198" text-anchor="middle">time = Dinner</text>
<rect class="bx" x="30" y="206" width="176" height="104"/><rect class="bx" x="234" y="206" width="176" height="104"/>
<circle class="fa" cx="58" cy="286" r="3"/><circle class="fa" cx="84" cy="270" r="5"/><circle class="fa" cx="120" cy="252" r="4"/><circle class="fa" cx="170" cy="226" r="6"/>
<rect class="fo" x="68" y="279" width="7" height="7"/><rect class="fo" x="104" y="262" width="9" height="9"/><rect class="fo" x="140" y="246" width="7" height="7"/>
<circle class="fa" cx="266" cy="280" r="4"/><circle class="fa" cx="300" cy="258" r="6"/><circle class="fa" cx="350" cy="240" r="4"/><circle class="fa" cx="388" cy="218" r="6"/>
<rect class="fo" x="280" y="268" width="9" height="9"/><rect class="fo" x="324" y="252" width="7" height="7"/><rect class="fo" x="362" y="230" width="9" height="9"/>
<text class="s m" x="118" y="328" text-anchor="middle">total_bill →</text><text class="s m" x="322" y="328" text-anchor="middle">total_bill →</text>
</svg>
<figcaption>Each column name gets one job; seaborn picks the colors, shapes, sizes and panels, and you never set a marker by hand.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 450 330" role="img" aria-label="Seaborn's three families. relplot draws scatter and line, used for price versus living area. displot draws hist, kde and ecdf, used for the spread of SalePrice. catplot draws strip, swarm, box, violin, bar and count, used for price by neighborhood."><title>Seaborn's three families. relplot draws scatter and line, used for price versus living area. displot draws hist, kde and ecdf, used for the spread of SalePrice. catplot draws strip, swarm, box, violin, bar and count, used for price by neighborhood.</title><desc>Three figure-level functions cover most charts; the kind argument picks the exact plot inside each family.</desc>
<rect class="bxa" x="14" y="14" width="134" height="30" rx="6"/><text class="mono" x="81" y="34" text-anchor="middle">relplot</text>
<rect class="bxa" x="158" y="14" width="134" height="30" rx="6"/><text class="mono" x="225" y="34" text-anchor="middle">displot</text>
<rect class="bxa" x="302" y="14" width="134" height="30" rx="6"/><text class="mono" x="369" y="34" text-anchor="middle">catplot</text>
<text class="s m" x="81" y="62" text-anchor="middle">relation</text><text class="s m" x="225" y="62" text-anchor="middle">distribution</text><text class="s m" x="369" y="62" text-anchor="middle">groups</text>
<path class="ln" d="M81,44 V48 M225,44 V48 M369,44 V48"/>
<rect class="bx" x="34" y="72" width="94" height="24" rx="4"/><text class="s" x="81" y="89" text-anchor="middle">scatter</text>
<rect class="bx" x="34" y="100" width="94" height="24" rx="4"/><text class="s" x="81" y="117" text-anchor="middle">line</text>
<rect class="bx" x="178" y="72" width="94" height="24" rx="4"/><text class="s" x="225" y="89" text-anchor="middle">hist</text>
<rect class="bx" x="178" y="100" width="94" height="24" rx="4"/><text class="s" x="225" y="117" text-anchor="middle">kde</text>
<rect class="bx" x="178" y="128" width="94" height="24" rx="4"/><text class="s" x="225" y="145" text-anchor="middle">ecdf</text>
<rect class="bx" x="322" y="72" width="94" height="24" rx="4"/><text class="s" x="369" y="89" text-anchor="middle">strip</text>
<rect class="bx" x="322" y="100" width="94" height="24" rx="4"/><text class="s" x="369" y="117" text-anchor="middle">swarm</text>
<rect class="bx" x="322" y="128" width="94" height="24" rx="4"/><text class="s" x="369" y="145" text-anchor="middle">box</text>
<rect class="bx" x="322" y="156" width="94" height="24" rx="4"/><text class="s" x="369" y="173" text-anchor="middle">violin</text>
<rect class="bx" x="322" y="184" width="94" height="24" rx="4"/><text class="s" x="369" y="201" text-anchor="middle">bar</text>
<rect class="bx" x="322" y="212" width="94" height="24" rx="4"/><text class="s" x="369" y="229" text-anchor="middle">count</text>
<text class="s m" x="225" y="196" text-anchor="middle">pick one with</text><text class="s mono m" x="225" y="214" text-anchor="middle">kind="..."</text>
<path class="gr" d="M14,250 H436"/>
<text class="s m" x="14" y="270">Ames use:</text>
<rect class="bxo" x="14" y="280" width="134" height="40" rx="6"/><text class="s ok" x="81" y="297" text-anchor="middle">price vs</text><text class="s ok" x="81" y="313" text-anchor="middle">GrLivArea</text>
<rect class="bxo" x="158" y="280" width="134" height="40" rx="6"/><text class="s ok" x="225" y="297" text-anchor="middle">spread of</text><text class="s ok" x="225" y="313" text-anchor="middle">SalePrice</text>
<rect class="bxo" x="302" y="280" width="134" height="40" rx="6"/><text class="s ok" x="369" y="297" text-anchor="middle">price by</text><text class="s ok" x="369" y="313" text-anchor="middle">neighborhood</text>
</svg>
<figcaption>Three figure-level functions cover most charts; the kind argument picks the exact plot inside each family.</figcaption>
</figure>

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
