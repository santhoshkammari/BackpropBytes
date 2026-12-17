# 166 — Why We Visualize

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Why data visualization exists at all — the two purposes that every visualization serves (exploratory discovery and explanatory communication), what visualization gives that raw numbers do not (finding patterns and outliers faster than tables can show), and how the Python stack answers the "why" with tools: matplotlib (the foundational, flexible plotting library), seaborn (statistical graphics on top of matplotlib), and later in this chapter, plotly (interactivity). This is the first leaf of the Visualization, SQL & Postgres chapter; it does not yet describe how to draw a chart — that comes in 167 (Figure/Axes anatomy) and 171 (seaborn) — but it explains why the drawing happens in Python at all.

## Deep reads

### Source 1: GeeksforGeeks — Introduction to Data Visualization
**URL:** https://www.geeksforgeeks.org/data-visualization/data-visualization-and-its-importance/
- "Data visualization uses charts, graphs and maps to present information clearly and simply. It turns complex data into visuals that are easy to understand. With large amounts of data in every industry, visualization helps spot patterns and trends quickly, leading to faster and smarter decisions."
- The five reasons for importance: (1) "Simplifies Complex Data" — "turns large and complicated data into visual formats like charts and graphs"; (2) "Reveals Patterns and Trends" — "identify trends, relationships and patterns that are not easily seen in raw data or tables"; (3) "Saves Time" — "Visuals allow quicker interpretation of data, helping users spot key information at a glance instead of manually scanning through numbers"; (4) "Improves Communication" — "make it easier to explain data insights to others, especially those who may not be familiar with the technical details"; (5) "Tells a Clear Story" — "guide the audience through the information step-by-step."
- Use cases: business analytics (KPIs, sales), healthcare (patient records, disease outbreaks), sports (player stats), retail/e-commerce (sales, inventory).
- Constraints: data quality, over-simplification, choosing the right visualization, overload of information.
- Best practices: audience-centric design, design clarity and consistency, providing context, interactive and accessible design.

### Source 2: Analytics Vidhya — A Complete Beginner's Guide to Data Visualization
**URL:** https://www.analyticsvidhya.com/blog/2021/04/a-complete-beginners-guide-to-data-visualization/
- "Data visualization is a way you can create a story through your data. When data is complex and understanding the micro-details is essential, the best way is to analyze data through visuals."
- The two purposes, stated as a strict split:
  - "Exploratory data analysis: This is used by data analysts, statisticians, and data scientists to better understand data. As it is rightly called, it is used to explore the hidden trends, patterns in data."
  - "Explanatory data analysis: Once the analysts understand the data and find their results, the best way to convey their ideas and findings is through visuals! This is used to craft a story that will appeal to the viewer offering deeper insights."
- The five big-data benefits: simplification, quick insights, better decision making, interactive exploration, storytelling.
- A worked dataset (Haberman's Survival Data, 306 rows): a bar chart shows class imbalance; a PDF split shows age-vs-survival; a box-plot shows survivors have fewer nodes; a scatter-plot suggests 0 nodes → survival but the box-plot is misleading; a violin-plot resolves the mislead — "From the plot above, we see that there are non-survivors with 0 nodes!" The article ends on the maxim: "Visualize to understand. Visualize to explain your understanding."
- Common mistakes: using a visual when it isn't needed, confusing correlation with causation, 3-D visuals that distort data.

### Source 3: Han & Kwak — Mastering data visualization with Python (PMC)
**URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC10728683/
- "Data visualization refers to the graphical representation of 'raw' data and simple summary information. It is also useful for data cleaning, exploration of data structures, outlier detection, clustering and pattern discovery, evaluation of modeling results, and presenting findings. Owing to these benefits, effective visualization aids researchers in understanding their data and conveying insights."
- "However, interpreting graphics requires experience, and to prevent overinterpretation, statistical knowledge is necessary."
- Research-frame benefits: "Data exploration" (complex datasets understood more easily), "Identifying trends and anomalies" (trends, outliers, extreme values), "Effective communication" (complex concepts presented in "a visual and intuitive manner, enabling smooth communication").
- The tools in the Python stack: Matplotlib — "the most popular data visualization library in Python... a comprehensive package with all the modules and libraries included, and it offers great flexibility to precisely control the arrangement and visual appearance of objects within plots." Seaborn — "based on Matplotlib and closely integrated with numpy and pandas data structures... a specialized interface for creating statistical graphics. Seaborn provides simpler syntax and more appealing designs than Matplotlib. It automatically maps data values to visual attributes like color, size, and style, and internally computes statistical transformations."
- The variable-type → chart-type mapping (continuous → histogram, categorical → count plot, continuous/continuous → scatter, categorical/continuous → violin/strip/swarm).

## The single fact

**We visualize because data is not itself the thing the human brain can inspect: the purpose is the two doers — exploration (finding hidden trends, patterns, outliers, and distributions) and explanation (telling a story that the reader can absorb — visualization helps spot patterns and trends quickly, saving time and improving communication); the Python stack answers the 'why' with matplotlib's full flexibility for one-off plotting, seaborn's statistical graphics built on top of it, and plotly's later addition of interactivity — and the evidence is strongest when a chart on a real dataset shows something no summary statistic showed.**

## What is still missing

- Interactive exploration: plotly is not covered by any of these three sources (it is the next leaf after seaborn in the tree)
- Tufte-style design theory and the aesthetics of charts (best-practice depth, not list depth)
- Publication-grade color theory (the "color problem" leaf 172 covers this)
- The historians of data visualization (William Playfair, Florence Nightingale) — not covered by these sources

## Next targets

- Item 167/168: The Anatomy of a Plot — Figure, Axes (the matplotlib object model), and item 169: Our Running Example — Predicting H (the example that the whole plotting branch runs on)
- The "Choosing the Right Chart" leaf at 170
