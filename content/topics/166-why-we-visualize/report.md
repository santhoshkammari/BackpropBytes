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

<figure class="dg">
<svg viewBox="0 0 440 236" role="img" aria-label="Data goes into a repeated exploring loop that finds trends, patterns and outliers; the findings are then explained to others as a clear story, which leads to better decisions."><title>Data goes into a repeated exploring loop that finds trends, patterns and outliers; the findings are then explained to others as a clear story, which leads to better decisions.</title><desc>Exploring is for you and repeats; explaining comes after, for other people.</desc>
<defs><marker id="d165a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d165b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d165c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="40" width="90" height="40" rx="5"/>
<text x="55.0" y="64.9" text-anchor="middle">data</text>
<path class="ln" d="M100,60 H148" marker-end="url(#d165a)"/>
<rect class="bxa" x="150" y="40" width="140" height="40" rx="5"/>
<text x="220.0" y="64.9" text-anchor="middle">Explore</text>
<path class="la" d="M262,40 C262,6 178,6 178,38" marker-end="url(#d165b)"/>
<text class="s ac" x="220" y="32" text-anchor="middle">repeat</text>
<path class="ln" d="M290,60 H328" marker-end="url(#d165a)"/>
<rect class="bx" x="330" y="40" width="100" height="40" rx="5"/>
<text x="380.0" y="64.9" text-anchor="middle">findings</text>
<text class="s m" x="220" y="100" text-anchor="middle">for you: find trends,</text>
<text class="s m" x="220" y="116" text-anchor="middle">patterns, outliers</text>
<path class="ln" d="M380,80 V146" marker-end="url(#d165a)"/>
<rect class="bxo" x="280" y="148" width="150" height="40" rx="5"/>
<text x="355.0" y="172.9" text-anchor="middle">Explain</text>
<text class="s m" x="355" y="208" text-anchor="middle">for others:</text>
<text class="s m" x="355" y="224" text-anchor="middle">tell a clear story</text>
<path class="lo" d="M280,168 H182" marker-end="url(#d165c)"/>
<rect class="bx" x="30" y="148" width="150" height="40" rx="5"/>
<text x="105.0" y="172.9" text-anchor="middle">better decisions</text>
</svg>
<figcaption>Exploring is for you and repeats; explaining comes after, for other people.</figcaption>
</figure>

- The five big-data benefits: simplification, quick insights, better decision making, interactive exploration, storytelling.
- A worked dataset (Haberman's Survival Data, 306 rows): a bar chart shows class imbalance; a PDF split shows age-vs-survival; a box-plot shows survivors have fewer nodes; a scatter-plot suggests 0 nodes → survival but the box-plot is misleading; a violin-plot resolves the mislead — "From the plot above, we see that there are non-survivors with 0 nodes!" The article ends on the maxim: "Visualize to understand. Visualize to explain your understanding."

<figure class="dg">
<svg viewBox="0 0 440 298" role="img" aria-label="Five plots of the Haberman survival data in order: a bar chart shows class imbalance, a PDF shows age against survival, a box plot shows survivors have fewer nodes, a scatter plot suggests 0 nodes means survival, and a violin plot shows some patients with 0 nodes died."><title>Five plots of the Haberman survival data in order: a bar chart shows class imbalance, a PDF shows age against survival, a box plot shows survivors have fewer nodes, a scatter plot suggests 0 nodes means survival, and a violin plot shows some patients with 0 nodes died.</title><desc>Each new plot on Haberman's data corrects or adds to the last; the violin plot catches what the earlier plots hid.</desc>
<rect class="bx" x="14" y="14" width="84" height="46" rx="4"/>
<rect class="bxa" x="32" y="22" width="18" height="34" rx="0"/>
<rect class="bxa" x="62" y="44" width="18" height="12" rx="0"/>
<path class="gr" d="M14,56 H98"/>
<text x="112" y="42">1. bar: classes not balanced</text>
<rect class="bx" x="14" y="70" width="84" height="46" rx="4"/>
<path class="la" d="M22,112 C38,76 52,76 70,112"/>
<path class="ln dash" d="M38,112 C56,84 70,84 90,112"/>
<path class="gr" d="M14,112 H98"/>
<text x="112" y="98">2. PDF: age vs survival</text>
<rect class="bx" x="14" y="126" width="84" height="46" rx="4"/>
<path class="ln" d="M38,166 V142 M62,162 V132"/>
<rect class="bxa" x="31" y="154" width="14" height="10" rx="0"/>
<rect class="bxa" x="55" y="140" width="14" height="16" rx="0"/>
<path class="gr" d="M14,168 H98"/>
<text x="112" y="154">3. box: survivors, fewer nodes</text>
<rect class="bx" x="14" y="182" width="84" height="46" rx="4"/>
<circle class="fm" cx="26" cy="222" r="2.5"/>
<circle class="fm" cx="34" cy="222" r="2.5"/>
<circle class="fm" cx="42" cy="221" r="2.5"/>
<circle class="fm" cx="30" cy="212" r="2.5"/>
<circle class="fm" cx="50" cy="216" r="2.5"/>
<circle class="fm" cx="58" cy="204" r="2.5"/>
<circle class="fm" cx="66" cy="218" r="2.5"/>
<circle class="fm" cx="74" cy="198" r="2.5"/>
<circle class="fm" cx="82" cy="210" r="2.5"/>
<circle class="fm" cx="48" cy="194" r="2.5"/>
<path class="gr" d="M14,224 H98"/>
<text class="wa" x="112" y="210">4. scatter: 0 nodes = lived?</text>
<rect class="bx" x="14" y="238" width="84" height="46" rx="4"/>
<path class="bxa" d="M56,280 C26,280 28,266 48,262 C51,256 51,246 56,242 C61,246 61,256 64,262 C84,266 86,280 56,280 Z"/>
<path class="gr" d="M14,280 H98"/>
<text class="ok" x="112" y="266">5. violin: some 0-node cases died</text>
</svg>
<figcaption>Each new plot on Haberman's data corrects or adds to the last; the violin plot catches what the earlier plots hid.</figcaption>
</figure>

- Common mistakes: using a visual when it isn't needed, confusing correlation with causation, 3-D visuals that distort data.

### Source 3: Han & Kwak — Mastering data visualization with Python (PMC)
**URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC10728683/
- "Data visualization refers to the graphical representation of 'raw' data and simple summary information. It is also useful for data cleaning, exploration of data structures, outlier detection, clustering and pattern discovery, evaluation of modeling results, and presenting findings. Owing to these benefits, effective visualization aids researchers in understanding their data and conveying insights."
- "However, interpreting graphics requires experience, and to prevent overinterpretation, statistical knowledge is necessary."
- Research-frame benefits: "Data exploration" (complex datasets understood more easily), "Identifying trends and anomalies" (trends, outliers, extreme values), "Effective communication" (complex concepts presented in "a visual and intuitive manner, enabling smooth communication").
- The tools in the Python stack: Matplotlib — "the most popular data visualization library in Python... a comprehensive package with all the modules and libraries included, and it offers great flexibility to precisely control the arrangement and visual appearance of objects within plots." Seaborn — "based on Matplotlib and closely integrated with numpy and pandas data structures... a specialized interface for creating statistical graphics. Seaborn provides simpler syntax and more appealing designs than Matplotlib. It automatically maps data values to visual attributes like color, size, and style, and internally computes statistical transformations."
- The variable-type → chart-type mapping (continuous → histogram, categorical → count plot, continuous/continuous → scatter, categorical/continuous → violin/strip/swarm).

<figure class="dg">
<svg viewBox="0 0 466 228" role="img" aria-label="Decision tree: one continuous variable gives a histogram, one categorical a count plot; two continuous give a scatter plot, categorical plus continuous give a violin, strip or swarm plot."><title>Decision tree: one continuous variable gives a histogram, one categorical a count plot; two continuous give a scatter plot, categorical plus continuous give a violin, strip or swarm plot.</title><desc>The kind of variable picks the chart: count and type of variables lead to one chart family.</desc>
<defs><marker id="d165d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="144" y="10" width="172" height="32" rx="5"/>
<text x="230.0" y="30.9" text-anchor="middle">How many variables?</text>
<rect class="bx" x="40" y="78" width="140" height="32" rx="5"/>
<text x="110.0" y="98.9" text-anchor="middle">one</text>
<rect class="bx" x="280" y="78" width="140" height="32" rx="5"/>
<text x="350.0" y="98.9" text-anchor="middle">two</text>
<path class="ln" d="M210,42 L118,76" marker-end="url(#d165d)"/>
<path class="ln" d="M250,42 L342,76" marker-end="url(#d165d)"/>
<rect class="bxo" x="10" y="150" width="106" height="66" rx="5"/>
<text class="s m" x="63" y="168" text-anchor="middle">continuous</text>
<text x="63" y="190" text-anchor="middle">histogram</text>
<rect class="bxo" x="122" y="150" width="106" height="66" rx="5"/>
<text class="s m" x="175" y="168" text-anchor="middle">categorical</text>
<text x="175" y="190" text-anchor="middle">count plot</text>
<rect class="bxo" x="238" y="150" width="106" height="66" rx="5"/>
<text class="s m" x="291" y="168" text-anchor="middle">cont + cont</text>
<text x="291" y="190" text-anchor="middle">scatter</text>
<rect class="bxo" x="350" y="150" width="106" height="66" rx="5"/>
<text class="s m" x="403" y="168" text-anchor="middle">cat + cont</text>
<text class="s" x="403" y="190" text-anchor="middle">violin,</text>
<text class="s" x="403" y="206" text-anchor="middle">strip, swarm</text>
<path class="ln" d="M90,110 L65,148" marker-end="url(#d165d)"/>
<path class="ln" d="M130,110 L172,148" marker-end="url(#d165d)"/>
<path class="ln" d="M330,110 L293,148" marker-end="url(#d165d)"/>
<path class="ln" d="M370,110 L401,148" marker-end="url(#d165d)"/>
</svg>
<figcaption>The kind of variable picks the chart: count and type of variables lead to one chart family.</figcaption>
</figure>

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
