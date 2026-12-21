# 173 — Interactive Visualization — Plotly and When You Actually Need It

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The library that turns every static chart from this chapter into something a reader can zoom into, hover over, and filter with their own hands: **plotly**. The operating fact is in Plotly's own words — "Plotly's Python graphing library makes interactive, publication-quality graphs" — and the cost of that fact is in the comparison article's — "Interactive charts are great, but they are heavier than static images... A simple static box plot in a PDF report does not need a full interactive chart bundle." The internal structure of the library has two layers. **Plotly Express** ("designed to automate much of this process... you can generate complex plots with minimal effort by directly passing data to a single function") handles the standard chart family: scatter, line, bar, pie, histogram, box, heatmap, 3D, contour, maps. **Graph objects** ("Plotly requires users to construct plots by specifying each component individually, offering maximum flexibility but requiring more code") hands you the same figure as explicit parts. Both sit on one object — "a Figure object consisting of two main components: data and layout, the data component defines the type of chart and the values you want to visualise, while the layout controls the appearance of the chart (titles, axes, etc.)" — and both vectors of the library end with interactivity everywhere: hover labels, zooming, panning, legend toggles, sliders, dropdowns, and click events are "built into the workflow." At that point the plotly stack adds Dash — "Dash is a Python framework designed explicitly for creating interactive, web-based applications... Plotly handles the Data Visualisation part, rendering interactive charts and graphs directly into the web interface" — because the charts are already web-ready, exporting to HTML is one call away. The answer to the item title's promise, "when you actually need it," comes from the comparison: Plotly's stated strengths are "hover tooltips, zooming, sharing, or dashboard use," and its weaknesses are "lightweight static images by default," "the same low-level print control as Matplotlib," and "small self-contained HTML files" (the JS library is embedded, so the files are large). A comparison of the three layering tools is explicit: "Matplotlib... is highly customisable but lacks built-in interactivity. Seaborn... simplifies the process of creating attractive statistical plots but still doesn't offer the same level of user interaction as Plotly." The house-price branch will therefore use plotly only where the question is not answerable statically — a scatter of 2,930 houses where hovering reveals the exact price and a zoomable view of the Outliers — and keep matplotlib/seaborn for the quiet, final static figures. The rule that ties this leaf to the stack: learn seaborn and matplotlib first, then add plotly when you need interactivity.

<figure class="dg">
<svg viewBox="0 0 440 318" role="img" aria-label="Plotly has two ways in: Plotly Express builds a figure in one call such as px.scatter, and graph objects build each part by hand. Both give one Figure made of data, which is the chart type and values, and layout, which is titles and axes. The Figure can be shown in a notebook, saved as HTML with plotly.js inside, which makes the file large, saved as PNG or SVG, or served in a Dash app."><title>Plotly has two ways in: Plotly Express builds a figure in one call such as px.scatter, and graph objects build each part by hand. Both give one Figure made of data, which is the chart type and values, and layout, which is titles and axes. The Figure can be shown in a notebook, saved as HTML with plotly.js inside, which makes the file large, saved as PNG or SVG, or served in a Dash app.</title><desc>Both APIs build the same Figure object of data plus layout; only the HTML output carries the whole plotly.js library with it.</desc>
<defs><marker id="d172a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d172b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="190" height="50" rx="6"/><text x="115" y="35" text-anchor="middle">Plotly Express</text><text class="s mono ac" x="115" y="54" text-anchor="middle">px.scatter(df, …)</text>
<rect class="bx" x="230" y="14" width="190" height="50" rx="6"/><text x="325" y="35" text-anchor="middle">graph objects</text><text class="s m" x="325" y="54" text-anchor="middle">each part by hand</text>
<path class="la" d="M115,64 L190,96" marker-end="url(#d172a)"/>
<path class="ln" d="M325,64 L250,96" marker-end="url(#d172b)"/>
<rect class="bxa" x="80" y="98" width="280" height="96" rx="6"/>
<text class="h" x="220" y="120" text-anchor="middle">Figure</text>
<rect class="bx" x="94" y="132" width="122" height="50" rx="4"/><text x="155" y="152" text-anchor="middle">data</text><text class="s m" x="155" y="172" text-anchor="middle">type + values</text>
<rect class="bx" x="224" y="132" width="122" height="50" rx="4"/><text x="285" y="152" text-anchor="middle">layout</text><text class="s m" x="285" y="172" text-anchor="middle">titles, axes</text>
<path class="ln" d="M220,194 V212 M62,212 H378 M62,212 V228 M168,212 V228 M272,212 V228 M378,212 V228"/>
<rect class="bx" x="14" y="230" width="96" height="40" rx="6"/><text class="s" x="62" y="255" text-anchor="middle">notebook</text>
<rect class="bxw" x="120" y="230" width="96" height="40" rx="6"/><text class="s" x="168" y="248" text-anchor="middle">HTML</text><text class="s wa" x="168" y="264" text-anchor="middle">+ plotly.js</text>
<rect class="bx" x="224" y="230" width="96" height="40" rx="6"/><text class="s" x="272" y="255" text-anchor="middle">PNG / SVG</text>
<rect class="bx" x="330" y="230" width="96" height="40" rx="6"/><text class="s" x="378" y="255" text-anchor="middle">Dash app</text>
<text class="s wa" x="168" y="292" text-anchor="middle">JS inside:</text><text class="s wa" x="168" y="308" text-anchor="middle">large file</text>
</svg>
<figcaption>Both APIs build the same Figure object of data plus layout; only the HTML output carries the whole plotly.js library with it.</figcaption>
</figure>

## Deep reads

### Source 1: Plotly official docs — Open Source Python Graphing and Data Visualization Library
**URL:** https://plotly.com/python/
- "Plotly's Python graphing library makes interactive, publication-quality graphs. Examples of how to make line plots, scatter plots, area charts, bar charts, error bars, box plots, histograms, heatmaps, subplots, multiple-axes, polar charts, and bubble charts."
- "Plotly.py is free and open source, and you can view the source, report issues, or contribute on GitHub (https://github.com/plotly/plotly.py)."
- Chart families by interactive type: scatter plots, line charts, bar charts, pie charts, bubble charts, error bars, box plots, histograms, distplots, 2D histograms, contour plots, heatmaps, imshow, ternary plots, log plots, candlestick charts, waterfall charts, funnel charts, OHLC charts, maps (Mapbox), and 3D charts.
- Fundamentals section: "The Figure Data Structure (figure-structure), Creating and Updating Figures, Displaying Figures (renderers), Plotly Express."
- Interactivity controls: custom buttons, dropdown menus, sliders, range slider and selector, animations (intro to animations), Jupyter widget interaction (FigureWidget, click events).
- The application path: "Analytical Apps with Dash" is listed as a fundamentals tutorial.
- The library ships as a Python package with a figure-oriented structure and supports exporting to PNG, SVG, and HTML.

### Source 2: Merge-json-files — 8 Best Python Libraries for Data Visualization in 2026
**URL:** https://www.merge-json-files.com/blog/best-python-library-for-data-visualization
- "The best library is the one that helps you explain the answer, not the one with the longest feature list."
- "Plotly is the best choice when the chart needs hover tooltips, zooming, sharing, or dashboard use."
- Plotly strengths: "Hover labels, zooming, panning, legend toggles, sliders, dropdowns, and browser-based sharing are built into the workflow. Interactive HTML export. Good-looking defaults. Strong support for maps, 3D charts, financial charts, and dashboards. Natural path into Dash apps. Works well in notebooks."
- Plotly limitations: "Heavier output than static plots," "the same low-level print control as Matplotlib," "small self-contained HTML files, because Plotly.js is included by default."
- The decisive "when not" line: "A simple static box plot in a PDF report does not need a full interactive chart bundle."
- Common mistakes: "Choosing Plotly for every chart: Interactive charts are great, but they are heavier than static images. If the final output is a PDF report or academic paper, Matplotlib or Seaborn may be cleaner."
- The comparison table in Matplotlib/Seaborn/Plotly: interactive chart → Plotly; dashboard → Plotly; publication figure → Matplotlib; quick statistical chart → Seaborn.
- Example code: `px.scatter(df, x="gdpPercap", y="lifeExp", size="pop", color="continent", hover_name="country", log_x=True)`.
- Conclusion for a new learner: "Learn Seaborn and Matplotlib first. Add Plotly when you need interactivity. Everything else is situational."

<figure class="dg">
<svg viewBox="0 0 440 248" role="img" aria-label="Which library: if the reader must explore the chart with hover, zoom, sharing or a dashboard, use Plotly. If not, and it is a quick statistical chart, use Seaborn. Otherwise, for a publication figure or PDF report, use Matplotlib."><title>Which library: if the reader must explore the chart with hover, zoom, sharing or a dashboard, use Plotly. If not, and it is a quick statistical chart, use Seaborn. Otherwise, for a publication figure or PDF report, use Matplotlib.</title><desc>Interactivity is the only reason to reach for Plotly; if the chart ends up in a PDF, stay with Seaborn or Matplotlib.</desc>
<defs><marker id="d172c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="250" height="48" rx="6"/><text class="s" x="145" y="34" text-anchor="middle">must the reader hover, zoom,</text><text class="s" x="145" y="52" text-anchor="middle">share it, or use a dashboard?</text>
<path class="ln" d="M270,38 H318" marker-end="url(#d172c)"/><text class="s ok" x="294" y="30" text-anchor="middle">yes</text>
<rect class="bxo" x="320" y="18" width="100" height="40" rx="6"/><text x="370" y="43" text-anchor="middle">Plotly</text>
<path class="ln" d="M145,62 V100" marker-end="url(#d172c)"/><text class="s m" x="153" y="86">no: static</text>
<rect class="bxa" x="20" y="102" width="250" height="48" rx="6"/><text class="s" x="145" y="122" text-anchor="middle">a quick statistical chart</text><text class="s" x="145" y="140" text-anchor="middle">(box, hist, scatter)?</text>
<path class="ln" d="M270,126 H318" marker-end="url(#d172c)"/><text class="s ok" x="294" y="118" text-anchor="middle">yes</text>
<rect class="bxo" x="320" y="106" width="100" height="40" rx="6"/><text x="370" y="131" text-anchor="middle">Seaborn</text>
<path class="ln" d="M145,150 V188" marker-end="url(#d172c)"/><text class="s m" x="153" y="174">no: fine control</text>
<rect class="bxo" x="20" y="190" width="250" height="48" rx="6"/><text x="145" y="211" text-anchor="middle">Matplotlib</text><text class="s m" x="145" y="229" text-anchor="middle">publication figure, PDF</text>
</svg>
<figcaption>Interactivity is the only reason to reach for Plotly; if the chart ends up in a PDF, stay with Seaborn or Matplotlib.</figcaption>
</figure>

### Source 3: Pickl.AI — Getting Started with Plotly in Python: Features and Customisation
**URL:** https://www.pickl.ai/blog/plotly-in-python-features-and-customisation/
- "Plotly in Python is a powerful open-source library for creating interactive and visually appealing Data Visualisations."
- Comparison: "Matplotlib... is highly customisable but lacks built-in interactivity. Seaborn, built on top of Matplotlib, simplifies the process of creating attractive statistical plots but still doesn't offer the same level of user interaction as Plotly."
- "Its ability to create plots that can be exported to interactive HTML files or shared directly in web applications."
- Features: "Zooming, panning, and tooltips, Plotly enhances user engagement by providing interactive elements that allow viewers to explore the data in more depth."
- Figure structure: "At the core, it uses a Figure object consisting of two main components: data and layout. The data component defines the type of chart and the values you want to visualise, while the layout controls the appearance of the chart (titles, axes, etc.)."
- Plotly Express vs. core: "Plotly requires users to construct plots by specifying each component individually, offering maximum flexibility but requiring more code. In contrast, Plotly Express is designed to automate much of this process. With Plotly Express, you can generate complex plots with minimal effort by directly passing data to a single function."
- Customization: `update_layout()` for titles and axis labels, `color_discrete_sequence` for color schemes, predefined themes (`plotly_dark`, `ggplot2`), annotations and hover information.
- Dash integration: "Dash is a Python framework designed explicitly for creating interactive, web-based applications... When you build a web application using Dash, Plotly handles the Data Visualisation part, rendering interactive charts and graphs directly into the web interface."
- Code example: "In this example, a line chart is created using the Scatter function. The x and y values represent the coordinates for the plot, and the update_layout() function adds titles."

<figure class="dg">
<svg viewBox="0 0 440 236" role="img" aria-label="The same scatter of price against living area for the 2,930 Ames houses. As a static PNG the reader sees only dots. As a Plotly HTML chart the reader can hover a dot to see its exact price and drag a box to zoom into the outliers."><title>The same scatter of price against living area for the 2,930 Ames houses. As a static PNG the reader sees only dots. As a Plotly HTML chart the reader can hover a dot to see its exact price and drag a box to zoom into the outliers.</title><desc>Plotly pays off when the reader needs one house's exact price or a closer look at the outliers; otherwise the static image says the same.</desc>
<text class="h" x="110" y="22" text-anchor="middle">static PNG</text><text class="h" x="330" y="22" text-anchor="middle">plotly HTML</text>
<rect class="bx" x="20" y="34" width="180" height="150"/><rect class="bx" x="240" y="34" width="180" height="150"/>
<g class="fm"><circle cx="40" cy="168" r="2.5"/><circle cx="52" cy="160" r="2.5"/><circle cx="60" cy="164" r="2.5"/><circle cx="70" cy="150" r="2.5"/><circle cx="78" cy="156" r="2.5"/><circle cx="88" cy="140" r="2.5"/><circle cx="96" cy="146" r="2.5"/><circle cx="104" cy="128" r="2.5"/><circle cx="114" cy="132" r="2.5"/><circle cx="124" cy="112" r="2.5"/><circle cx="134" cy="118" r="2.5"/><circle cx="146" cy="96" r="2.5"/><circle cx="182" cy="150" r="2.5"/><circle cx="188" cy="140" r="2.5"/></g>
<g class="fm"><circle cx="260" cy="168" r="2.5"/><circle cx="272" cy="160" r="2.5"/><circle cx="280" cy="164" r="2.5"/><circle cx="290" cy="150" r="2.5"/><circle cx="298" cy="156" r="2.5"/><circle cx="308" cy="140" r="2.5"/><circle cx="316" cy="146" r="2.5"/><circle cx="324" cy="128" r="2.5"/><circle cx="334" cy="132" r="2.5"/><circle cx="344" cy="112" r="2.5"/><circle cx="374" cy="92" r="2.5"/><circle cx="402" cy="150" r="2.5"/><circle cx="408" cy="140" r="2.5"/></g>
<circle class="fa" cx="354" cy="118" r="4"/>
<rect class="bxa" x="252" y="62" width="112" height="40" rx="4"/><text class="s" x="260" y="78">hover a dot:</text><text class="s ac" x="260" y="95">exact price</text>
<path class="la" d="M340,102 L352,114"/>
<rect class="bxw dash" x="392" y="128" width="24" height="30"/>
<text class="s m" x="110" y="204" text-anchor="middle">dots only</text>
<text class="s wa" x="404" y="204" text-anchor="end">drag a box:</text><text class="s wa" x="404" y="222" text-anchor="end">zoom the outliers</text>
</svg>
<figcaption>Plotly pays off when the reader needs one house's exact price or a closer look at the outliers; otherwise the static image says the same.</figcaption>
</figure>

## The single fact

**Plotly is an interactive plotting layer that takes the same chart families and makes every one of them hoverable, zoomable, and shareable as an HTML file — but that convenience has a price (heavier output than static images, no low-level print control), so the house-price branch adds it only where the reader must explore the data to see it, and keeps matplotlib/seaborn for every chart that a PDF is meant to carry.**

## What is still missing

- The exact argument list of plotly express vs. graph objects (`plotly.graph_objects`) — covered partially in the Pickl guide via the "data + layout" components; a full list of `go` functions is in the API reference.
- A study of what interactive dashboard best practices are (the Dash documentation is much larger than this item can hold).
- The JS side: plotly.js is an embedded dependency in the HTML output, explaining the file size concern.
- The failure stories of plotly in static-report settings — the comparison article covers them in "Common Mistakes."

## Next targets

- Item 174: "Production Patterns — Viz That Doesn't Break at 3am" (saving, sizing, reproducibility, lazy error paths)
- Item 175: "Visualization as Communication (and Deception)" (Tufte, misdirection, the ethics of the story)
- Item 176+: the next branch — pandas and DataFrames, or the machine-learning chapter, whichever follows at this index
