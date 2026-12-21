# 167 — The Anatomy of a Plot — Figure, Axes, and Artists

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The three objects that make up every matplotlib plot and the one hierarchy they obey: **Figure** (the whole canvas), **Axes** (the plotting area — literally "the center of the matplotlib universe", containing Axis, tick, label, and artist children), and **Artist** (everything visible on the Figure, including the Figure and Axes themselves, but tied to exactly one container). The anatomy is operationalized in two ways: every plotting call (`ax.plot`, `ax.scatter`) returns an Artist whose properties you can read (`getp`) or set (`setp`), and the containment rules forbid reusing an Artist across Axes. The stateful pyplot style (`plt.plot`) — "you only need to know which state you are in" — works only because matplotlib implicitly tracks the current Figure and Axes; the object-oriented style (`fig, ax = plt.subplots()`) is the safe, explicit one. This leaf is the structural vocabulary that leaf 168 ("The State Machine Trap") grays out.

## Deep reads

### Source 1: matplotlib public docs — Quick start guide, "Parts of a Figure"
**URL:** https://matplotlib.org/stable/users/explain/quick_start.html
- "Matplotlib graphs your data on Figure s (e.g., windows, Jupyter widgets, etc.), each of which can contain one or more Axes, an creating a Figure with an Axes is using pyplot.subplots."
- **Figure**: "The whole figure. The Figure keeps track of all the child Axes, a group of 'special' Artists (titles, figure legends, colorbars, etc.), and even nested subfigures."
- **Axes**: "An Axes is an Artist attached to a Figure that contains a region for plotting data, and usually includes two (or three in the case of 3D) Axis objects (be aware of the difference between Axes and Axis) that provide ticks and tick labels to provide scales for the data in the Axes." "The Axes methods are the primary interface for configuring most parts of your plot (adding data, controlling axis scales and limits, adding labels etc.)."
- **Artist**: "Basically, everything visible on the Figure is an Artist (even Figure, Axes, and Axis objects). This includes objects, etc. When the Figure is rendered, all of the Artists are drawn to the canvas. Most Artists are tied to an Axes; such an Artist cannot be shared by multiple Axes, or moved from one to another."

<figure class="dg">
<svg viewBox="0 0 440 316" role="img" aria-label="A Figure holds one Axes plot area. Inside the Axes are a Line2D data line, a Legend and four Spines on the border; a Text title sits above; an XAxis and a YAxis carry the ticks and tick labels."><title>A Figure holds one Axes plot area. Inside the Axes are a Line2D data line, a Legend and four Spines on the border; a Text title sits above; an XAxis and a YAxis carry the ticks and tick labels.</title><desc>Every labelled part is an Artist: the Figure holds the Axes, and the Axes holds the line, legend, spines, title and both axes.</desc>
<rect class="bx" x="8" y="8" width="424" height="300" rx="6"/>
<text class="h" x="20" y="30">Figure</text>
<text class="s" x="230" y="54" text-anchor="middle">Title</text>
<text class="s ac" x="300" y="32">Text</text>
<path class="la" d="M298,36 L262,48"/>
<rect class="fb" x="70" y="66" width="320" height="170" rx="0"/>
<rect x="70" y="66" width="320" height="170" class="ln"/>
<path class="la" d="M80,214 L140,162 L200,182 L260,112 L320,132 L380,86"/>
<rect class="bx" x="86" y="76" width="96" height="28" rx="3"/>
<path class="la" d="M94,90 H114"/>
<text class="s" x="120" y="95">data</text>
<text class="s ac" x="190" y="95">Legend</text>
<text class="s ac" x="292" y="186">Line2D</text>
<path class="la" d="M300,174 L314,138"/>
<text class="s ac" x="384" y="228" text-anchor="end">Axes</text>
<text class="s ac" x="396" y="152">Spine</text>
<path class="ln" d="M110,236 V242"/>
<text class="s" x="110" y="256" text-anchor="middle">0</text>
<path class="ln" d="M170,236 V242"/>
<text class="s" x="170" y="256" text-anchor="middle">1</text>
<path class="ln" d="M230,236 V242"/>
<text class="s" x="230" y="256" text-anchor="middle">2</text>
<path class="ln" d="M290,236 V242"/>
<text class="s" x="290" y="256" text-anchor="middle">3</text>
<path class="ln" d="M350,236 V242"/>
<text class="s" x="350" y="256" text-anchor="middle">4</text>
<path class="ln" d="M64,196 H70"/>
<text class="s" x="58" y="200" text-anchor="end">1</text>
<path class="ln" d="M64,151 H70"/>
<text class="s" x="58" y="155" text-anchor="end">2</text>
<path class="ln" d="M64,106 H70"/>
<text class="s" x="58" y="110" text-anchor="end">3</text>
<text class="s ac" x="230" y="280" text-anchor="middle">XAxis: ticks + tick labels</text>
<text class="s ac" x="14" y="132">YAxis</text>
</svg>
<figcaption>Every labelled part is an Artist: the Figure holds the Axes, and the Axes holds the line, legend, spines, title and both axes.</figcaption>
</figure>

### Source 2: Practical Data Science (Duke IDS) — Under the hood of matplotlib
**URL:** https://practicaldatascience.org/notebooks/class_5/week_1/2.1.1_the_matplotlib_model.html
- "You can think of how matplotlib works as having a canvas (a Figure) on which you can add content. Everything shown on a Figure is the result of what's known as an Artist object."
- "Axes CONTAIN all of the Artists objects associated with a single plot. This hierarchical relationship makes the Axes the 'parent' object and each Artist component the 'child' object."
- "Every time we call a plotting function that places something onto the figure, it returns an artist." `ax.plot([1, 2, 3], [4, 5, 6])` returns `[<matplotlib.lines.Line2D at 0x12a46ac90>]`; `plt.getp(lines[0])` prints the full Line2D property list (color, linestyle, linewidth, marker, markeredgewidth, markerfacecolor, markersize, label, path, zorder, xdata, ydata).
- The complete Axes children list: `[Line2D, Spine, Spine, Spine, Spine, XAxis, YAxis, Text(center), Text(left), Text(right), Legend, Rectangle]`.
- The XAxis children themselves: `[Text(x label), XTick (×7)]`, and each XTick contains "the lines that form the ticks themselves and the tick labels themselves."

<figure class="dg">
<svg viewBox="0 0 440 363" role="img" aria-label="Tree: Figure contains Axes; Axes contains Line2D, four Spines, XAxis, YAxis, three Text titles, a Legend and a Rectangle; XAxis contains a Text label and seven XTicks, each with a tick line and a tick label."><title>Tree: Figure contains Axes; Axes contains Line2D, four Spines, XAxis, YAxis, three Text titles, a Legend and a Rectangle; XAxis contains a Text label and seven XTicks, each with a tick line and a tick label.</title><desc>Each box is an Artist; every Artist sits in exactly one parent container.</desc>
<rect class="bx" x="14" y="8" width="66" height="22" rx="5"/>
<text x="47.0" y="23.9" text-anchor="middle">Figure</text>
<rect class="bxa" x="44" y="35" width="50" height="22" rx="5"/>
<text x="69.0" y="50.9" text-anchor="middle">Axes</text>
<text class="s m" x="300" y="51">plot area</text>
<rect class="bxo" x="74" y="62" width="66" height="22" rx="5"/>
<text x="107.0" y="77.9" text-anchor="middle">Line2D</text>
<text class="s m" x="300" y="78">the data line</text>
<rect class="bx" x="74" y="89" width="83" height="22" rx="5"/>
<text x="115.5" y="104.9" text-anchor="middle">Spine ×4</text>
<text class="s m" x="300" y="105">box edges</text>
<rect class="bxa" x="74" y="116" width="58" height="22" rx="5"/>
<text x="103.0" y="131.9" text-anchor="middle">XAxis</text>
<rect class="bx" x="104" y="143" width="50" height="22" rx="5"/>
<text x="129.0" y="158.9" text-anchor="middle">Text</text>
<text class="s m" x="300" y="159">x label</text>
<rect class="bx" x="104" y="170" width="83" height="22" rx="5"/>
<text x="145.5" y="185.9" text-anchor="middle">XTick ×7</text>
<rect class="bx" x="134" y="197" width="92" height="22" rx="5"/>
<text x="180.0" y="212.9" text-anchor="middle">tick line</text>
<rect class="bx" x="134" y="224" width="100" height="22" rx="5"/>
<text x="184.0" y="239.9" text-anchor="middle">tick label</text>
<rect class="bx" x="74" y="251" width="58" height="22" rx="5"/>
<text x="103.0" y="266.9" text-anchor="middle">YAxis</text>
<text class="s m" x="300" y="267">same shape as x</text>
<rect class="bx" x="74" y="278" width="75" height="22" rx="5"/>
<text x="111.5" y="293.9" text-anchor="middle">Text ×3</text>
<text class="s m" x="300" y="294">title slots</text>
<rect class="bx" x="74" y="305" width="66" height="22" rx="5"/>
<text x="107.0" y="320.9" text-anchor="middle">Legend</text>
<rect class="bx" x="74" y="332" width="92" height="22" rx="5"/>
<text x="120.0" y="347.9" text-anchor="middle">Rectangle</text>
<text class="s m" x="300" y="348">background</text>
<path class="ln" d="M26,30 V46"/>
<path class="ln" d="M26,46 H44"/>
<path class="ln" d="M56,57 V343"/>
<path class="ln" d="M56,73 H74"/>
<path class="ln" d="M56,100 H74"/>
<path class="ln" d="M56,127 H74"/>
<path class="ln" d="M56,262 H74"/>
<path class="ln" d="M56,289 H74"/>
<path class="ln" d="M56,316 H74"/>
<path class="ln" d="M56,343 H74"/>
<path class="ln" d="M86,138 V181"/>
<path class="ln" d="M86,154 H104"/>
<path class="ln" d="M86,181 H104"/>
<path class="ln" d="M116,192 V235"/>
<path class="ln" d="M116,208 H134"/>
<path class="ln" d="M116,235 H134"/>
</svg>
<figcaption>Each box is an Artist; every Artist sits in exactly one parent container.</figcaption>
</figure>

- "Often, errors result from not understanding how plots are formed and where properties need to be set to change components of the plot. If you want to change the color of the title of the plot, you need to set the color property for the text Artist to do so."
- Takeaway: "In many cases, you won't need to dive this deeply, but having an understanding of the structure of matplotlib is empowering for innovation and creativity."

### Source 3: skotaro, DEV Community — "Artist" in Matplotlib
**URL:** https://dev.to/skotaro/artist-in-matplotlib---something-i-wanted-to-know-before-spending-tremendous-hours-on-googling-how-tos--31oo
- The pyplot interface distinction: "a MATLAB-user-friendly style in which everything is done with `plt.***` ... You only need to know which state you are in, which is why this style is also called 'stateful interface'. Here, a state means which figure and subplot you are currently in."
- The hierarchy rules, confirmed with output of `fig.axes`, `ax.figure`, `ax.xaxis`, `ax.yaxis`:
  - "Figure knows Axes but not Axis."
  - "Axes knows Figure and Axis both."
  - "Figure can contain multiple Axes because fig.axes is a list of Axes."
  - "Axes can belong to only single Figure because ax.figure is not a list."
  - "XAxis and YAxis can belong to single Axes and, accordingly, single Figure."
- "Everything in your plot is an Artist" — two types, "containers and primitives"; Table of helper methods mapping `ax.plot`→Line2D, `ax.bar`→Rectangle, `ax.scatter`→PathCollection, `ax.legend`→Legend.
- Reusing an Artist across Axes is forbidden: `ax2.lines.append(line)` raises `ValueError: Can not reset the axes. You are probably trying to re-use an artist in more than one Axes which is not supported`; "An Artist, container or primitive, cannot be contained in multiple containers."

<figure class="dg">
<svg viewBox="0 0 440 322" role="img" aria-label="Figure lists its Axes in fig.axes; each Axes points back to one Figure through ax.figure and to its XAxis and YAxis; the Figure has no link to an Axis. Appending a line from ax1 into ax2 raises ValueError."><title>Figure lists its Axes in fig.axes; each Axes points back to one Figure through ax.figure and to its XAxis and YAxis; the Figure has no link to an Axis. Appending a line from ax1 into ax2 raises ValueError.</title><desc>Links run one way or the other, never both everywhere; and one Artist can never live in two Axes.</desc>
<defs><marker id="d166a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d166b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d166c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="14" width="100" height="32" rx="5"/>
<text x="220.0" y="34.9" text-anchor="middle">Figure</text>
<rect class="bx" x="40" y="100" width="120" height="32" rx="5"/>
<text x="100.0" y="120.9" text-anchor="middle">ax1</text>
<rect class="bx" x="280" y="100" width="120" height="32" rx="5"/>
<text x="340.0" y="120.9" text-anchor="middle">ax2</text>
<path class="la" d="M204,46 L118,98" marker-end="url(#d166a)"/>
<path class="la" d="M236,46 L322,98" marker-end="url(#d166a)"/>
<text class="s mono ac" x="220" y="80" text-anchor="middle">fig.axes: list</text>
<path class="ln dash" d="M62,100 V30 H168" marker-end="url(#d166b)"/>
<text class="s mono" x="68" y="62">ax.figure</text>
<text class="s m" x="68" y="78">(just one)</text>
<rect class="bx" x="20" y="168" width="80" height="28" rx="5"/>
<text x="60.0" y="186.9" text-anchor="middle">XAxis</text>
<rect class="bx" x="110" y="168" width="80" height="28" rx="5"/>
<text x="150.0" y="186.9" text-anchor="middle">YAxis</text>
<path class="ln" d="M84,132 L64,166" marker-end="url(#d166b)"/>
<path class="ln" d="M116,132 L144,166" marker-end="url(#d166b)"/>
<text class="s mono m" x="132" y="154">ax.yaxis</text>
<text class="s mono m" x="8" y="154">ax.xaxis</text>
<text class="s m" x="230" y="178">Figure does not</text>
<text class="s m" x="230" y="194">know the Axis</text>
<path class="gr" d="M10,218 H430"/>
<text class="s" x="20" y="240">Reuse an Artist in a second Axes?</text>
<rect class="bxo" x="40" y="256" width="100" height="30" rx="5"/>
<text class="s" x="90.0" y="275.2" text-anchor="middle">line in ax1</text>
<path class="lw dash" d="M140,271 H278" marker-end="url(#d166c)"/>
<text class="s mono m" x="210" y="262" text-anchor="middle">append</text>
<text class="l wa" x="210" y="284" text-anchor="middle">✕</text>
<rect class="bx" x="280" y="256" width="100" height="30" rx="5"/>
<text x="330.0" y="275.9" text-anchor="middle">ax2</text>
<text class="s wa" x="220" y="310" text-anchor="middle">ValueError: can not reset the axes</text>
</svg>
<figcaption>Links run one way or the other, never both everywhere; and one Artist can never live in two Axes.</figcaption>
</figure>

- The quote the report leans on: Axes "is the center of the matplotlib universe" (from the Artist tutorial).

## The single fact

**A matplotlib plot is one strict containment tree: a Figure (the canvas), containing one or more Axes (each with its Axis/Artist children — Line2D, Spine, XAxis, Text, Legend, Rectangle), and every visible thing is an Artist that can belong to exactly one container, so every plotting call returns an Artist you can read or set (`getp`/`setp`) and must never reuse in another Axes; the stateful pyplot interface works only by implicitly carrying the current Figure and Axes for you.**

## What is still missing

- The backend/canvas rendering layer (Agg, SVG, PDF backends — how an Artist actually becomes pixels): belongs to the backends chapter, not the anatomy
- The pyplot state machine's mechanics and failure modes: the very next leaf (168, "The State Machine Trap")
- The transforms/coordinate systems (data, axes, figure, display): belongs to the transforms chapter
- Subfigure/ConstrainedLayout spacing behavior: belongs to layout chapters

## Next targets

- Item 168: "The State Machine Trap" (the pyplot implicit-state style: `plt.plot` creating and picking up figures/axes you didn't name)
- Item 169: "Our Running Example — Predicting House Prices" (the dataset that the whole plotting branch will use)
