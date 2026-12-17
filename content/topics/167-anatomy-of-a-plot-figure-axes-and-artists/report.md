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

### Source 2: Practical Data Science (Duke IDS) — Under the hood of matplotlib
**URL:** https://practicaldatascience.org/notebooks/class_5/week_1/2.1.1_the_matplotlib_model.html
- "You can think of how matplotlib works as having a canvas (a Figure) on which you can add content. Everything shown on a Figure is the result of what's known as an Artist object."
- "Axes CONTAIN all of the Artists objects associated with a single plot. This hierarchical relationship makes the Axes the 'parent' object and each Artist component the 'child' object."
- "Every time we call a plotting function that places something onto the figure, it returns an artist." `ax.plot([1, 2, 3], [4, 5, 6])` returns `[<matplotlib.lines.Line2D at 0x12a46ac90>]`; `plt.getp(lines[0])` prints the full Line2D property list (color, linestyle, linewidth, marker, markeredgewidth, markerfacecolor, markersize, label, path, zorder, xdata, ydata).
- The complete Axes children list: `[Line2D, Spine, Spine, Spine, Spine, XAxis, YAxis, Text(center), Text(left), Text(right), Legend, Rectangle]`.
- The XAxis children themselves: `[Text(x label), XTick (×7)]`, and each XTick contains "the lines that form the ticks themselves and the tick labels themselves."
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
