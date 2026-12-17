# 174 — Production Patterns — Viz That Doesn't Break at 3am

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The set of habits that keep a figure from breaking when it leaves the notebook and arrives at a server, a journal, or a dashboard at 3am. A matplotlib figure survives four transitions: creation (figsize and dpi, and the headless Agg fallback so a server without a display can still draw), layout (tight_layout or a layout engine so tick labels don't overlap), saving (dpi + bbox_inches + extension), and style (one rcParams block at the top so every figure after it looks the same). Matplotlib in production is explained first by an official rule: "`fig.savefig('MyFigure.png', dpi=200)` will save a PNG formatted figure to the file `MyFigure.png` in the current directory on disk with 200 dots-per-inch resolution" with "many types of output ... including raster formats like PNG, GIF, JPEG, TIFF and vector formats like PDF, EPS, and SVG," and "by far the most common use is `bbox_inches='tight'`, this option 'shrink-wraps'... the size of the figure so that it is tight around all the artists." Datanovia turns that into a workflow — "A figure is a canvas; an Axes is a plot on it... that object-oriented style is the one that scales to multi-panel figures" — and adds the house-style block ("`plt.rcParams.update(...)` mutates the global style, so it affects every subsequent figure — set it and forget it"), the `set_xlim` pin so "it doesn't shift when the data changes," and the saving line: "`fig.savefig('figure.png', dpi=300, bbox_inches='tight')` — 300 is the print standard, 150 for the web... `.png` for a web-ready raster, `.pdf` or `.svg` for infinitely-scalable vector output a journal will accept, `.jpg` only for photographs." The exact pattern that the item title promises — viz that doesn't break — is in the common issues: "Nothing shows up... The figure will not be shown until we call `plt.show()`," "`ValueError` or blank bars from missing values... `ax.hist` and friends choke on `NaN`... this is the single most common 'why won't it plot?' for real data," and "the legend is empty or missing... only shows entries for artists that were given a `label=`." And the production rule that decides the format, from the comparison article: "A simple static box plot in a PDF report does not need a full interactive chart bundle" — the output format follows the destination (PDF report = static png/pdf with dpi; dashboard = plotly HTML). The Agg fallback is the final safety net: "Note that if you are on a client that does not have access to a windowing system, the Figure will fallback to being drawn using the 'Agg' backend, and cannot be viewed, though it can be saved." The house-price branch will use this pattern for every static deliverable: `fig, ax = plt.subplots()`, draw on `ax`, label it, `tight_layout()`, then `fig.savefig("figure.png", dpi=300, bbox_inches="tight")`.

## Deep reads

### Source 1: Matplotlib official docs — Creating, viewing, and saving Matplotlib Figures
**URL:** https://matplotlib.org/3.7.0/users/explain/figures.html
- "The Figure size on the screen is set by figsize and dpi. figsize is the (width, height) of the Figure in inches."
- Saving: "`fig.savefig('MyFigure.png', dpi=200)` will save a PNG formatted figure to the file `MyFigure.png` in the current directory on disk with 200 dots-per-inch resolution."
- Formats: "Many types of output are supported, including raster formats like PNG, GIF, JPEG, TIFF and vector formats like PDF, EPS, and SVG."
- Default size: "By default, the size of the saved Figure is set by the Figure size (in inches) and, for the raster formats, the dpi. If dpi is not set, then the dpi of the Figure is used."
- bbox_inches: "It is possible to change the size of the Figure using the bbox_inches argument to savefig... by far the most common use is `bbox_inches='tight'`. This option 'shrink-wraps', trimming or expanding as needed, the size of the figure so that it is tight around all the artists in a figure, with a small pad that can be specified by pad_inches, which defaults to 0.1 inches."
- Layout engines: "Currently Matplotlib supplies 'constrained', 'compressed' and 'tight' layout engines. These rescale axes inside the Figure to prevent overlap of ticklabels, and try and align axes."
- Jupyter note: "the default Jupyter backend (%matplotlib inline) will by default trim or expand the figure size to have a tight box around Artists."
- Headless: "if you are on a client that does not have access to a windowing system, the Figure will fallback to being drawn using the 'Agg' backend, and cannot be viewed, though it can be saved."

### Source 2: Datanovia — Matplotlib in Python: Figures, Axes, Plots, Subplots & savefig
**URL:** https://www.datanovia.com/learn/programming/python-data-visualization/matplotlib-essentials
- "A figure is a canvas; an Axes is a plot on it... that object-oriented style is the one that scales to multi-panel figures."
- House style: `plt.rcParams.update({"figure.figsize": (7, 4.5), "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, ...})` — "set it and forget it."
- Saving: "`fig.savefig('figure.png', dpi=300, bbox_inches='tight')` — 300 is the print standard, 150 for the web; `.png` for a web-ready raster, `.pdf` or `.svg` for infinitely-scalable vector output a journal will accept, `.jpg` only for photographs."
- "In practice: `fig.savefig('figure.pdf', bbox_inches='tight')` for a paper, `fig.savefig('figure.png', dpi=200, bbox_inches='tight')` for a slide."
- tight_layout: "make it a reflex on every figure."
- set_xlim: "pins the x-range so it doesn't shift when the data changes."
- Common issues: "Nothing shows up (or the same figure appears twice)... `ValueError` or blank bars from missing values... `ax.hist` and friends choke on `NaN`. Drop them for the column you're plotting first... This is the single most common 'why won't it plot?' for real data." "The legend is empty or missing... `ax.legend()` only shows entries for artists that were given a `label=`."

### Source 3: Merge-json-files — 8 Best Python Libraries for Data Visualization in 2026 (Matplotlib section)
**URL:** https://www.merge-json-files.com/blog/best-python-library-for-data-visualization
- "Matplotlib is the core plotting library behind much of the Python visualization ecosystem. It creates static, animated, and interactive visualizations, and many other libraries either build on it or integrate with it."
- Strengths: "Fine control over every part of a figure", "Publication-quality static output", "PNG, SVG, PDF, EPS, and other export formats", "Strong compatibility with NumPy, pandas, SciPy, and Jupyter", "Object-oriented API for serious figure layout."
- "Use Matplotlib for academic papers, scientific plots, static reports, custom dashboards where another library renders the final image, or any situation where fine-grained control matters more than concise code."
- The decisive production rule: "A simple static box plot in a PDF report does not need a full interactive chart bundle."
- Common mistake: "Choosing Plotly for every chart... If the final output is a PDF report or academic paper, Matplotlib or Seaborn may be cleaner."

## The single fact

**The production pattern is a four-step loop — figure, draw, layout, save in one of the right formats — and every 3am failure is one step skipped: set_xlim so the range does not shift, drop NaN before you plot, tighten the layout, and use dpi + bbox_inches + extension to decide the format from the destination, because a PDF report never needs what a dashboard needs.**

## What is still missing

- The exact matplotlibrc file conventions (global defaults file for teams).
- A deeper discussion of the difference between figure dpi and savefig dpi for vector formats (mentioned: "dpi still has meaning for vector formats like PDF if the Figure includes Artists that have been rasterized").
- The file-path awareness (absolute vs relative paths, os.path.join for reproducibility) — a small DataFrame introduced in the notes.
- Seaborn-specific export — seaborn figures carry the same Figure object, so the matplotlib savefig line works on them unchanged, a fact the report covers by inference.

## Next targets

- Item 175: "Visualization as Communication (and Deception)" (Tufte, misdirection, the ethics of the story)
- Item 176: "Testing: usign matplotlib and numpy plot the ftpo loss." (the last leaf in the plotting branch — testing the loss function of a model, plotting the FTPO loss)
