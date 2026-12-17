# 168 — The State Machine Trap

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Why every matplotlib plot you ever wrote that "went somewhere you didn't expect" has the same culprit: the pyplot state machine. matplotlib.pyplot carries a *current figure* and a *current Axes* for you. `plt.plot()` does not touch "no object" — it is shorthand for `ax = plt.gca(); ax.plot(...)`, and if there is no Axis you don't own, it creates one for you and picks it up. The trap is this bundle: implicit creation (a figure and axes that never had a name), implicit reuse (every subsequent `plt.plot` adds to the same hidden Axes), and memory lingering (every `plt.figure()` leaves its figure hanging around in memory and `plt.get_fignums()` shows [1, 2]... — which can blow up into a MemoryError). The only interface that avoids the trap is `fig, ax = plt.subplots()` with explicit method calls. Even matplotlib's own gallery agrees: "managing the current figure is cumbersome and error-prone." Leaf 167 surrounded the objects; this leaf is the one the objects smuggle you into.

## Deep reads

### Source 1: matplotlib Usage Guide — The state-machine environment
**URL:** https://matplotlib.org/2.1.2/tutorials/introductory/usage.html
- "Everything in matplotlib is organized in a hierarchy. At the top of the hierarchy is the matplotlib 'state-machine environment' which is provided by the matplotlib.pyplot module. At this level, simple functions are used to add plot elements (lines, images, text, etc.) to the current axes in the current figure."
- "Note: Pyplot's state-machine environment behaves similarly to MATLAB and should be most familiar to users with MATLAB experience."
- "The next level down in the hierarchy is the first level of the object-oriented interface, in which pyplot is used only for a few functions such as figure creation, and the user explicitly creates and keeps track of the figure and axes objects."
- "Pyplot provides the state-machine interface to the underlying object-oriented plotting library. The state-machine implicitly and automatically creates figures and axes to achieve the desired plot. For example: the first call to plt.plot will automatically create the necessary figure and axes to achieve the desired plot. Subsequent calls to plt.plot re-use the current axes and each add another line. Setting the title, legend, and axis labels also automatically use the current axes."
- Coding styles: "The only caveat is to avoid mixing the coding styles for your own code." Two officially supported styles: pyplot-style imports, and pyplot-only-for-figure-creation + the OO rest.
- The recommended helper signature: `def my_plotter(ax, data1, data2, param_dict)`, plotting into the *given* Axes — the OO pattern.

### Source 2: matplotlib gallery — Manage multiple figures in pyplot
**URL:** https://matplotlib.org/stable/gallery/subplots_axes_and_figures/multiple_figs_demo.html
- "matplotlib.pyplot uses the concept of a current figure and current Axes. Figures are identified via a figure number that is passed to figure. The figure with the given number is set as current figure. Additionally, if no figure with the number exists, a new one is created."
- Note: "We discourage working with multiple figures through the implicit pyplot interface because managing the current figure is cumbersome and error-prone. Instead, we recommend using the explicit approach and call methods on Figure and Axes instances."
- The demo's sequence is the trap itself: plot figure 1 (two subplots), plot figure 2, file the loss of the figure, then `plt.figure(1)` and draw figure 2's data on figure 1's first subplot — the failure mode the page documents.

### Source 3: Real Python — Python Plotting With Matplotlib (Guide)
**URL:** https://realpython.com/python-matplotlib-guide/
- "Almost all functions from pyplot, such as plt.plot(), are implicitly either referring to an existing current Figure and current Axes, or creating them anew if none exist."
- "Hardcore ex-MATLAB users may choose to word this by saying something like, 'plt.plot() is a state-machine interface that implicitly tracks the current figure!'"
- Under the hood: `plt.plot()` → `ax = plt.gca()` → `ax.plot(*args, **kwargs)`. "Calling plt.plot() is just a convenient way to get the current Axes of the current Figure and then call its plot() method."
- Accumulation: "Each time you call plt.subplots() or the less frequently used plt.figure() (which creates a Figure, with no Axes), you are creating a new Figure object that matplotlib sneakily keeps around in memory."
- `id(fig1) == id(plt.gcf())` is True; after `fig2`, `plt.gcf()` switches to fig2. "plt.get_fignums() returns [1, 2]" — both figures are still hanging around in memory.
- "Be cognizant of this if running a script where you're creating a group of figures. You'll want to explicitly close each of them after use to avoid a MemoryError. By itself, plt.close() closes the current figure, plt.close(num) closes the figure number num, and plt.close('all') closes all the figure windows."
- "the plot() method on pandas' Series and DataFrame is a wrapper around plt.plot()." So pandas' plots follow the state machine by extension.

## The single fact

**The pyplot state machine is a hidden register: `plt.plot()` is `gca(); ax.plot(...)`, the current figure and current axes are picked up — or auto-created — by the call, and every figure that is created lingers in memory until explicitly `plt.close()`d, so without `fig, ax = plt.subplots()` you are plotting into objects you did not name; matplotlib itself advises `plt.close('all')` and says the implicit interface is "cumbersome and error-prone."**

## What is still missing

- The full taxonomy of failure modes (blank figure, wrong figure, fence-post case) with stack-overflow answers: the pattern appears on Stack Overflow as a class of bug but is not covered by my three sources.
- The `fiber`/`#of_figures` memory limits and `matplotlib.use(...)` default backend interplay.
- Whether `plt.close('all')` also breaks `plt.switch_backends()` in interactive backends.
- Jupyter `%matplotlib` magic variants (`%matplotlib inline` vs `%matplotlib widget`) and how the current figure is handled in the front-end loop.

## Next targets

- Item 169: "Our Running Example — Predicting House Prices" (the dataset that the whole plotting branch uses)
- Item 170: "Choosing the Right Chart"
