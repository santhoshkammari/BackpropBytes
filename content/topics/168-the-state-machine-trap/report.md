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

<figure class="dg">
<svg viewBox="0 0 446 244" role="img" aria-label="Four pyplot calls: the first plot makes Figure 1 and its Axes; the second plot, the title and the legend all go to that same current Axes, giving one Axes with two lines, a title and a legend."><title>Four pyplot calls: the first plot makes Figure 1 and its Axes; the second plot, the title and the legend all go to that same current Axes, giving one Axes with two lines, a title and a legend.</title><desc>Only the first call creates anything; every later call lands on the same hidden current Axes.</desc>
<text class="s m" x="16" y="22">call</text>
<text class="s m" x="150" y="22">what pyplot does</text>
<text class="s m" x="380" y="22" text-anchor="middle">Figure 1</text>
<rect class="bxw" x="10" y="34" width="300" height="44" rx="4"/>
<text class="s mono" x="18" y="61">plt.plot(x, a)</text>
<text class="s wa" x="140" y="53">no figure yet:</text>
<text class="s wa" x="140" y="69">makes Figure 1 + Axes</text>
<rect class="bx" x="10" y="84" width="300" height="44" rx="4"/>
<text class="s mono" x="18" y="111">plt.plot(x, b)</text>
<text class="s" x="140" y="103">reuses current Axes,</text>
<text class="s" x="140" y="119">adds a 2nd line</text>
<rect class="bx" x="10" y="134" width="300" height="44" rx="4"/>
<text class="s mono" x="18" y="161">plt.title('t')</text>
<text class="s" x="140" y="153">title on the</text>
<text class="s" x="140" y="169">current Axes</text>
<rect class="bx" x="10" y="184" width="300" height="44" rx="4"/>
<text class="s mono" x="18" y="211">plt.legend()</text>
<text class="s" x="140" y="203">legend on the</text>
<text class="s" x="140" y="219">current Axes</text>
<rect class="bx" x="324" y="34" width="112" height="194" rx="4"/>
<text class="s" x="380" y="58" text-anchor="middle">t</text>
<rect x="336" y="68" width="90" height="148" class="ln"/>
<path class="la" d="M340,200 L368,160 L396,176 L422,110"/>
<path class="ln dash" d="M340,170 L368,190 L396,140 L422,150"/>
<rect class="bx" x="344" y="74" width="40" height="20" rx="2"/>
<text class="s" x="364" y="88" text-anchor="middle">a b</text>
</svg>
<figcaption>Only the first call creates anything; every later call lands on the same hidden current Axes.</figcaption>
</figure>

- Coding styles: "The only caveat is to avoid mixing the coding styles for your own code." Two officially supported styles: pyplot-style imports, and pyplot-only-for-figure-creation + the OO rest.
- The recommended helper signature: `def my_plotter(ax, data1, data2, param_dict)`, plotting into the *given* Axes — the OO pattern.

### Source 2: matplotlib gallery — Manage multiple figures in pyplot
**URL:** https://matplotlib.org/stable/gallery/subplots_axes_and_figures/multiple_figs_demo.html
- "matplotlib.pyplot uses the concept of a current figure and current Axes. Figures are identified via a figure number that is passed to figure. The figure with the given number is set as current figure. Additionally, if no figure with the number exists, a new one is created."
- Note: "We discourage working with multiple figures through the implicit pyplot interface because managing the current figure is cumbersome and error-prone. Instead, we recommend using the explicit approach and call methods on Figure and Axes instances."
- The demo's sequence is the trap itself: plot figure 1 (two subplots), plot figure 2, file the loss of the figure, then `plt.figure(1)` and draw figure 2's data on figure 1's first subplot — the failure mode the page documents.

<figure class="dg">
<svg viewBox="0 0 460 248" role="img" aria-label="Six pyplot steps: figure 1 with a top and bottom subplot, then figure 2, then back to figure 1, where step 6 plots into the top subplot of figure 1 next to step 2."><title>Six pyplot steps: figure 1 with a top and bottom subplot, then figure 2, then back to figure 1, where step 6 plots into the top subplot of figure 1 next to step 2.</title><desc>Numbers show where each step's plot lands: the current figure pointer jumps, and step 6 lands in Figure 1.</desc>
<circle class="fm" cx="22" cy="40" r="10"/>
<text class="s" x="22" y="44" text-anchor="middle">1</text>
<text class="s mono" x="40" y="44">plt.figure(1)</text>
<circle class="fa" cx="22" cy="70" r="10"/>
<text class="s" x="22" y="74" text-anchor="middle">2</text>
<text class="s mono" x="40" y="74">plt.subplot(211); plot</text>
<circle class="fa" cx="22" cy="100" r="10"/>
<text class="s" x="22" y="104" text-anchor="middle">3</text>
<text class="s mono" x="40" y="104">plt.subplot(212); plot</text>
<circle class="fa" cx="22" cy="130" r="10"/>
<text class="s" x="22" y="134" text-anchor="middle">4</text>
<text class="s mono" x="40" y="134">plt.figure(2); plot</text>
<circle class="fm" cx="22" cy="160" r="10"/>
<text class="s" x="22" y="164" text-anchor="middle">5</text>
<text class="s mono" x="40" y="164">plt.figure(1)</text>
<circle class="fw" cx="22" cy="190" r="10"/>
<text class="s" x="22" y="194" text-anchor="middle">6</text>
<text class="s mono wa" x="40" y="194">plt.subplot(211); plot</text>
<text class="s m" x="302" y="26" text-anchor="middle">Figure 1</text>
<text class="s m" x="410" y="26" text-anchor="middle">Figure 2</text>
<rect class="bx" x="258" y="34" width="88" height="166" rx="4"/>
<rect class="bx" x="366" y="34" width="88" height="166" rx="4"/>
<rect x="268" y="44" width="68" height="66" class="ln"/>
<rect x="268" y="124" width="68" height="66" class="ln"/>
<rect x="376" y="64" width="68" height="106" class="ln"/>
<circle class="fa" cx="288" cy="77" r="10"/>
<text class="s" x="288" y="81" text-anchor="middle">2</text>
<circle class="fw" cx="316" cy="77" r="10"/>
<text class="s" x="316" y="81" text-anchor="middle">6</text>
<circle class="fa" cx="302" cy="157" r="10"/>
<text class="s" x="302" y="161" text-anchor="middle">3</text>
<circle class="fa" cx="410" cy="117" r="10"/>
<text class="s" x="410" y="121" text-anchor="middle">4</text>
<text class="s wa" x="230" y="236" text-anchor="middle">step 6 puts new data into Figure 1 again</text>
</svg>
<figcaption>Numbers show where each step's plot lands: the current figure pointer jumps, and step 6 lands in Figure 1.</figcaption>
</figure>

### Source 3: Real Python — Python Plotting With Matplotlib (Guide)
**URL:** https://realpython.com/python-matplotlib-guide/
- "Almost all functions from pyplot, such as plt.plot(), are implicitly either referring to an existing current Figure and current Axes, or creating them anew if none exist."
- "Hardcore ex-MATLAB users may choose to word this by saying something like, 'plt.plot() is a state-machine interface that implicitly tracks the current figure!'"
- Under the hood: `plt.plot()` → `ax = plt.gca()` → `ax.plot(*args, **kwargs)`. "Calling plt.plot() is just a convenient way to get the current Axes of the current Figure and then call its plot() method."
- Accumulation: "Each time you call plt.subplots() or the less frequently used plt.figure() (which creates a Figure, with no Axes), you are creating a new Figure object that matplotlib sneakily keeps around in memory."
- `id(fig1) == id(plt.gcf())` is True; after `fig2`, `plt.gcf()` switches to fig2. "plt.get_fignums() returns [1, 2]" — both figures are still hanging around in memory.
- "Be cognizant of this if running a script where you're creating a group of figures. You'll want to explicitly close each of them after use to avoid a MemoryError. By itself, plt.close() closes the current figure, plt.close(num) closes the figure number num, and plt.close('all') closes all the figure windows."

<figure class="dg">
<svg viewBox="0 0 440 272" role="img" aria-label="Each plt.subplots call adds a figure that stays in memory: after two calls get_fignums is 1 and 2, figure 2 current. plt.close closes the current figure, leaving 1; plt.close all leaves none."><title>Each plt.subplots call adds a figure that stays in memory: after two calls get_fignums is 1 and 2, figure 2 current. plt.close closes the current figure, leaving 1; plt.close all leaves none.</title><desc>Figures pile up until you close them; plt.close() drops only the current one, plt.close('all') drops all.</desc>
<text class="s m" x="16" y="22">call</text>
<text class="s m" x="270" y="22" text-anchor="middle">figures kept</text>
<text class="s m" x="390" y="22" text-anchor="middle">get_fignums()</text>
<text class="s mono" x="16" y="56">fig1, ax1 = plt.subplots()</text>
<rect class="bxa" x="228" y="36" width="40" height="30" rx="3"/>
<text x="248" y="56" text-anchor="middle">1</text>
<text class="s mono" x="390" y="56" text-anchor="middle">[1]</text>
<text class="s mono" x="16" y="100">fig2, ax2 = plt.subplots()</text>
<rect class="bx" x="228" y="80" width="40" height="30" rx="3"/>
<text x="248" y="100" text-anchor="middle">1</text>
<rect class="bxa" x="276" y="80" width="40" height="30" rx="3"/>
<text x="296" y="100" text-anchor="middle">2</text>
<text class="s mono" x="390" y="100" text-anchor="middle">[1, 2]</text>
<text class="s mono" x="16" y="144">plt.close()</text>
<rect class="bxa" x="228" y="124" width="40" height="30" rx="3"/>
<text x="248" y="144" text-anchor="middle">1</text>
<text class="s mono" x="390" y="144" text-anchor="middle">[1]</text>
<text class="s mono" x="16" y="188">plt.close('all')</text>
<text class="s m" x="270" y="188" text-anchor="middle">none</text>
<text class="s mono" x="390" y="188" text-anchor="middle">[]</text>
<rect class="bxa" x="16" y="222" width="14" height="14" rx="2"/>
<text class="s m" x="36" y="234">= current figure (gcf)</text>
<text class="s wa" x="16" y="260">never closed in a loop → MemoryError</text>
</svg>
<figcaption>Figures pile up until you close them; plt.close() drops only the current one, plt.close('all') drops all.</figcaption>
</figure>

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
