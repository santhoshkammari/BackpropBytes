# 046 — The Spaghetti Script

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A spaghetti script is a procedural script with **no cohesion and maximum coupling**: "a script written top to bottom, with no separation between input handling, business logic, and output, has every line implicitly dependent on every other line." Fixing it is the unlock to classes, functions, and modules.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: a spaghetti script is one box where parse, calc, format and shared variables all link to each other. Right: structured code has input, logic and output boxes joined by one thin link each."><title>Left: a spaghetti script is one box where parse, calc, format and shared variables all link to each other. Right: structured code has input, logic and output boxes joined by one thin link each.</title><desc>The spaghetti script has links between every pair of parts inside one unit; the structured version has three parts in a line with thin links.</desc>
<defs><marker id="d065a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Spaghetti: one unit</text>
<rect class="bxw" x="20" y="40" width="210" height="180" rx="6"/>
<path class="lw" d="M72.0,83.0 L182.0,83.0"/><path class="lw" d="M72.0,83.0 L72.0,183.0"/><path class="lw" d="M72.0,83.0 L182.0,183.0"/><path class="lw" d="M182.0,83.0 L72.0,183.0"/><path class="lw" d="M182.0,83.0 L182.0,183.0"/><path class="lw" d="M72.0,183.0 L182.0,183.0"/><rect class="bx" x="40" y="70" width="64" height="26" rx="4"/><text class="s" x="72.0" y="88" text-anchor="middle">parse</text><rect class="bx" x="150" y="70" width="64" height="26" rx="4"/><text class="s" x="182.0" y="88" text-anchor="middle">calc</text><rect class="bx" x="40" y="170" width="64" height="26" rx="4"/><text class="s" x="72.0" y="188" text-anchor="middle">format</text><rect class="bx" x="150" y="170" width="64" height="26" rx="4"/><text class="s" x="182.0" y="188" text-anchor="middle">vars</text>
<text class="s wa" x="125" y="212" text-anchor="middle">all parts linked</text>
<text class="h" x="270" y="24">Structured</text>
<rect class="bx" x="280" y="40" width="180" height="36" rx="5"/><text x="370" y="63" text-anchor="middle">input</text>
<path class="lo" d="M370,76 V100" marker-end="url(#d065a)"/>
<rect class="bxo" x="280" y="102" width="180" height="36" rx="5"/><text x="370" y="125" text-anchor="middle">logic (pure)</text>
<path class="lo" d="M370,138 V162" marker-end="url(#d065a)"/>
<rect class="bx" x="280" y="164" width="180" height="36" rx="5"/><text x="370" y="187" text-anchor="middle">output</text>
<text class="s ok" x="370" y="224" text-anchor="middle">one thin link each</text>
</svg>
<figcaption>The spaghetti script has links between every pair of parts inside one unit; the structured version has three parts in a line with thin links.</figcaption>
</figure>

---

## Deep reads

### Source 1: learnwithpath — the definition and the fix
**URL:** https://learnwithpath.com/blog/how-to-structure-code-instead-of-spaghetti

- **Definition:** "a script written top to bottom, with no separation between input handling, business logic, and output, has every line implicitly dependent on every other line. Change one variable near the top and you have to re-read the whole file to know what else broke."
- **Coupling/cohesion** (Constantine and Yourdon, 1979): "A spaghetti script is, in this vocabulary, a single unit with almost no cohesion (it does input parsing, calculation, and output formatting all at once) glued together with maximum coupling (every part reaches directly into every other part's variables)."
- The fix: "draw boundaries around single responsibilities and keep the connections between them thin."
- **Cyclomatic complexity** (Thomas McCabe, 1976): one plus the number of decision points. Count branches, not lines.
- **Single Responsibility Principle** (Robert C. Martin, 2003): a class or a function "should have only one reason to change."
- **Steps:** (1) Name the responsibility. (2) Rule of Three: write once, repeat once, extract on the third. (3) Separate input, logic, and output. (4) Count branches, not lines. (5) Make it work first, then restructure. (6) Read real structured open-source code every week.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A small function with two if statements and its flow graph: x below 0 leads to low, else x above 100 leads to high, else ok. Two decisions give complexity 1 + 2 = 3, three paths."><title>A small function with two if statements and its flow graph: x below 0 leads to low, else x above 100 leads to high, else ok. Two decisions give complexity 1 + 2 = 3, three paths.</title><desc>Count the decision points, not the lines: two ifs give a cyclomatic complexity of 3, one per path.</desc>
<defs><marker id="d065b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono s" x="20" y="44">def check(x):</text><text class="mono s" x="20" y="66">    if x &lt; 0:</text><text class="mono s" x="20" y="88">        return "low"</text><text class="mono s" x="20" y="110">    if x &gt; 100:</text><text class="mono s" x="20" y="132">        return "high"</text><text class="mono s" x="20" y="154">    return "ok"</text>
<rect class="bxa" x="250" y="26" width="110" height="34" rx="5"/><text class="mono" x="305" y="48" text-anchor="middle">x &lt; 0 ?</text>
<path class="ln" d="M360,43 H396" marker-end="url(#d065b)"/><text class="s m" x="380" y="34" text-anchor="middle">yes</text>
<rect class="bxw" x="400" y="26" width="70" height="34" rx="5"/><text class="mono" x="435" y="48" text-anchor="middle">low</text>
<path class="ln" d="M305,60 V94" marker-end="url(#d065b)"/><text class="s m" x="312" y="82">no</text>
<rect class="bxa" x="250" y="96" width="110" height="34" rx="5"/><text class="mono" x="305" y="118" text-anchor="middle">x &gt; 100 ?</text>
<path class="ln" d="M360,113 H396" marker-end="url(#d065b)"/><text class="s m" x="380" y="104" text-anchor="middle">yes</text>
<rect class="bxw" x="400" y="96" width="70" height="34" rx="5"/><text class="mono" x="435" y="118" text-anchor="middle">high</text>
<path class="ln" d="M305,130 V164" marker-end="url(#d065b)"/><text class="s m" x="312" y="152">no</text>
<rect class="bxo" x="250" y="166" width="110" height="34" rx="5"/><text class="mono" x="305" y="188" text-anchor="middle">ok</text>
<text class="mono s ac" x="20" y="240">decisions: 2  →  complexity = 1 + 2 = 3</text>
<text class="s" x="20" y="266">three paths through the code: low, high, ok</text>
</svg>
<figcaption>Count the decision points, not the lines: two ifs give a cyclomatic complexity of 3, one per path.</figcaption>
</figure>

### Source 2: Mata — how to finally stop writing messy Python
**URL:** https://medium.com/the-pythonworld/how-i-finally-stopped-writing-messy-python-code-d3f8c21a854b

- Bad naming: `x = get_data(); y = process(x); z = calc(y)` → replaces `z` with descriptive nouns (`users`, `orders`).
- Giant functions: "If a function starts feeling like a paragraph instead of a sentence, I split it." The `process_and_save` → `clean_data` + `save_to_file` + `process_and_save` refactor.
- Use the Python Standard Library: `pathlib`, `collections`, `itertools`, `functools.lru_cache`. "Instead of messy DIY hacks, now I lean on what Python already offers."
- Tests: "I used to skip tests because 'this script is small.' But small scripts grow, and without tests, changes break everything silently."
- Modules: "I once dumped all my code into a single script.py. It worked — until it didn't." Replace with `utils.py`, `models.py`, `services.py` in a package.

### Source 3: Mango Developer — the trading bot refactoring
**URL:** https://mangodeveloper.com/articles/from-spaghetti-script-to-modular-bot-one-developers-path-to-algorithmic-trading

- The original script: "tight coupling, blocking sleeps, no error handling, and hard-coded position size of 1 share."
- The breakthrough: "It wasn't a new library or a smarter indicator. It was architecture." Three layers: data fetcher, signal generator, executor. A config file holds credentials. A main loop orchestrates.
- **Separation of concerns:** the signal module function takes pure data, no I/O — "You can unit test it with a hard-coded list of numbers in a REPL. No API keys required. No network calls."
- The refactored fetcher: 20 candles in one request instead of 20 separate calls with sleeps.
- Two critical traps: ignoring API rate limits (throttling/banning), and mixing data fetching with decision logic (which kills backtesting).
- "The modular design allows swapping strategies (RSI, LSTM) or brokerages (Interactive Brokers, Tradier) by changing only one module."

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Trading bot after the refactor: a main loop drives three modules, data fetcher, signal and executor, and data flows from fetcher to signal to executor. A unit test calls the signal module with a list of numbers, with no API keys and no network."><title>Trading bot after the refactor: a main loop drives three modules, data fetcher, signal and executor, and data flows from fetcher to signal to executor. A unit test calls the signal module with a list of numbers, with no API keys and no network.</title><desc>Each layer does one job; because the signal module has no I/O, a test can feed it plain numbers.</desc>
<defs><marker id="d065c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d065d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d065e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="16" width="140" height="34" rx="5"/><text x="240" y="38" text-anchor="middle">main loop</text>
<path class="ln dash" d="M200,50 L100,86" marker-end="url(#d065c)"/><path class="ln dash" d="M240,50 V86" marker-end="url(#d065c)"/><path class="ln dash" d="M280,50 L380,86" marker-end="url(#d065c)"/>
<rect class="bx" x="20" y="88" width="130" height="50" rx="5"/><text x="85" y="110" text-anchor="middle">data fetcher</text><text class="s m" x="85" y="128" text-anchor="middle">gets candles</text>
<path class="la" d="M150,113 H173" marker-end="url(#d065d)"/>
<rect class="bxa" x="175" y="88" width="130" height="50" rx="5"/><text x="240" y="110" text-anchor="middle">signal</text><text class="s" x="240" y="128" text-anchor="middle">pure, no I/O</text>
<path class="la" d="M305,113 H328" marker-end="url(#d065d)"/>
<rect class="bx" x="330" y="88" width="130" height="50" rx="5"/><text x="395" y="110" text-anchor="middle">executor</text><text class="s m" x="395" y="128" text-anchor="middle">sends orders</text>
<text class="s m" x="85" y="160" text-anchor="middle">20 candles in 1 call</text>
<text class="s m" x="395" y="160" text-anchor="middle">swap broker here</text>
<path class="lo" d="M240,198 V140" marker-end="url(#d065e)"/>
<rect class="bxo" x="165" y="200" width="150" height="50" rx="5"/><text x="240" y="222" text-anchor="middle">unit test</text><text class="s" x="240" y="240" text-anchor="middle">a list of numbers</text>
<text class="s ok" x="240" y="272" text-anchor="middle">no API keys, no network</text>
</svg>
<figcaption>Each layer does one job; because the signal module has no I/O, a test can feed it plain numbers.</figcaption>
</figure>

## The single fact

A spaghetti script is one unit with no cohesion and maximum coupling — every line depends on every other. The path out is the same one in every case: **one responsibility per unit**, verified by the ability to test that unit in isolation. The trading bot case study proves it: three layers, each reading one thing (data), feeling one thing (signal), doing one thing (execute).

## Source list

1. `learnwithpath-structure.md` — the definition, cohesion/coupling, SRP, step-by-step structuring
2. `medium-messy-python.md` — the before/after of messy Python code: naming, splitting, stdlib, tests, modules
3. `mango-trading-bot.md` — the monolithic bot → 3-layer refactoring case study
