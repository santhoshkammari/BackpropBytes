# 046 — The Spaghetti Script

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A spaghetti script is a procedural script with **no cohesion and maximum coupling**: "a script written top to bottom, with no separation between input handling, business logic, and output, has every line implicitly dependent on every other line." Fixing it is the unlock to classes, functions, and modules.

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

## The single fact

A spaghetti script is one unit with no cohesion and maximum coupling — every line depends on every other. The path out is the same one in every case: **one responsibility per unit**, verified by the ability to test that unit in isolation. The trading bot case study proves it: three layers, each reading one thing (data), feeling one thing (signal), doing one thing (execute).

## Source list

1. `learnwithpath-structure.md` — the definition, cohesion/coupling, SRP, step-by-step structuring
2. `medium-messy-python.md` — the before/after of messy Python code: naming, splitting, stdlib, tests, modules
3. `mango-trading-bot.md` — the monolithic bot → 3-layer refactoring case study
