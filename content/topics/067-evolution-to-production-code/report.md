# 067 — Evolution to production code

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Code evolves toward production when a single file grows: hundreds of lines, questions about what a function expects, the same `__init__` written over and over, and nobody knowing how to reuse it. The evolution is a sequence of the smallest tools that answer each question: type hints for inputs and outputs, dataclasses for data-holding classes, packaging for module boundaries. Production code also needs structure (a `src/` directory, a `tests/` directory, a `pyproject.toml` with ruff/mypy/pytest settings), typed configs (dataclass for internal, Pydantic at external boundaries), logging instead of `print`, and tests that start small. The decision rule — choose the smallest tool that makes the code easier to understand, and a regular class beats a dataclass when construction and invariants are complex.

---

## Deep reads

### Source 1: AyushKGupta — from scripts to clean projects
**URL:** https://ayushkgupta.hashnode.dev/from-python-scripts-to-clean-projects-type-hints-dataclasses-and-packaging
**Author:** Ayush KGupta

- "Your first Python script usually starts as one file. A few functions. Maybe a class. Maybe a list or two. Then one day, the file has grown to hundreds of lines, and suddenly simple questions become annoying: What does this function expect? Why am I writing the same `__init__` again? Where should this code live? How can someone else reuse it?"
- Three features: "1. Type hints make the expected shape of our code clearer. 2. Dataclasses remove boilerplate when creating data-oriented classes. 3. Packaging gives our project a proper structure and makes it installable."
- Dataclasses: "Python automatically creates an initializer... It also gives us a useful representation... And equality works naturally... The important idea is that a dataclass isn't a replacement for classes. It is still a normal Python class. It's simply a convenient way to create classes whose main purpose is storing structured data."
- Rule of thumb: "Use type hints to clarify inputs, outputs, and data structures. Use dataclasses when a class mainly represents data. Create a package once a script needs clear module boundaries or should be reusable elsewhere."
- "A dataclass is not mandatory: a regular class can be the clearer choice when construction and invariants are complex. The point is to choose the smallest tool that makes the code easier to understand."

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="Each question about a growing script maps to the smallest tool: unclear inputs give type hints, data-holding classes give a dataclass unless setup is complex, and reuse gives a package."><title>Each question about a growing script maps to the smallest tool: unclear inputs give type hints, data-holding classes give a dataclass unless setup is complex, and reuse gives a package.</title><desc>Each growing-code question has its own small tool; a plain class wins when construction is complex.</desc>
<defs><marker id="d093a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d093b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Question in the code → smallest tool</text>
<rect class="bx" x="20" y="40" width="240" height="34" rx="5"/><text class="s" x="140" y="61" text-anchor="middle">Inputs or outputs unclear?</text>
<path class="lo" d="M260,57 H298" marker-end="url(#d093b)"/><text class="s m" x="279" y="51" text-anchor="middle">yes</text>
<rect class="bxo" x="300" y="40" width="200" height="34" rx="5"/><text x="400" y="62" text-anchor="middle">type hints</text>
<rect class="bx" x="20" y="96" width="240" height="34" rx="5"/><text class="s" x="140" y="117" text-anchor="middle">Class mainly holds data?</text>
<path class="ln" d="M140,130 V154" marker-end="url(#d093a)"/><text class="s m" x="150" y="147">yes</text>
<rect class="bx" x="20" y="156" width="240" height="34" rx="5"/><text class="s" x="140" y="177" text-anchor="middle">Complex setup or invariants?</text>
<path class="ln" d="M260,173 H298" marker-end="url(#d093a)"/><text class="s m" x="279" y="167" text-anchor="middle">yes</text>
<rect class="bx" x="300" y="156" width="200" height="34" rx="5"/><text x="400" y="178" text-anchor="middle">regular class</text>
<path class="lo" d="M200,190 V243 H298" marker-end="url(#d093b)"/><text class="s m" x="208" y="210">no</text>
<rect class="bxo" x="300" y="212" width="200" height="62" rx="5"/><text x="400" y="233" text-anchor="middle">@dataclass</text>
<text class="s m" x="400" y="251" text-anchor="middle">free __init__, __repr__</text><text class="s m" x="400" y="266" text-anchor="middle">and __eq__</text>
<rect class="bx" x="20" y="288" width="240" height="34" rx="5"/><text class="s" x="140" y="309" text-anchor="middle">Need reuse or module borders?</text>
<path class="lo" d="M260,305 H298" marker-end="url(#d093b)"/><text class="s m" x="279" y="299" text-anchor="middle">yes</text>
<rect class="bxo" x="300" y="288" width="200" height="34" rx="5"/><text x="400" y="310" text-anchor="middle">package</text>
</svg>
<figcaption>Each growing-code question has its own small tool; a plain class wins when construction is complex.</figcaption>
</figure>

### Source 2: Hélain Zimmermann — ML project production evolution
**URL:** https://helain-zimmermann.com/blog/python-best-practices-for-ml-engineers
**Author:** Hélain Zimmermann

- "Most ML projects start in a notebook. That is fine, but notebooks should not be the final form of your code."
- Project layout with `src/my_project/` for production code, `notebooks/` for exploration, `tests/` for tests. "Promote stable notebook logic into modules in `src/` as soon as it solidifies."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Project tree: my_project holds pyproject.toml with ruff, mypy and pytest settings, src/my_project for production code, notebooks for exploration and tests for small unit tests. Stable notebook logic is promoted into src."><title>Project tree: my_project holds pyproject.toml with ruff, mypy and pytest settings, src/my_project for production code, notebooks for exploration and tests for small unit tests. Stable notebook logic is promoted into src.</title><desc>Stable logic moves from notebooks into src/, tests sit beside it, and pyproject.toml holds the tool settings.</desc>
<defs><marker id="d093c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="16" width="130" height="30" rx="4"/><text class="mono" x="30" y="36">my_project/</text>
<path class="ln" d="M40,46 V266 M40,86 H58 M40,146 H58 M40,206 H58 M40,266 H58"/>
<rect class="bx" x="60" y="70" width="160" height="32" rx="4"/><text class="mono" x="70" y="91">pyproject.toml</text>
<path class="ln dash" d="M220,86 H260"/>
<rect class="bx" x="262" y="62" width="200" height="58" rx="4"/>
<text class="s mono" x="270" y="82">[tool.ruff]</text><text class="s mono" x="270" y="98">[tool.mypy]</text><text class="s mono" x="270" y="114">[tool.pytest.ini_options]</text>
<rect class="bxa" x="60" y="130" width="160" height="32" rx="4"/><text class="mono" x="70" y="151">src/my_project/</text>
<text class="s m" x="262" y="151">production code</text>
<rect class="bx" x="60" y="190" width="160" height="32" rx="4"/><text class="mono" x="70" y="211">notebooks/</text>
<path class="la" d="M220,206 H240 V150 H224" marker-end="url(#d093c)"/>
<text class="s ac" x="248" y="182">promote stable logic</text>
<text class="s m" x="262" y="211">exploration</text>
<rect class="bx" x="60" y="250" width="160" height="32" rx="4"/><text class="mono" x="70" y="271">tests/</text>
<text class="s m" x="262" y="263">small unit tests:</text><text class="s m" x="262" y="279">data, features, metrics</text>
</svg>
<figcaption>Stable logic moves from notebooks into src/, tests sit beside it, and pyproject.toml holds the tool settings.</figcaption>
</figure>

- "Use Python type hints consistently... Static analyzers like `mypy` can catch many bugs before you run expensive training."
- "Model and training configurations should be structured, not random dictionaries." `@dataclass class TrainingConfig` for internal configs; Pydantic for configs from JSON/YAML/env. "Strongly typed configs make configuration choices traceable and safe."
- "Logging, not printing." `print` is fine while exploring; training jobs need structured logs. The `setup_logger` example with stream + file handlers.
- "You do not need a full TDD setup, but a few tests already prevent painful bugs." Unit tests for data loading, feature transformations, evaluation metrics, critical business logic.

<figure class="dg">
<svg viewBox="0 0 480 346" role="img" aria-label="Outside data from JSON, YAML or env goes through a Pydantic model; defaults written in code live in a dataclass config. Both feed the training job, which logs through setup_logger to a console stream handler and a log file handler."><title>Outside data from JSON, YAML or env goes through a Pydantic model; defaults written in code live in a dataclass config. Both feed the training job, which logs through setup_logger to a console stream handler and a log file handler.</title><desc>Outside config passes a Pydantic check, inside config is a dataclass, and the job logs to both console and file.</desc>
<defs><marker id="d093d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d093e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Typed configs in, logs out</text>
<text class="s m" x="115" y="46" text-anchor="middle">outside data</text><text class="s m" x="365" y="46" text-anchor="middle">inside code</text>
<rect class="bx" x="20" y="56" width="190" height="34" rx="5"/><text x="115" y="78" text-anchor="middle">JSON / YAML / env</text>
<path class="ln" d="M115,90 V110" marker-end="url(#d093d)"/>
<rect class="bxa" x="20" y="112" width="190" height="34" rx="5"/><text x="115" y="134" text-anchor="middle">Pydantic model</text>
<rect class="bx" x="270" y="56" width="190" height="34" rx="5"/><text x="365" y="78" text-anchor="middle">defaults in code</text>
<path class="ln" d="M365,90 V110" marker-end="url(#d093d)"/>
<rect class="bxa" x="270" y="112" width="190" height="34" rx="5"/><text x="365" y="134" text-anchor="middle">@dataclass config</text>
<path class="ln" d="M115,146 V197 H148" marker-end="url(#d093d)"/>
<path class="ln" d="M365,146 V197 H332" marker-end="url(#d093d)"/>
<rect class="bxa" x="150" y="180" width="180" height="34" rx="5"/><text x="240" y="202" text-anchor="middle">training job</text>
<path class="ln" d="M240,214 V236" marker-end="url(#d093d)"/>
<rect class="bx" x="150" y="238" width="180" height="34" rx="5"/><text class="mono" x="240" y="260" text-anchor="middle">setup_logger</text>
<text class="s wa" x="20" y="260">not print()</text>
<path class="lo" d="M200,272 L131,296" marker-end="url(#d093e)"/>
<path class="lo" d="M280,272 L349,296" marker-end="url(#d093e)"/>
<rect class="bxo" x="40" y="298" width="170" height="34" rx="5"/><text x="125" y="320" text-anchor="middle">stream: console</text>
<rect class="bxo" x="270" y="298" width="170" height="34" rx="5"/><text x="355" y="320" text-anchor="middle">file: log file</text>
</svg>
<figcaption>Outside config passes a Pydantic check, inside config is a dataclass, and the job logs to both console and file.</figcaption>
</figure>

### Source 3: Software Patterns Lexicon — modern Python features as design, tooling as design
**URL:** https://softwarepatternslexicon.com/python/best-practices/keeping-up-with-language-features/
**Author:** Software Patterns Lexicon

- "The modern features are not decorative here: `Protocol` defines the dependency boundary. `dataclass(frozen=True, slots=True)` makes each strategy lightweight and immutable. The registry keeps external string values away from domain logic."
- "Keeping up with language features is not only about syntax. It also includes packaging, linting, formatting, type checking, and runtime configuration."
- "A modern Python project should usually have: `pyproject.toml` with `[tool.pytest.ini_options]`, `[tool.ruff]`, `[tool.mypy]`..." — "The exact tools vary by team, but the design benefits are consistent: version requirements are explicit; tests run consistently; type assumptions are checked; formatting debates are reduced; dependency boundaries are easier to enforce."
- "Use `Protocol` for structural interfaces when you want dependency flexibility."
- `dataclass(frozen=True)` for immutable value objects.

## The single fact

Production code is the same code that kept growing, versioned and structured: notebook → `src/`, functions with type hints, dataclasses for data, Pydantic at external boundaries, structured logging, tests starting small, and a `pyproject.toml` that fixes ruff/mypy/pytest. The rule is the smallest tool that makes the code easier to understand.

## Source list

1. `ayushkgupta-scripts-to-projects.md` — from scripts to clean projects: type hints, dataclasses, packaging, rules of thumb
2. `helain-zimmermann-produces.md` — ML project evolution: notebook → `src/`, typing, configs, logging, tests
3. `spa-python-features.md` — modern Python features as design: `Protocol`, frozen dataclasses, registry, pyproject.toml