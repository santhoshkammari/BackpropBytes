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

### Source 2: Hélain Zimmermann — ML project production evolution
**URL:** https://helain-zimmermann.com/blog/python-best-practices-for-ml-engineers
**Author:** Hélain Zimmermann

- "Most ML projects start in a notebook. That is fine, but notebooks should not be the final form of your code."
- Project layout with `src/my_project/` for production code, `notebooks/` for exploration, `tests/` for tests. "Promote stable notebook logic into modules in `src/` as soon as it solidifies."
- "Use Python type hints consistently... Static analyzers like `mypy` can catch many bugs before you run expensive training."
- "Model and training configurations should be structured, not random dictionaries." `@dataclass class TrainingConfig` for internal configs; Pydantic for configs from JSON/YAML/env. "Strongly typed configs make configuration choices traceable and safe."
- "Logging, not printing." `print` is fine while exploring; training jobs need structured logs. The `setup_logger` example with stream + file handlers.
- "You do not need a full TDD setup, but a few tests already prevent painful bugs." Unit tests for data loading, feature transformations, evaluation metrics, critical business logic.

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