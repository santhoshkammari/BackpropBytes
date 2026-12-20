# 027 — Evolution to Production Code

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A script that works for one run is not yet production code. Production code is the same code after it has to survive other people, other machines and other runs. Each survival requirement forces one small change, and the changes arrive in a fairly stable order: a function nobody can call safely gets type hints; a tuple passed around for weeks gets a name (a dataclass); a folder of scripts gets a package boundary; a hard-coded path gets a settings object; a silent failure gets an exception and a log line; a fix nobody can re-check gets a test.

None of these steps is a rewrite. Each one is the smallest tool that answers a question the previous shape could not. This note walks that ladder end to end on one running example, shows the code at each stage, and states where the ladder stops: the point where more structure starts costing more than it explains.

---

## The idea in one line

Production code is code a stranger can safely change: every assumption it depends on is written somewhere a machine or a person can check, and every failure leaves a trail.

## How it works inside

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The evolution ladder: a script becomes typed functions, named data, a package, settings with logs, and finally tests with CI. Each stage answers a question the previous shape could not.">
<defs><marker id="d117a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The evolution ladder</text>
<text class="s m" x="20" y="44">each stage answers the question the last shape could not</text>
<rect class="bx" x="20" y="58" width="150" height="30" rx="5"/><text class="mono" x="95" y="78" text-anchor="middle">script</text>
<text class="s" x="200" y="78">works once, for you</text>
<path class="ln" d="M95,88 V102" marker-end="url(#d117a)"/>
<rect class="bx" x="20" y="104" width="150" height="30" rx="5"/><text class="mono" x="95" y="124" text-anchor="middle">typed functions</text>
<text class="s" x="200" y="124">what goes in and out?</text>
<path class="ln" d="M95,134 V148" marker-end="url(#d117a)"/>
<rect class="bx" x="20" y="150" width="150" height="30" rx="5"/><text class="mono" x="95" y="170" text-anchor="middle">named data</text>
<text class="s" x="200" y="170">what is this bundle of values?</text>
<path class="ln" d="M95,180 V194" marker-end="url(#d117a)"/>
<rect class="bx" x="20" y="196" width="150" height="30" rx="5"/><text class="mono" x="95" y="216" text-anchor="middle">package</text>
<text class="s" x="200" y="216">where does this code live?</text>
<path class="ln" d="M95,226 V240" marker-end="url(#d117a)"/>
<rect class="bx" x="20" y="242" width="150" height="30" rx="5"/><text class="mono" x="95" y="262" text-anchor="middle">settings + logs</text>
<text class="s" x="200" y="262">where does config come from?</text>
<path class="ln" d="M95,272 V286" marker-end="url(#d117a)"/>
<rect class="bxo" x="20" y="288" width="150" height="30" rx="5"/><text class="mono" x="95" y="308" text-anchor="middle">tests + CI</text>
<text class="s ok" x="200" y="308">does it still work?</text>
</svg>
<figcaption>Each rung is forced by a question the previous rung could not answer; none of them is a rewrite.</figcaption>
</figure>

### 1. The script: every assumption is implicit

The first version is always a few lines that work:

```python
rows = [l.split(",") for l in open("data/readings.csv").read().splitlines()[1:]]
hot = [r for r in rows if float(r[1]) >= 30]
print(f"{len(rows)} readings, {len(hot)} hot")
```

It encodes a lot of knowledge that is not written down: the file has a header, column 1 is a float in Celsius, column 0 is a sensor name, the file is not empty, and the working directory is the project root. It also cannot be imported without running, so nothing can test it. Every later stage removes one of those hidden assumptions.

### 2. Types: a contract a checker can read

An annotation such as `def load(path: Path) -> list[Reading]` is stored at runtime in `load.__annotations__`; CPython itself does nothing else with it. The value comes from tools: mypy, pyright and IDEs read the source statically and report mismatches before the code runs. Python's own docs say the runtime does not enforce annotations.

mypy only checks functions that have annotations, which is what makes adoption incremental: an unannotated function is treated as dynamic and passes. Adding `--strict` (which bundles `--disallow-untyped-defs` and more) turns the whole module into a checked one. The convention is to type the boundary of every public function, and let inference handle the locals.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A typed function is read by two different consumers: mypy reads the source without running it and rejects a bad call, while CPython runs the same call and returns a value because annotations are stored but never checked.">
<defs><marker id="d117b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The checker and the interpreter read the same code differently</text>
<rect class="bxa" x="140" y="42" width="200" height="38" rx="5"/><text class="s mono" x="240" y="66" text-anchor="middle">def f(x: int) -&gt; str: ...</text>
<path class="ln" d="M180,80 L120,116" marker-end="url(#d117b)"/>
<path class="ln" d="M300,80 L360,116" marker-end="url(#d117b)"/>
<rect class="bx" x="30" y="118" width="180" height="44" rx="5"/><text x="120" y="139" text-anchor="middle">mypy / pyright</text><text class="s m" x="120" y="156" text-anchor="middle">reads the code, never runs it</text>
<rect class="bx" x="270" y="118" width="180" height="44" rx="5"/><text x="360" y="139" text-anchor="middle">CPython</text><text class="s m" x="360" y="156" text-anchor="middle">runs the code</text>
<path class="ln" d="M120,162 V186" marker-end="url(#d117b)"/>
<path class="ln" d="M360,162 V186" marker-end="url(#d117b)"/>
<rect class="bxo" x="30" y="188" width="180" height="34" rx="5"/><text class="s" x="120" y="210" text-anchor="middle">f("x") is an error</text>
<rect class="bxw" x="270" y="188" width="180" height="34" rx="5"/><text class="s" x="360" y="210" text-anchor="middle">f("x") runs anyway</text>
<text class="s m" x="20" y="248">the annotation is stored on the function; nothing checks it at the call</text>
</svg>
<figcaption>The same bad call is rejected by the checker and accepted by the interpreter, because only the checker inspects annotations.</figcaption>
</figure>

Two conventions keep the contract honest:

- Annotate the public surface, not every local: `path: Path`, not `i: int` inside a loop.
- Prefer `collections.abc` types (`Iterable`, `Sequence`, `Mapping`) for parameters and concrete types (`list`, `dict`) for returns.
- When two classes only share methods, write a `Protocol` instead of a base class; PEP 544 gives structural subtyping without an explicit `class X(Y)`.

### 3. Dataclasses: values get a name

Once a `(sensor, celsius)` tuple travels between three functions, position-based access becomes a bug source. A dataclass turns the annotation into a real class:

```python
@dataclass(frozen=True, slots=True)
class Reading:
    sensor: str
    celsius: float

    def __post_init__(self) -> None:
        if not self.sensor:
            raise ValueError("sensor is required")
```

`@dataclass` reads the annotated class attributes and generates `__init__`, `__repr__` and `__eq__` from them. It does not check the types it sees; the only annotations it inspects are `ClassVar` and `InitVar`. That is why `__post_init__` exists: it runs at the end of the generated `__init__`, and is the right place for invariants the type system cannot state ("sensor is non-empty", "start is before end").

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A dataclass declaration with two annotated fields generates __init__, __repr__ and __eq__. A mutable default is rejected at class creation, and field(default_factory=list) gives each instance its own list.">
<defs><marker id="d117c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One declaration, three methods written for you</text>
<rect class="bx" x="20" y="40" width="210" height="112" rx="5"/>
<text class="s mono" x="30" y="60">@dataclass</text>
<text class="s mono" x="30" y="80">class Reading:</text>
<text class="s mono" x="40" y="100">sensor: str</text>
<text class="s mono" x="40" y="120">celsius: float</text>
<text class="s mono m" x="30" y="142"># annotations, not values</text>
<path class="lo" d="M230,60 H268" marker-end="url(#d117c)"/>
<path class="lo" d="M230,90 H268" marker-end="url(#d117c)"/>
<path class="lo" d="M230,120 H268" marker-end="url(#d117c)"/>
<rect class="bxo" x="270" y="44" width="180" height="30" rx="5"/><text class="s mono" x="360" y="64" text-anchor="middle">__init__</text>
<rect class="bxo" x="270" y="84" width="180" height="30" rx="5"/><text class="s mono" x="360" y="104" text-anchor="middle">__repr__</text>
<rect class="bxo" x="270" y="124" width="180" height="30" rx="5"/><text class="s mono" x="360" y="144" text-anchor="middle">__eq__</text>
<line class="gr" x1="20" y1="166" x2="460" y2="166"/>
<text class="s m" x="20" y="186">the type is not checked: Reading("", "hot") is accepted</text>
<rect class="bxw" x="20" y="198" width="440" height="32" rx="5"/><text class="s" x="30" y="219">celsius: list = [] → ValueError at class creation</text>
<text class="s" x="20" y="252">field(default_factory=list) → a new list per instance</text>
<text class="s" x="20" y="274">frozen=True → assignment raises FrozenInstanceError</text>
</svg>
<figcaption>The decorator writes the boring methods from the fields; it never validates their values, so invariants belong in __post_init__.</figcaption>
</figure>

The flags that matter in practice:

- `frozen=True` blocks assignment (a shallow immutability: a list field can still be mutated; use a tuple).
- `slots=True` returns a new class with `__slots__`, dropping the per-instance `__dict__`.
- `field(default_factory=list)` is mandatory for mutable defaults; a plain `[]` raises `ValueError` at import time.
- `dataclasses.replace(r, celsius=31)` builds a new instance through `__init__`, so `__post_init__` runs again.

### 4. The package: a border and a name

The file stops being a script when something else imports it. The minimum package is a directory with `__init__.py`, a `pyproject.toml`, and the code under `src/`:

```
readings/
├── pyproject.toml
├── src/readings/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   └── __main__.py
└── tests/
    └── test_models.py
```

The `src/` layout is not cosmetic. Without it, running pytest from the project root puts the current directory on `sys.path`, so `import readings` finds the folder you are editing, not the package you would install. Tests then pass against code that may not even be included in the wheel. With `src/`, the only importable copy is the installed one (editable install or `uv sync`), and pytest's own docs recommend this layout for exactly that reason.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Flat layout: the tests import the mypkg folder in the working directory, so a broken package can still pass. src layout: the tests import only the installed copy, so passing tests mean the shipped package works.">
<defs><marker id="d117d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d117e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Why src/</text>
<text class="h" x="20" y="56">flat layout</text>
<rect class="bx" x="20" y="68" width="170" height="28" rx="4"/><text class="s mono" x="30" y="87">project/</text>
<rect class="bx" x="38" y="110" width="134" height="28" rx="4"/><text class="s mono" x="48" y="129">mypkg/</text>
<rect class="bx" x="38" y="152" width="134" height="28" rx="4"/><text class="s mono" x="48" y="171">tests/</text>
<path class="lw" d="M105,152 V140" marker-end="url(#d117d)"/>
<text class="s wa" x="112" y="203">import finds ./mypkg</text>
<text class="s wa" x="112" y="220">(the working directory)</text>
<rect class="bxw" x="20" y="234" width="180" height="32" rx="5"/><text class="s" x="110" y="255" text-anchor="middle">green tests, broken wheel</text>
<line class="gr" x1="240" y1="40" x2="240" y2="280"/>
<text class="h" x="260" y="56">src layout</text>
<rect class="bx" x="260" y="68" width="170" height="28" rx="4"/><text class="s mono" x="270" y="87">project/</text>
<rect class="bx" x="278" y="110" width="134" height="28" rx="4"/><text class="s mono" x="288" y="129">src/mypkg/</text>
<rect class="bx" x="278" y="152" width="134" height="28" rx="4"/><text class="s mono" x="288" y="171">tests/</text>
<path class="lo" d="M345,180 V204" marker-end="url(#d117e)"/>
<rect class="bxo" x="260" y="206" width="180" height="30" rx="5"/><text class="s mono" x="350" y="226" text-anchor="middle">installed mypkg</text>
<text class="s ok" x="260" y="258">only the shipped copy imports</text>
<rect class="bxo" x="260" y="266" width="180" height="28" rx="5"/><text class="s" x="350" y="285" text-anchor="middle">green tests mean it ships</text>
</svg>
<figcaption>Without src/ the tests can pass against a folder that never ships; with it they exercise the installed package.</figcaption>
</figure>

`pyproject.toml` is the other half of the border: it declares the name, the dependencies, the build backend, the console entry point and every tool setting in one place. A `[project.scripts]` line such as `readings = "readings.__main__:main"` makes pip install a `readings` command whose wrapper is essentially `sys.exit(main())`, so `main` should return an int (0 success), never a string. `python -m readings` runs `__main__.py` directly; keep that file thin, with the logic in importable functions, because `__main__.py` is executed as `__main__` and is awkward to test.

### 5. Config: read the environment once, at the edge

Hard-coded paths and thresholds are the first thing that breaks on another machine. The twelve-factor rule is to keep config in environment variables, because config varies between deploys while code does not. The practical shape is one function at startup that reads the environment, validates it, and returns a plain frozen object:

```python
@dataclass(frozen=True)
class Config:
    data_dir: Path
    threshold: float = 30.0

def load_config() -> Config:  # the only place that reads the environment
    return Config(
        data_dir=Path(os.environ["READINGS_DIR"]),
        threshold=float(os.environ.get("READINGS_THRESHOLD", "30")),
    )
```

If the values arrive from outside (env, JSON, YAML), a `pydantic-settings` `BaseSettings` class does the parsing and validation for you, reports every bad field with its name, and can read a `.env` file (environment variables still win over the file). One documented trap: unknown environment variables are ignored even with `extra="forbid"`, so a typo like `READINGS_PRT` silently keeps the default. Give required fields no default and they fail loudly instead.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Environment variables and dotenv files enter a pydantic Settings object at startup, which validates them into a frozen Config dataclass passed to core functions. Core functions never read the environment themselves.">
<defs><marker id="d117f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Config crosses one boundary, once</text>
<rect class="bx" x="20" y="42" width="180" height="32" rx="5"/><text class="s" x="110" y="63" text-anchor="middle">env vars / .env / CLI</text>
<path class="ln" d="M110,74 V94" marker-end="url(#d117f)"/>
<rect class="bxa" x="20" y="96" width="180" height="46" rx="5"/><text class="s" x="110" y="117" text-anchor="middle">Settings (pydantic)</text><text class="s m" x="110" y="134" text-anchor="middle">parses, validates, names the field</text>
<path class="ln" d="M110,142 V162" marker-end="url(#d117f)"/>
<rect class="bxo" x="20" y="164" width="180" height="46" rx="5"/><text class="s" x="110" y="185" text-anchor="middle">Config (frozen dataclass)</text><text class="s m" x="110" y="202" text-anchor="middle">plain typed values</text>
<path class="ln" d="M110,210 V230" marker-end="url(#d117f)"/>
<rect class="bx" x="20" y="232" width="180" height="36" rx="5"/><text class="s" x="110" y="255" text-anchor="middle">core functions</text>
<line class="gr dash" x1="216" y1="36" x2="216" y2="280"/>
<text class="s ok" x="236" y="52">below the line: no os.environ</text>
<rect class="bxw" x="236" y="70" width="224" height="64" rx="5"/>
<text class="s mono" x="246" y="92">READINGS_THRESHOLD=abc</text>
<text class="s" x="246" y="112">ValidationError: threshold</text>
<text class="s" x="246" y="128">Input should be a valid number</text>
<text class="s m" x="236" y="158">fails at startup, not after an hour</text>
<rect class="bxo" x="236" y="176" width="224" height="46" rx="5"/><text class="s" x="246" y="197">tests build Config(...) directly</text><text class="s m" x="246" y="214">no monkeypatching the environment</text>
<text class="s m" x="236" y="250">one read, one validation, one object</text>
<text class="s m" x="236" y="268">passed down as an argument</text>
</svg>
<figcaption>Outside values are validated once at startup into a frozen object; nothing below the boundary touches the environment.</figcaption>
</figure>

### 6. Failures: exceptions carry the story, logs carry the trail

Two different jobs, often confused:

- An **exception** answers "what went wrong?" and stops the current path. Raise the most specific built-in you have (`ValueError`, `KeyError`, `OSError`) or your own `class ConfigError(Exception)`. When you translate one error into another, chain it:

```python
try:
    readings = load(cfg.data_dir / "readings.csv")
except OSError as exc:
    raise RuntimeError(f"cannot read {cfg.data_dir}") from exc
```

  The `from exc` clause keeps the original `FileNotFoundError` in the traceback ("The above exception was the direct cause of the following exception"). Without it, the root cause disappears. `raise ... from None` does the opposite: it hides a chain on purpose.

- A **log** answers "what happened, in what order, in which run?" Loggers form a hierarchy by dotted name; a module-level `logger = logging.getLogger(__name__)` makes the trail readable, because the record already says which module emitted it. Configure handlers once, in the entry point (`logging.basicConfig` or `dictConfig`). A library should add only a `NullHandler` and never configure the root logger: that is the application's decision.

Levels are a contract, not decoration: `DEBUG` (10) for diagnosis, `INFO` (20) for normal milestones, `WARNING` (30) for "unexpected but still working", `ERROR` (40) for "this operation failed", `CRITICAL` (50) for "the process may not continue". The root logger defaults to `WARNING`, which is why `logger.info` prints nothing until you configure it.

The two rules that prevent the classic bugs:

```python
except Exception:           # too broad: hides bugs and swallows KeyboardInterrupt with bare except
    pass                     # ...and does nothing with the error

except OSError as exc:
    logger.exception("cannot read %s", path)   # log with the traceback...
    raise                                      # ...and let the caller decide
```

Never both log and re-raise the same error at every level: the same traceback appears five times. Log once where you handle it, or add context and re-raise.

### 7. Tests: pin the behaviour, then let CI enforce it

A test is the only artifact that says "this still works" after the next change. The shape that survives refactors tests public behaviour, not internals:

```python
def test_summary_flags_hot_readings(tmp_path: Path) -> None:
    p = tmp_path / "readings.csv"
    p.write_text("sensor,celsius\nboiler,31\nintake,20\n")
    s = summarize(load(p), threshold=30)
    assert (s.n, s.mean, [r.sensor for r in s.hot]) == (2, 25.5, ["boiler"])
```

`tmp_path` is a fixture: pytest creates a fresh directory per test. `@pytest.mark.parametrize` turns one test into a table of cases. Coverage is a map of what you forgot, not a score to maximize; 100% coverage of trivial code proves nothing about the tricky branch.

CI is the same commands, run on every push: `ruff check`, `ruff format --check`, `mypy`, `pytest`. Ruff reads its config from `[tool.ruff]` in `pyproject.toml` (line length 88 by default, target version inferred from `requires-python`); mypy reads `[tool.mypy]`; pytest reads `[tool.pytest.ini_options]`. One file, one truth.

---

## Code that runs

The whole ladder in one example, stdlib only. The package is `readings` with three modules; the file set is the one shown above.

```python
# src/readings/models.py
from dataclasses import dataclass, field
from pathlib import Path

@dataclass(frozen=True, slots=True)
class Reading:
    sensor: str
    celsius: float

    def __post_init__(self) -> None:
        if not self.sensor:
            raise ValueError("sensor is required")

@dataclass(frozen=True)
class Summary:
    n: int
    mean: float
    hot: list[Reading] = field(default_factory=list)

def load(path: Path) -> list[Reading]:
    lines = path.read_text().splitlines()[1:]  # header
    return [Reading(sensor, float(c)) for sensor, c in (l.split(",") for l in lines)]

def summarize(readings: list[Reading], threshold: float = 30.0) -> Summary:
    if not readings:
        return Summary(0, float("nan"))
    mean = sum(r.celsius for r in readings) / len(readings)
    return Summary(len(readings), mean, [r for r in readings if r.celsius >= threshold])
```

```python
# src/readings/__main__.py
import logging
import sys

from .config import load_config
from .models import load, summarize

log = logging.getLogger(__name__)

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    try:
        readings = load(cfg.data_dir / "readings.csv")
    except OSError as exc:
        raise RuntimeError(f"cannot read {cfg.data_dir}") from exc
    s = summarize(readings, cfg.threshold)
    log.info("read %d readings, mean %.1f, %d hot", s.n, s.mean, len(s.hot))
    return 0 if s.n else 1

if __name__ == "__main__":
    sys.exit(main())
```

`data/readings.csv` holds three rows (`boiler,31`, `intake,20`, `boiler,35`). Running the installed package with a threshold of 32:

```
$ READINGS_DIR=data READINGS_THRESHOLD=32 python -m readings
INFO __main__: read 3 readings, mean 28.7, 1 hot
$ echo $?
0
```

Note the logger name: `__main__`, because `-m` executes `__main__.py` as the top-level module. The tests:

```
$ python -m pytest -q tests
.....                                                                    [100%]
5 passed in 0.01s
```

And the failure path, when the directory does not exist:

```
$ READINGS_DIR=/nope python -m readings
Traceback (most recent call last):
  ...
FileNotFoundError: [Errno 2] No such file or directory: '/nope/readings.csv'

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  ...
RuntimeError: cannot read /nope
```

That double traceback is the point of `from exc`: the operator sees the symptom (`cannot read /nope`) and the cause (`FileNotFoundError`) in one report.

The same settings with pydantic, and a bad value:

```python
# settings_demo.py
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="READINGS_")
    data_dir: Path
    threshold: float = 30.0


print(Settings())
```

```
$ READINGS_DATA_DIR=data READINGS_THRESHOLD=abc python settings_demo.py
Traceback (most recent call last):
  ...
pydantic_core._pydantic_core.ValidationError: 1 validation error for Settings
threshold
  Input should be a valid number, unable to parse string as a number [type=float_parsing, input_value='abc', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/float_parsing

$ READINGS_DATA_DIR=data READINGS_THRESHOLD=32 python settings_demo.py
data_dir=PosixPath('data') threshold=32.0
```

The error names the field (`threshold`), the value it got, and the rule it broke, which is the whole reason to validate at the boundary instead of checking by hand further down.

---

## Pitfalls

1. **Type hints that lie.** A checker trusts the annotation, so `-> str` on a function that returns `None` buys nothing and hides the bug. Annotate what the code does; run mypy before you trust it.
2. **Treating a dataclass as a validator.** `@dataclass` never checks `celsius: float`; `Reading("boiler", "hot")` is constructed happily. Put invariants in `__post_init__`, or validate at the boundary with pydantic.
3. **A mutable default in a dataclass.** `tags: list[str] = []` raises `ValueError` the moment the class is defined; use `field(default_factory=list)`.
4. **Thinking `frozen=True` is deep.** The object cannot be reassigned, but a contained list can still be appended to; use tuples for immutable value objects.
5. **Bare `except:`.** It catches `BaseException`, including `KeyboardInterrupt` and `SystemExit`. Catch the specific exception, or `Exception` at the top of a worker that must not die.
6. **Swallowing errors.** `except Exception: pass` turns a crash into a wrong answer. Log and re-raise, or handle a specific case and document why.
7. **Logging and re-raising everywhere.** One error, five tracebacks. Add context at each layer, log once at the layer that handles it.
8. **`print` in a library, or configuring logging on import.** Libraries add a `NullHandler`; applications decide where logs go.
9. **Reading `os.environ` deep inside the code.** Tests then depend on the shell, and one process cannot run two configs. Read once at startup; pass the object.
10. **A package for one file, six layers for one function.** Structure is a cost paid for a benefit; if nobody imports it and nothing varies, the module is enough. Premature abstraction is harder to delete than to add.
11. **Tests coupled to the implementation.** Asserting on private methods or exact log strings makes every refactor red. Test the contract: inputs, outputs, errors.
12. **Adopting `--strict` everywhere on day one.** In an existing codebase the error count is demoralizing; annotate the module you touch and raise strictness per package.

## The checklist

| Question the code raises | Smallest tool | Done when |
|---|---|---|
| What does this function take and return? | type hints | every public function annotated, mypy clean |
| What is this group of values? | `@dataclass` | the tuple has a name and `__post_init__` checks invariants |
| Where does this code live? | `src/` package + `pyproject.toml` | tests import the installed copy |
| How is it started? | `__main__.py` + `[project.scripts]` | `main() -> int`, thin wrapper |
| Where does config come from? | env vars + settings object | one `load_config()`, no `os.environ` below it |
| Did something go wrong? | exceptions + `logging` | specific exception, chained cause, one log line with traceback |
| Does it still work? | pytest + CI | one command runs lint, types and tests on every push |

## What is still missing

- A real deployment section (containers, health checks, metrics) is out of scope here; this note stops at the package boundary.
- The pydantic vs dataclass decision deserves its own measured comparison (startup cost, error quality), not a rule of thumb.
- Structured (JSON) logging and log correlation is mentioned but not shown.

## Next targets

- Walk the same ladder on a project that already has 20k lines, where the order is imposed rather than chosen.
- Collect the mypy error codes that appear most in real codebases and what each one usually means.
- Compare `pytest` fixtures against plain helper functions on the same test suite.

---

<!-- Continue appending research findings as we go -->
