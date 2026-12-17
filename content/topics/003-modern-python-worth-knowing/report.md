# 003 — Modern Python Worth Knowing

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Python 3.10/3.11/3.12/3.13 ship major features that changed how you write Python today. This report grows as we research which features matter and which to skip.

---

## Deep reads — continuing

### Source 1: Python 3.12 What's New
**URL:** https://docs.python.org/3.13/whatsnew/3.12.html

- **PEP 695: Type parameter syntax** — New compact `def max[T](args: Iterable[T]) -> T` syntax for generic classes/functions, plus a new `type` statement for type aliases (`type Point = tuple[float, float]`). Introduces "annotation scope" semantics. [checked]
- **PEP 701: f-strings formalization** — f-strings can now reuse nested quotes, span multiple lines, contain comments and backslashes/unicode escapes. Error messages became more precise (thanks to the PEG parser). [checked]
- **PEP 684: Per-interpreter GIL** — Sub-interpreters can now have their own GIL, enabling multi-core execution. Only C API available in 3.12; Python API anticipated in 3.13. [checked]
- **PEP 669: Low impact monitoring** — New `sys.monitoring` API for profilers/debuggers with near-zero overhead, covering calls, returns, lines, exceptions, jumps. [checked]
- **PEP 688: Buffer protocol from Python** — `collections.abc.Buffer` ABC; classes implementing `__buffer__()` usable as buffer types. [checked]
- **PEP 709: Comprehension inlining** — List/dict/set comprehensions no longer create a separate function object. Up to 2x faster. Behavior changes: no separate frame in tracebacks, comprehension locals merge with function locals. [checked]
- **Improved error messages** — `Did you mean` suggestions for NameError, ImportError (suggesting available names from module), SyntaxError (e.g. `import x from y` → `from y import x`), and self-attribute suggestions in methods. [checked]
- **Typing: PEP 692** (TypedDict for `**kwargs`), **PEP 698** (`@typing.override` decorator). [checked]
- **Removals** — `distutils` removed, `asynchat`/`asyncore`/`imp` removed, many legacy modules deprecated (PEP 594), `wstr` removed from Unicode objects (PEP 623). [checked]
- **stdlib additions** — `itertools.batched()`, `math.sumprod()`, `pathlib.Path.walk()`, `sqlite3` CLI, `uuid` CLI. [checked]
- **sum() uses Neumaier summation** (Raymond Hettinger) — better accuracy and commutativity for floats. [checked]

### Source 2: Python 3.11 What's New
**URL:** https://docs.python.org/3.12/whatsnew/3.11.html

- **Speedup: 10-60% faster than 3.10** — The Faster CPython project. Frozen imports / static code objects (10-15% faster startup). Cheaper lazy frames, inlined Python function calls, PEP 659 specializing adaptive interpreter. [checked]
- **PEP 654: Exception groups and `except*`** — Raise and handle multiple unrelated exceptions simultaneously. New `ExceptionGroup` and `BaseExceptionGroup` types with `except*` syntax for matching subgroups. [checked]
- **PEP 657: Fine-grained error locations in tracebacks** — Tracebacks point to the exact expression that caused the error, not just the line. `codeobject.co_positions()` API exposes the position data. [checked]
- **PEP 678: Exceptions with notes** — `BaseException.add_note()` enriches exceptions with context info, shown in tracebacks. [checked]
- **PEP 680: tomllib** — Standard library TOML parser. [checked]

### Source 3: Python 3.10 What's New
**URL:** https://docs.python.org/3.13/whatsnew/3.10.html

- **Structural pattern match** — `match/case` statements. [checked]
- **`X | Y` unions** — Type hints use builtin generics: `list[int]`, `X | Y` for unions. [checked]
- **PEP 626: Precise line numbers in tracebacks** — Better SyntaxErrors. [checked]
- **Improved error messages** — `did_you_mean` for function arguments and variables. [checked]

### Source 4: Python 3.13 What's New
**URL:** https://docs.python.org/3.13/whatsnew/3.13.html

- **PEP 703: free-threaded CPython** — Experimental GIL-disabled mode; executable `python3.13t`, extensions opt in via `Py_mod_gil`, `PYTHON_GIL=0` enables at runtime. [checked]
- **PEP 744: experimental JIT compiler** — hot Tier 1 bytecode → Tier 2 IR "micro-ops" → optimization passes → copy-and-patch machine code; build with `--enable-experimental-jit`, enable at runtime with `PYTHON_JIT=1`. [checked]
- **PEP 667: defined mutation semantics for `locals()`** — optimized scopes return snapshots; `exec()`/`eval()` changes only visible with explicit namespace; debuggers use `FrameType.f_locals` write-through proxy. [checked]
- **Type-parameter defaults (PEP 696)** — `TypeVar`, `ParamSpec`, `TypeVarTuple` defaults. **`typing.TypeIs` (PEP 702)** — alternative to `TypeGuard`. **`typing.ReadOnly` (PEP 705)** — read-only TypedDict items. [checked]
- **`copy.replace()`** — modify immutable objects (namedtuples, dataclasses, `date`/`datetime`, classes with `__replace__`). [checked]
- **Color in tracebacks and REPL** — `PYTHON_COLORS`/`NO_COLOR`/`FORCE_COLOR` control. [checked]
- **`dbm.sqlite3`** — new default `dbm` backend. **`__static_attributes__`** — tracks `self.X` attributes (class specialization). **`__firstlineno__`** — first line of class definition. [checked]
- **Removals** — 19 PEP 594 dead batteries (`aifc`, `audioop`, `cgi`, `cgitb`, `chunk`, `crypt`, `imghdr`, `mailcap`, `msilib`, `nis`, `nntplib`, `ossaudiodev`, `pipes`, `sndhdr`, `spwd`, `sunau`, `telnetlib`, `uu`, `xdrlib`), 2to3, `locale.resetlocale()`. [checked]

---

## The pattern

Every release cycles the same thing: **speed** (C faster, faster startup) + **syntax** (new language features) + **dedup** (removing old API). The 2026-2027 era is defined by:
1. **3.10** — `match/case`, union types, precise tracebacks
2. **3.11** — F-strings, exception groups, 10-60% speedup, `tomllib`
3. **3.12** — Type parameters, f-strings formalized, per-interpreter GIL, comprehensions inlined, comprehension `str` deleted
4. **3.13** — Free-threading (`python3.13t`), JIT, `copy.replace()`

## What is still missing

- Which of these actually matter for interviews (vs. which are just features)
- The "why" behind PEP 709 comprehension inlining (traceback semantics)
- Real-world migration stories from 3.10 to 3.12+
- Performance comparisons (speedups realized in practice vs. claimed)

## Next targets

- Interview threads on which Python features matter most
- Performance benchmarks for PEP 709 comprehension inlining
- Real-world migration stories from 3.10 to 3.12+

---

<!-- Continue appending research findings as we go -->
