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

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Before 3.12, a list comprehension inside f made a hidden listcomp function and called it, so the loop ran in a second frame. With PEP 709 in 3.12 the loop runs inline in f's own frame: no extra function object, no extra frame in tracebacks, up to 2 times faster."><title>Before 3.12, a list comprehension inside f made a hidden listcomp function and called it, so the loop ran in a second frame. With PEP 709 in 3.12 the loop runs inline in f's own frame: no extra function object, no extra frame in tracebacks, up to 2 times faster.</title><desc>PEP 709 removes the hidden function and its frame: the comprehension loop now runs inside the caller's frame.</desc>
<defs><marker id="d003a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="20">def f(data): return [x*2 for x in data]</text>
<text class="h" x="20" y="50">Before 3.12</text>
<rect class="bx" x="20" y="60" width="200" height="50" rx="5"/>
<text class="s" x="120" y="80" text-anchor="middle">frame: f()</text>
<text class="s wa" x="120" y="99" text-anchor="middle">make &lt;listcomp&gt; func</text>
<path class="lw" d="M120,110 V138" marker-end="url(#d003a)"/>
<text class="s wa" x="128" y="128">call</text>
<rect class="bxw" x="20" y="140" width="200" height="50" rx="5"/>
<text class="s" x="120" y="160" text-anchor="middle">frame: &lt;listcomp&gt;</text>
<text class="s" x="120" y="179" text-anchor="middle">loop runs here</text>
<text class="s wa" x="20" y="214">2 frames, 1 extra call</text>
<line class="gr" x1="240" y1="36" x2="240" y2="250"/>
<text class="h" x="260" y="50">3.12, PEP 709</text>
<rect class="bxo" x="260" y="60" width="200" height="130" rx="5"/>
<text class="s" x="360" y="80" text-anchor="middle">frame: f()</text>
<rect class="bxa dash" x="274" y="100" width="172" height="74" rx="4"/>
<text class="s" x="360" y="130" text-anchor="middle">comprehension</text>
<text class="s" x="360" y="149" text-anchor="middle">loop, inline</text>
<text class="s ok" x="260" y="214">1 frame, no call</text>
<text class="s ok" x="260" y="234">up to 2x faster</text>
<text class="s m" x="20" y="234">traceback: extra frame</text>
</svg>
<figcaption>PEP 709 removes the hidden function and its frame: the comprehension loop now runs inside the caller's frame.</figcaption>
</figure>

### Source 2: Python 3.11 What's New
**URL:** https://docs.python.org/3.12/whatsnew/3.11.html

- **Speedup: 10-60% faster than 3.10** — The Faster CPython project. Frozen imports / static code objects (10-15% faster startup). Cheaper lazy frames, inlined Python function calls, PEP 659 specializing adaptive interpreter. [checked]
- **PEP 654: Exception groups and `except*`** — Raise and handle multiple unrelated exceptions simultaneously. New `ExceptionGroup` and `BaseExceptionGroup` types with `except*` syntax for matching subgroups. [checked]
- **PEP 657: Fine-grained error locations in tracebacks** — Tracebacks point to the exact expression that caused the error, not just the line. `codeobject.co_positions()` API exposes the position data. [checked]
- **PEP 678: Exceptions with notes** — `BaseException.add_note()` enriches exceptions with context info, shown in tracebacks. [checked]
- **PEP 680: tomllib** — Standard library TOML parser. [checked]

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="An ExceptionGroup named errors holds ValueError a, ValueError b and TypeError c. except* ValueError receives a subgroup with both ValueErrors. except* TypeError receives a subgroup with TypeError c. Both handlers run."><title>An ExceptionGroup named errors holds ValueError a, ValueError b and TypeError c. except* ValueError receives a subgroup with both ValueErrors. except* TypeError receives a subgroup with TypeError c. Both handlers run.</title><desc>except* splits one exception group by type and hands each handler only the matching part.</desc>
<defs><marker id="d003b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="20">raise ExceptionGroup('errors', [...])</text>
<rect class="bxw" x="20" y="32" width="440" height="72" rx="5"/>
<text class="s" x="32" y="50">ExceptionGroup 'errors'</text>
<rect class="bx" x="34" y="62" width="126" height="28" rx="4"/><text class="s mono" x="97" y="81" text-anchor="middle">ValueError('a')</text>
<rect class="bx" x="177" y="62" width="126" height="28" rx="4"/><text class="s mono" x="240" y="81" text-anchor="middle">ValueError('b')</text>
<rect class="bx" x="320" y="62" width="126" height="28" rx="4"/><text class="s mono" x="383" y="81" text-anchor="middle">TypeError('c')</text>
<path class="la" d="M97,90 L120,148" marker-end="url(#d003b)"/>
<path class="la" d="M240,90 L170,148" marker-end="url(#d003b)"/>
<path class="la" d="M383,90 L375,148" marker-end="url(#d003b)"/>
<rect class="bxa" x="20" y="150" width="250" height="70" rx="5"/>
<text class="s mono" x="32" y="170">except* ValueError</text>
<text class="s m" x="32" y="189">gets a subgroup:</text>
<text class="s mono" x="32" y="208">ValueError('a'), ValueError('b')</text>
<rect class="bxa" x="290" y="150" width="170" height="70" rx="5"/>
<text class="s mono" x="302" y="170">except* TypeError</text>
<text class="s m" x="302" y="189">gets a subgroup:</text>
<text class="s mono" x="302" y="208">TypeError('c')</text>
<text class="s ok" x="20" y="250">Both handlers run, each on its own part.</text>
<text class="s m" x="20" y="270">A plain except runs one handler only.</text>
</svg>
<figcaption>except* splits one exception group by type and hands each handler only the matching part.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="Three timelines. With one GIL, threads T1 and T2 take turns: only one runs at a time. With PEP 684 in 3.12, two sub-interpreters each have their own GIL and run at the same time on two cores. With the experimental free-threaded 3.13t build there is no GIL, so two threads of one interpreter run at the same time."><title>Three timelines. With one GIL, threads T1 and T2 take turns: only one runs at a time. With PEP 684 in 3.12, two sub-interpreters each have their own GIL and run at the same time on two cores. With the experimental free-threaded 3.13t build there is no GIL, so two threads of one interpreter run at the same time.</title><desc>With one GIL threads take turns; a GIL per interpreter or no GIL at all lets work run on several cores at once.</desc>
<text class="h" x="20" y="22">One GIL: one thread at a time</text>
<text class="s m" x="20" y="45">T1</text>
<rect class="bxa" x="96" y="32" width="60" height="18" rx="2"/>
<rect class="bxa" x="216" y="32" width="60" height="18" rx="2"/>
<rect class="bxa" x="336" y="32" width="60" height="18" rx="2"/>
<text class="s m" x="20" y="69">T2</text>
<rect class="bxw" x="156" y="56" width="60" height="18" rx="2"/>
<rect class="bxw" x="276" y="56" width="60" height="18" rx="2"/>
<rect class="bxw" x="396" y="56" width="60" height="18" rx="2"/>
<text class="s wa" x="96" y="94">other thread waits for the GIL</text>
<text class="h" x="20" y="124">3.12 PEP 684: GIL per interpreter</text>
<text class="s m" x="20" y="147">interp A</text>
<rect class="bxo" x="96" y="134" width="360" height="18" rx="2"/>
<text class="s m" x="20" y="171">interp B</text>
<rect class="bxo" x="96" y="158" width="360" height="18" rx="2"/>
<text class="s m" x="96" y="196">both run on 2 cores (C API only in 3.12)</text>
<text class="h" x="20" y="226">3.13t PEP 703: no GIL (experimental)</text>
<text class="s m" x="20" y="249">T1</text>
<rect class="bxo" x="96" y="236" width="360" height="18" rx="2"/>
<text class="s m" x="20" y="273">T2</text>
<rect class="bxo" x="96" y="260" width="360" height="18" rx="2"/>
<text class="s m" x="96" y="298">one interpreter, threads run together</text>
</svg>
<figcaption>With one GIL threads take turns; a GIL per interpreter or no GIL at all lets work run on several cores at once.</figcaption>
</figure>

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
