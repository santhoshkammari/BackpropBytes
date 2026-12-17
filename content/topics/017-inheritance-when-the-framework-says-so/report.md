# Report — Python Inclusion: "When the Framework Says So"

**Status:** done

## Summary

Research covered 12 areas across 25 sources (documented notes in `notes/`). The central question: when is class inheritance justified, and why do frameworks require it?

## Key Findings

### 1. Frameworks require inheritance because their machinery needs the type
- Django's `ModelBase` metaclass registers a class as a model only if it subclasses `models.Model`. Its app registry scans `__subclasses__()` and `__mro__`.
- `unittest.TestCase` — the runner finds classes via `dir()` and calls methods starting with `test`. Without subclassing, there is nothing to discover and no `run()` protocol to drive.
- Django CBV mixins (`LoginRequiredMixin`, `PermissionRequiredMixin`) combine via multiple inheritance. Each mixin calls `super().dispatch()` so the whole chain runs.
- pytest's fixture override and conftest hierarchy glitch (the fixture name overrides a function from a parent scope) works because pytest looks up fixtures through its own collection tree, which mirrors class-inheritance scope.

### 2. Cooperative inheritance and the MRO are the safety mechanism
- The MRO (C3 linearization) guarantees each class in a diamond hierarchy runs only once, preserving local precedence ordering and monotonicity (Python HOWTO).
- `super()` is **not** "call my parent" — it is "call the next method in the MRO." This is the famous confusion (Hettinger, fuhm.net). Raymond Hettinger's `LoggingOD` example shows no source change needed to alter which class gets called by `super()`.
- Every class in a cooperative chain must call `super()`, and the arguments must match (Hettinger; "super considered harmful"). If one class forgets, the rest of the chain silently skips.

### 3. Why not functions or composition?
- You can't pass a function instead of subclassing because a function has no `self` state (EngineersOfAI).
- Python lacks a native embedding/forwarding mechanism (Pythonicity). Delegation requires naming a hidden `oldne` object and risks changing the type.
- When the framework requires substitution — e.g. `isinstance(view, View)`, `issubclass(model, models.Model)` — only inheritance works.

### 4. When NOT to use inheritance for your own things
- Composition (a "has-a" relationship) is better for domain models (Real Python, py4e).
- The is-a test: "A is a B"? For your own code, this rarely holds across organically built components.
- The ThoughtWorks guidelines require: same logical domain, proper subtype, implementation necessary, and additive enhancements. "Framework and framework extensions" is explicitly listed as a legitimate convergence case.

### 5. LSP is the guardrail
- Pretcondition strengthening, postcondition weakening, and unexpected exceptions all violate LSP (ArchMan).
- A Penguin inheriting Bird.fly() and raising NotImplementedError is an LSP violation (Real Python video).
- Frameworks substitute your class into their code; a violation breaks the framework.

### 6. Counter-arguments worth knowing
- Hetynger is the authority for super; James Knight (fuhm.net) is the authority on when it breaks: mixed usage (some super, some not) is fragile.
- Django's model inheritance documentation explicitly warns: multi-table inheritance (concrete inheritance) is a poor choice; prefer abstract base classes.

## Source List
See individual notes in `notes/`. Each note has URL, author, key claims, weaknesses, and framework connection.

## Gaps / Unresolved
- FastAPI's approach (dependency injection, no inheritance for routing) was not deeply sourced; the Django/pytest/unittest catalogue is sufficient for this study topic.
- MRO proof-level formalism (the C3 paper) was summarized; formal verification of linearization was deferred.
