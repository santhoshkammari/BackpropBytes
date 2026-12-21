# Report — Python Inclusion: "When the Framework Says So"

**Status:** done

## Summary

Research covered 12 areas across 25 sources (documented notes in `notes/`). The central question: when is class inheritance justified, and why do frameworks require it?

## Key Findings

### 1. Frameworks require inheritance because their machinery needs the type
- Django's `ModelBase` metaclass registers a class as a model only if it subclasses `models.Model`. Its app registry scans `__subclasses__()` and `__mro__`.
- `unittest.TestCase` — the runner finds classes via `dir()` and calls methods starting with `test`. Without subclassing, there is nothing to discover and no `run()` protocol to drive.

<figure class="dg">
<svg viewBox="0 0 440 380" role="img" aria-label="The unittest loader runs dir on the module, keeps only classes that subclass TestCase, then runs dir on each class and runs only the methods whose names start with test."><title>The unittest loader runs dir on the module, keeps only classes that subclass TestCase, then runs dir on each class and runs only the methods whose names start with test.</title><desc>The loader keeps only TestCase subclasses, then runs only the methods whose names start with "test".</desc>
<defs><marker id="d024a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d024b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">How unittest finds tests</text>
<rect class="bx" x="20" y="36" width="260" height="34" rx="5"/><text x="150" y="58" text-anchor="middle">module: test_cart.py</text>
<path class="ln" d="M150,70 V90" marker-end="url(#d024a)"/>
<rect class="bx" x="20" y="92" width="260" height="34" rx="5"/><text x="150" y="114" text-anchor="middle">dir(module) → each name</text>
<path class="ln" d="M150,126 V146" marker-end="url(#d024a)"/>
<rect class="bxa" x="20" y="148" width="260" height="34" rx="5"/><text x="150" y="170" text-anchor="middle">subclass of TestCase?</text>
<path class="ln" d="M280,165 H318" marker-end="url(#d024a)"/><text class="s m" x="290" y="158">no</text>
<rect class="bxw" x="320" y="148" width="110" height="34" rx="5"/><text x="375" y="170" text-anchor="middle">skip it</text>
<text class="s m" x="375" y="200" text-anchor="middle">class Helper</text>
<path class="la" d="M150,182 V210" marker-end="url(#d024b)"/><text class="s ac" x="158" y="201">yes: TestCart</text>
<rect class="bxa" x="20" y="212" width="260" height="34" rx="5"/><text x="150" y="234" text-anchor="middle">dir(class) → each name</text>
<path class="ln" d="M70,246 V268" marker-end="url(#d024a)"/>
<path class="ln" d="M180,246 V268" marker-end="url(#d024a)"/>
<path class="ln" d="M270,246 L286,268" marker-end="url(#d024a)"/>
<rect class="bxo" x="20" y="270" width="100" height="30" rx="5"/><text class="s mono" x="70" y="290" text-anchor="middle">test_add</text>
<rect class="bxo" x="130" y="270" width="100" height="30" rx="5"/><text class="s mono" x="180" y="290" text-anchor="middle">test_total</text>
<rect class="bxw" x="240" y="270" width="100" height="30" rx="5"/><text class="s mono" x="290" y="290" text-anchor="middle">helper</text>
<text class="s m" x="350" y="282">starts with</text><text class="s m" x="350" y="298">"test"?</text>
<text class="s wa" x="290" y="320" text-anchor="middle">not run</text>
<path class="la" d="M70,300 V328" marker-end="url(#d024b)"/>
<path class="la" d="M180,300 V328" marker-end="url(#d024b)"/>
<rect class="bxo" x="20" y="330" width="230" height="32" rx="5"/><text class="s mono" x="135" y="351" text-anchor="middle">TestCart('test_add').run()</text>
</svg>
<figcaption>The loader keeps only TestCase subclasses, then runs only the methods whose names start with "test".</figcaption>
</figure>

- Django CBV mixins (`LoginRequiredMixin`, `PermissionRequiredMixin`) combine via multiple inheritance. Each mixin calls `super().dispatch()` so the whole chain runs.
- pytest's fixture override and conftest hierarchy glitch (the fixture name overrides a function from a parent scope) works because pytest looks up fixtures through its own collection tree, which mirrors class-inheritance scope.

### 2. Cooperative inheritance and the MRO are the safety mechanism
- The MRO (C3 linearization) guarantees each class in a diamond hierarchy runs only once, preserving local precedence ordering and monotonicity (Python HOWTO).
- `super()` is **not** "call my parent" — it is "call the next method in the MRO." This is the famous confusion (Hettinger, fuhm.net). Raymond Hettinger's `LoggingOD` example shows no source change needed to alter which class gets called by `super()`.

<figure class="dg">
<svg viewBox="0 0 500 540" role="img" aria-label="MyView inherits from LoginRequiredMixin, PermissionRequiredMixin and View; both mixins inherit AccessMixin. The MRO is MyView, LoginRequiredMixin, PermissionRequiredMixin, AccessMixin, View, object, and each super().dispatch() call goes to the next class in that list."><title>MyView inherits from LoginRequiredMixin, PermissionRequiredMixin and View; both mixins inherit AccessMixin. The MRO is MyView, LoginRequiredMixin, PermissionRequiredMixin, AccessMixin, View, object, and each super().dispatch() call goes to the next class in that list.</title><desc>super() in LoginRequiredMixin goes to PermissionRequiredMixin, the next class in MyView's MRO, not to its own parent AccessMixin.</desc>
<defs><marker id="d024c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d024d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="10" y="20">class MyView(LoginRequiredMixin,</text>
<text class="s mono" x="104" y="36">PermissionRequiredMixin, View)</text>
<rect class="bx" x="100" y="52" width="120" height="30" rx="5"/><text class="s" x="160" y="72" text-anchor="middle">AccessMixin</text>
<rect class="bx" x="330" y="52" width="100" height="30" rx="5"/><text class="s" x="380" y="72" text-anchor="middle">View</text>
<rect class="bx" x="10" y="116" width="150" height="30" rx="5"/><text class="s" x="85" y="136" text-anchor="middle">LoginRequiredMixin</text>
<rect class="bx" x="180" y="116" width="180" height="30" rx="5"/><text class="s" x="270" y="136" text-anchor="middle">PermissionRequiredMixin</text>
<rect class="bxa" x="190" y="182" width="100" height="30" rx="5"/><text class="s" x="240" y="202" text-anchor="middle">MyView</text>
<path class="ln" d="M100,116 L142,85" marker-end="url(#d024c)"/>
<path class="ln" d="M240,116 L182,85" marker-end="url(#d024c)"/>
<path class="ln" d="M210,182 L120,149" marker-end="url(#d024c)"/>
<path class="ln" d="M250,182 V149" marker-end="url(#d024c)"/>
<path class="ln" d="M290,197 H380 V85" marker-end="url(#d024c)"/>
<text class="s m" x="300" y="226">arrow = "inherits from"</text>
<line class="gr" x1="10" y1="240" x2="490" y2="240"/>
<text class="h" x="20" y="264">MRO: the order super() follows</text>
<rect class="bx" x="20" y="278" width="200" height="28" rx="5"/><text class="s" x="120" y="297" text-anchor="middle">MyView</text>
<rect class="bxa" x="20" y="326" width="200" height="28" rx="5"/><text class="s" x="120" y="345" text-anchor="middle">LoginRequiredMixin</text>
<rect class="bxa" x="20" y="374" width="200" height="28" rx="5"/><text class="s" x="120" y="393" text-anchor="middle">PermissionRequiredMixin</text>
<rect class="bx" x="20" y="422" width="200" height="28" rx="5"/><text class="s" x="120" y="441" text-anchor="middle">AccessMixin</text>
<rect class="bxo" x="20" y="470" width="200" height="28" rx="5"/><text class="s" x="120" y="489" text-anchor="middle">View</text>
<rect class="bx" x="20" y="512" width="200" height="22" rx="5"/><text class="s m" x="120" y="527" text-anchor="middle">object</text>
<path class="la" d="M120,306 V324" marker-end="url(#d024d)"/>
<path class="la" d="M120,354 V372" marker-end="url(#d024d)"/>
<path class="la" d="M120,402 V420" marker-end="url(#d024d)"/>
<path class="la" d="M120,450 V468" marker-end="url(#d024d)"/>
<path class="ln" d="M120,498 V510" marker-end="url(#d024c)"/>
<text class="s m" x="236" y="297">no dispatch of its own</text>
<text class="s ac" x="236" y="345">check login, super().dispatch()</text>
<text class="s ac" x="236" y="393">check perms, super().dispatch()</text>
<text class="s m" x="236" y="441">no dispatch here: skip</text>
<text class="s ok" x="236" y="489">real dispatch → get() / post()</text>
<text class="s m" x="236" y="527">end of the chain</text>
</svg>
<figcaption>super() in LoginRequiredMixin goes to PermissionRequiredMixin, the next class in MyView's MRO, not to its own parent AccessMixin.</figcaption>
</figure>

- Every class in a cooperative chain must call `super()`, and the arguments must match (Hettinger; "super considered harmful"). If one class forgets, the rest of the chain silently skips.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Class X with MRO X, A, B, C. Left: every __init__ calls super() and all four run. Right: A forgets super(), so B and C never run and no error is raised."><title>Class X with MRO X, A, B, C. Left: every __init__ calls super() and all four run. Right: A forgets super(), so B and C never run and no error is raised.</title><desc>One missing super() call silently cuts the chain: every class after it in the MRO never runs.</desc>
<defs><marker id="d024e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ok" x="20" y="24">every class calls super()</text>
<rect class="bxo" x="20" y="40" width="160" height="30" rx="5"/><text class="mono" x="100" y="60" text-anchor="middle">X.__init__</text>
<rect class="bxo" x="20" y="90" width="160" height="30" rx="5"/><text class="mono" x="100" y="110" text-anchor="middle">A.__init__</text>
<rect class="bxo" x="20" y="140" width="160" height="30" rx="5"/><text class="mono" x="100" y="160" text-anchor="middle">B.__init__</text>
<rect class="bxo" x="20" y="190" width="160" height="30" rx="5"/><text class="mono" x="100" y="210" text-anchor="middle">C.__init__</text>
<path class="la" d="M100,70 V88" marker-end="url(#d024e)"/><text class="s m" x="114" y="84">super()</text>
<path class="la" d="M100,120 V138" marker-end="url(#d024e)"/><text class="s m" x="114" y="134">super()</text>
<path class="la" d="M100,170 V188" marker-end="url(#d024e)"/><text class="s m" x="114" y="184">super()</text>
<text class="s ok" x="188" y="60">ran</text><text class="s ok" x="188" y="110">ran</text><text class="s ok" x="188" y="160">ran</text><text class="s ok" x="188" y="210">ran</text>
<line class="gr" x1="240" y1="10" x2="240" y2="228"/>
<text class="s wa" x="260" y="24">A forgets super()</text>
<rect class="bxo" x="260" y="40" width="160" height="30" rx="5"/><text class="mono" x="340" y="60" text-anchor="middle">X.__init__</text>
<rect class="bxw" x="260" y="90" width="160" height="30" rx="5"/><text class="mono" x="340" y="110" text-anchor="middle">A.__init__</text>
<rect class="bx dash" x="260" y="140" width="160" height="30" rx="5"/><text class="mono m" x="340" y="160" text-anchor="middle">B.__init__</text>
<rect class="bx dash" x="260" y="190" width="160" height="30" rx="5"/><text class="mono m" x="340" y="210" text-anchor="middle">C.__init__</text>
<path class="la" d="M340,70 V88" marker-end="url(#d024e)"/><text class="s m" x="354" y="84">super()</text>
<text class="s wa" x="348" y="134">chain stops</text>
<text class="s ok" x="428" y="60">ran</text><text class="s ok" x="428" y="110">ran</text><text class="s wa" x="428" y="160">skip</text><text class="s wa" x="428" y="210">skip</text>
<text class="s m" x="20" y="250">MRO of class X(A, B, C): X → A → B → C → object</text>
</svg>
<figcaption>One missing super() call silently cuts the chain: every class after it in the MRO never runs.</figcaption>
</figure>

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
