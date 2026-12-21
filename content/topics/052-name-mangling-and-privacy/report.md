# 052 — Name mangling and privacy

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Name mangling is not privacy — it is mechanism. `__foo` in class `C` is textually replaced by `_C__foo` at compile time. The purpose: subclass dispatch. When a subclass overrides a method with the same `__` name, the names don't collide. Real access control does not exist in Python: `C._C__foo` is still reachable.

---

## Deep reads

### Source 1: Python official tutorial — mangling rule, the subclass example
**URL:** https://docs.python.org/3/tutorial/classes.html

- "Private instance variables that cannot be accessed except from inside an object don't exist in Python."
- **Convention:** "a name prefixed with an underscore (e.g. `_spam`) should be treated as a non-public part of the API."
- **Mangling rule:** "Any identifier of the form `__spam` (at least two leading underscores, at most one trailing underscore) is textually replaced with `_classname__spam`, where `classname` is the current class name with leading underscore(s) stripped."
- "This mangling is done without regard to the syntactic position of the identifier, as long as it occurs within the definition of a class."
- **Purpose — the subclass example:** `Mapping.__update` is replaced with `_Mapping__update` inside `Mapping`; `MappingSubclass.__update` becomes `_MappingSubclass__update`. The two never collide. "The above example would work even if `MappingSubclass` were to introduce a `__update` identifier."

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="Mapping.__init__ runs on a MappingSubclass instance. With the private name, self.__update(it) is compiled as self._Mapping__update(it), which still finds Mapping's own update. With a plain name, self.update(it) would find MappingSubclass.update, which needs keys and values, and fail with a TypeError."><title>Mapping.__init__ runs on a MappingSubclass instance. With the private name, self.__update(it) is compiled as self._Mapping__update(it), which still finds Mapping's own update. With a plain name, self.update(it) would find MappingSubclass.update, which needs keys and values, and fail with a TypeError.</title><desc>The mangled name is tied to the class that wrote it, so Mapping keeps calling its own update even when a subclass overrides update.</desc>
<defs><marker id="d076a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d076b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="100" y="16" width="280" height="38" rx="6"/>
<text class="mono" x="240" y="40" text-anchor="middle">Mapping.__init__(self, it)</text>
<text class="s m" x="240" y="74" text-anchor="middle">self is a MappingSubclass object</text>
<text class="s ac" x="125" y="104" text-anchor="middle">with __update</text>
<text class="s m" x="355" y="104" text-anchor="middle">plain name (what if)</text>
<rect class="bxa" x="20" y="114" width="210" height="38" rx="6"/>
<text class="mono" x="125" y="138" text-anchor="middle">self.__update(it)</text>
<path class="la" d="M125,152 V178" marker-end="url(#d076a)"/>
<rect class="bxa" x="20" y="180" width="210" height="44" rx="6"/>
<text class="s m" x="125" y="196" text-anchor="middle">compiled as</text>
<text class="s mono ac" x="125" y="214" text-anchor="middle">self._Mapping__update</text>
<path class="la" d="M125,224 V250" marker-end="url(#d076a)"/>
<rect class="bxo" x="20" y="252" width="210" height="38" rx="6"/>
<text class="mono ok" x="125" y="276" text-anchor="middle">Mapping.update</text>
<rect class="bx dash" x="250" y="114" width="210" height="38" rx="6"/>
<text class="mono" x="355" y="138" text-anchor="middle">self.update(it)</text>
<path class="lw" d="M355,152 V178" marker-end="url(#d076b)"/>
<rect class="bx dash" x="250" y="180" width="210" height="44" rx="6"/>
<text class="s m" x="355" y="196" text-anchor="middle">finds the override</text>
<text class="s mono" x="355" y="214" text-anchor="middle">MappingSubclass.update</text>
<path class="lw" d="M355,224 V250" marker-end="url(#d076b)"/>
<rect class="bxw" x="250" y="252" width="210" height="38" rx="6"/>
<text class="s wa" x="355" y="268" text-anchor="middle">wants (keys, values)</text>
<text class="s wa" x="355" y="284" text-anchor="middle">→ TypeError</text>
</svg>
<figcaption>The mangled name is tied to the class that wrote it, so Mapping keeps calling its own update even when a subclass overrides update.</figcaption>
</figure>

- **Limits:** "Note that the mangling rules are designed mostly to avoid accidents; it still is possible to access or modify a variable that is considered private. This can even be useful in special circumstances, such as in the debugger."
- `exec()`/`eval` and `get/attr`/`delattr` do not consider the classname.

### Source 2: Python official reference — the formal transformation rule
**URL:** https://docs.python.org/3/reference/expressions.html

- "When an identifier that textually occurs in a class definition begins with two or more underscore characters and does not end in two or more underscores, it is considered a private name of that class."
- "Private names are transformed to a longer form before code is generated for them." Truncation may happen for names > 255 characters.
- "The class name, with leading underscores removed and a single leading underscore inserted, is inserted in front of the identifier." E.g. `__spam` in class `Foo` → `_Foo__spam`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The name __spam inside class Foo becomes three parts joined: one underscore, the class name Foo, then __spam, giving _Foo__spam. Table: __spam in Foo gives _Foo__spam; __spam_ in Foo gives _Foo__spam_; __spam in _Foo gives _Foo__spam because leading underscores of the class name are removed; __init__ in Foo stays __init__ because it ends in two underscores."><title>The name __spam inside class Foo becomes three parts joined: one underscore, the class name Foo, then __spam, giving _Foo__spam. Table: __spam in Foo gives _Foo__spam; __spam_ in Foo gives _Foo__spam_; __spam in _Foo gives _Foo__spam because leading underscores of the class name are removed; __init__ in Foo stays __init__ because it ends in two underscores.</title><desc>Mangling only glues one underscore and the bare class name in front; names that end in two underscores are left alone.</desc>
<text class="h" x="20" y="22">__spam inside class Foo</text>
<rect class="bxa" x="80" y="40" width="44" height="36" rx="4"/><text class="mono ac" x="102" y="63" text-anchor="middle">_</text>
<rect class="bxo" x="130" y="40" width="64" height="36" rx="4"/><text class="mono ok" x="162" y="63" text-anchor="middle">Foo</text>
<rect class="bx" x="200" y="40" width="84" height="36" rx="4"/><text class="mono" x="242" y="63" text-anchor="middle">__spam</text>
<text class="l" x="300" y="64">=</text>
<text class="mono" x="324" y="64">_Foo__spam</text>
<text class="s ac" x="102" y="96" text-anchor="middle">one _</text>
<text class="s ok" x="162" y="96" text-anchor="middle">class</text>
<text class="s m" x="242" y="96" text-anchor="middle">name</text>
<line class="gr" x1="20" y1="114" x2="460" y2="114"/>
<text class="s m" x="20" y="138">name</text><text class="s m" x="150" y="138">in class</text><text class="s m" x="270" y="138">becomes</text>
<line class="gr" x1="20" y1="148" x2="460" y2="148"/>
<text class="s mono" x="20" y="172">__spam</text><text class="s mono" x="150" y="172">Foo</text><text class="s mono ok" x="270" y="172">_Foo__spam</text>
<text class="s mono" x="20" y="200">__spam_</text><text class="s mono" x="150" y="200">Foo</text><text class="s mono ok" x="270" y="200">_Foo__spam_</text>
<text class="s mono" x="20" y="228">__spam</text><text class="s mono" x="150" y="228">_Foo</text><text class="s mono ok" x="270" y="228">_Foo__spam</text>
<text class="s mono" x="20" y="256">__init__</text><text class="s mono" x="150" y="256">Foo</text><text class="s mono wa" x="270" y="256">__init__</text>
<text class="s m" x="20" y="286">last row: ends in __, so not private</text>
</svg>
<figcaption>Mangling only glues one underscore and the bare class name in front; names that end in two underscores are left alone.</figcaption>
</figure>

- Only variable/attribute names are mangled. Nested function/class `__name__` attributes, `import __spam`, and `from spam import __f` are NOT mangled.

### Source 3: Stack Overflow — the practical philosophy
**URL:** https://stackoverflow.com/questions/1301346/what-is-the-meaning-of-single-and-double-underscore-before-an-object-name

- **Single underscore:** "weak 'internal use' indicator. E.g. from M import * does not import objects whose name starts with an underscore. Privacy is not enforced in any way."
- **Double underscore (name mangling):** "without having to worry about instance variables defined by derived classes."
- "There is no access control in Python. You can access all attributes of a class, and that includes mangled names (as `_class__variable`)."
- David Goodger: "But try to avoid the `__private` form. I never use it. Trust me. If you use it, you WILL regret it later." Python: "we're all consenting adults here."
- Example: `mc.__superprivate` → AttributeError; `mc._MyClass__superprivate` → 'Hello'.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="The instance mc stores its attribute in mc.__dict__ under the key _MyClass__superprivate with value 'Hello'. From outside, mc.__superprivate finds no such key and raises AttributeError. mc._MyClass__superprivate matches the stored key and returns 'Hello'."><title>The instance mc stores its attribute in mc.__dict__ under the key _MyClass__superprivate with value 'Hello'. From outside, mc.__superprivate finds no such key and raises AttributeError. mc._MyClass__superprivate matches the stored key and returns 'Hello'.</title><desc>Only the stored key exists, so the short name fails from outside while the long mangled name still works: no real privacy.</desc>
<defs><marker id="d076c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d076d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="20" y="30" width="200" height="38" rx="6"/>
<text class="s mono" x="120" y="54" text-anchor="middle">mc.__superprivate</text>
<rect class="bxo" x="20" y="100" width="200" height="38" rx="6"/>
<text class="s mono" x="120" y="124" text-anchor="middle">mc._MyClass__superprivate</text>
<rect class="bx" x="270" y="30" width="190" height="126" rx="6"/>
<text class="mono" x="365" y="54" text-anchor="middle">mc.__dict__</text>
<line class="gr" x1="270" y1="66" x2="460" y2="66"/><text class="s m" x="282" y="90">one key only:</text>
<text class="s mono" x="282" y="116">_MyClass__superprivate</text>
<text class="s mono ok" x="282" y="138">→ 'Hello'</text>
<path class="lw" d="M220,49 H244" marker-end="url(#d076c)"/>
<text class="wa" x="250" y="54">✗</text>
<text class="s wa" x="20" y="86">no key → AttributeError</text>
<path class="lo" d="M220,119 H268" marker-end="url(#d076d)"/>
<line class="gr" x1="20" y1="176" x2="460" y2="176"/>
<text class="s m" x="20" y="200">inside the class you write __superprivate;</text>
<text class="s m" x="20" y="220">it is stored under the long name</text>
</svg>
<figcaption>Only the stored key exists, so the short name fails from outside while the long mangled name still works: no real privacy.</figcaption>
</figure>

## The single fact

Name mangling is textual and compile-time: `__foo` → `_C__foo` inside a class definition. Its purpose is avoiding name clashes between a class and its subclasses, and Python has no real access control — `C._C__foo` is always reachable. `_` is the convention; `__` is the mechanism.

## Source list

1. `python-tutorial-mangling.md` — mangling rule, the `Mapping`/`MappingSubclass` example, debugger caveat
2. `python-reference-mangling.md` — the formal transformation rule, which identifiers are mangled
3. `stackoverflow-double-underscore.md` — `__` is not access control, "consenting adults", `_` is the convention
