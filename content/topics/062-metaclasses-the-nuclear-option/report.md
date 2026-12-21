# 062 — Metaclasses — The Nuclear Option

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A metaclass is a class that creates classes, per exactly the same logic that a class creates instances: `type` is the metaclass of every class (`type(Foo)` → `class 'type'`). Because `type` is itself an instance of itself (`type(type)` → `class 'type'`), a metaclass is defined by subclassing `type`, and it modifies class creation through the hooks `__prepare__` (build the namespace), `__new__` (create the class object), `__init__` (initialize it), and `__call__` (control instance creation). The justification is Django's `ModelBase` — a factory that manufactures model classes with fields, `_meta`, and managers — and the warning is that creation-time hooks propagate to subclasses, so a metaclass can do what a class decorator cannot.

---

## Deep reads

### Source 1: Real Python — `type` is the metaclass, custom `Meta` overrides `__new__`
**URL:** https://realpython.com/python-metaclasses/
**Author:** Real Python

- "Everything is an object. Classes are objects as well. As a result, a class must have a type." `type(Foo)` → `<class 'type'>`. "In general, the type of any new-style class is `type`."
- `Foo()` triggers `Foo.__call__()` — `type.__call__()` invokes `__new__()` and `__init__()`.
- Custom metaclass:
  ```python
  class Meta(type):
      def __new__(cls, name, bases, dct):
          x = super().__new__(cls, name, bases, dct)
          x.attr = 100
          return x
  ```
  "Since `type` is a metaclass, that makes `Meta` a metaclass as well."
- `class Foo(metaclass=Meta): pass` → `Foo.attr` → `100`. Any other class with `metaclass=Meta` inherits the behavior.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="foo is an instance of Foo; Foo, with attr 100 set by Meta.__new__, is an instance of Meta; Meta is an instance of type and also a subclass of type; type is an instance of itself."><title>foo is an instance of Foo; Foo, with attr 100 set by Meta.__new__, is an instance of Meta; Meta is an instance of type and also a subclass of type; type is an instance of itself.</title><desc>Follow the solid arrows (instance of) upward: object, class, metaclass, type, and type loops back to itself; the dashed arrow is plain subclassing.</desc>
<defs><marker id="d090aam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d090am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Who made whom</text>
<rect class="bx" x="60" y="38" width="140" height="38" rx="5"/>
<text class="mono" x="130" y="61.2" text-anchor="middle">foo = Foo()</text>
<path class="la" d="M130,76 V110" marker-end="url(#d090aam)"/>
<text class="s ac" x="140" y="98">instance of</text>
<rect class="bx" x="60" y="112" width="140" height="48" rx="5"/>
<text class="mono" x="130" y="132.2" text-anchor="middle">Foo</text>
<text class="s mono ok" x="130" y="148.6" text-anchor="middle">attr = 100</text>
<path class="la" d="M130,160 V194" marker-end="url(#d090aam)"/>
<text class="s ac" x="140" y="182">instance of</text>
<rect class="bxa" x="60" y="196" width="140" height="40" rx="5"/>
<text class="mono" x="130" y="220.2" text-anchor="middle">Meta(type)</text>
<rect class="bxa" x="300" y="196" width="110" height="40" rx="5"/>
<text class="mono" x="355" y="220.2" text-anchor="middle">type</text>
<path class="la" d="M200,206 H298" marker-end="url(#d090aam)"/>
<text class="s ac" x="250" y="198" text-anchor="middle">instance of</text>
<path class="ln dash" d="M200,228 H298" marker-end="url(#d090am)"/>
<text class="s m" x="250" y="250" text-anchor="middle">subclass of</text>
<path class="la" d="M410,206 C462,186 462,256 412,228" marker-end="url(#d090aam)"/>
<text class="s mono ac" x="355" y="280" text-anchor="middle">type(type) is type</text>
<text class="s m" x="20" y="306">a plain class (no metaclass=) is an instance of type</text>
</svg>
<figcaption>Follow the solid arrows (instance of) upward: object, class, metaclass, type, and type loops back to itself; the dashed arrow is plain subclassing.</figcaption>
</figure>

### Source 2: IBM Developer — the four metaclass hooks, camelCase→snake_case
**URL:** https://developer.ibm.com/tutorials/ba-metaprogramming-python/
**Author:** IBM Developer

- "`type` is itself a class, and it is its own type. It's a metaclass. A metaclass instantiates and defines behavior for a class just like a class instantiates and defines behavior for an instance."
- Custom metaclass: subclass `type`, then modify `__init__`, `__new__`, `__prepare__`, `__call__`: "These methods have information like base class, name of the class, attributes, and their values."
- The camelCase→snake_case example: `SnakeCaseMetaclass.__new__` converts attribute names in the class namespace and calls `type(...)` to create the class: `class SomeClass(metaclass=SnakeCaseMetaclass): camelCaseVar = 5` → `SomeClass.camel_case_var` → `5`.
- "You won't often see `__init__` being implemented in a metaclass because it's not that powerful — The class is already constructed before `__init__` is actually called."
- Using metaclasses: "domain restriction of values, implicit conversion of values to custom classes, enforcing different naming conventions and style guidelines, adding new attributes to a class. The main reason ... is to avoid the code repetition throughout the codebase."

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The class body fills a namespace with camelCaseVar: 5. SnakeCaseMetaclass.__new__ renames every key to snake case, giving camel_case_var: 5, then calls type(...) to build SomeClass, so SomeClass.camel_case_var is 5."><title>The class body fills a namespace with camelCaseVar: 5. SnakeCaseMetaclass.__new__ renames every key to snake case, giving camel_case_var: 5, then calls type(...) to build SomeClass, so SomeClass.camel_case_var is 5.</title><desc>The metaclass edits the namespace dict after the body runs and before the class object exists.</desc>
<defs><marker id="d090bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d090bam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="14" width="440" height="48" rx="5"/>
<text class="s mono" x="240" y="33.6" text-anchor="middle">class SomeClass(metaclass=SnakeCaseMetaclass):</text>
<text class="s mono" x="240" y="49.6" text-anchor="middle">    camelCaseVar = 5</text>
<path class="ln" d="M240,62 V88" marker-end="url(#d090bm)"/>
<text class="s m" x="250" y="80">body runs into</text>
<rect class="bx" x="120" y="90" width="240" height="34" rx="5"/>
<text class="mono" x="240" y="111.2" text-anchor="middle">{'camelCaseVar': 5}</text>
<path class="la" d="M240,124 V150" marker-end="url(#d090bam)"/>
<rect class="bxa" x="70" y="152" width="340" height="48" rx="5"/>
<text class="mono" x="240" y="172.2" text-anchor="middle">SnakeCaseMetaclass.__new__</text>
<text class="s ac" x="240" y="188.6" text-anchor="middle">renames every key</text>
<path class="la" d="M240,200 V226" marker-end="url(#d090bam)"/>
<rect class="bx" x="120" y="228" width="240" height="34" rx="5"/>
<text class="mono" x="240" y="249.2" text-anchor="middle">{'camel_case_var': 5}</text>
<path class="la" d="M240,262 V284" marker-end="url(#d090bam)"/>
<text class="s mono m" x="250" y="278">type(...)</text>
<rect class="bxo" x="80" y="286" width="320" height="34" rx="5"/>
<text class="s mono ok" x="240" y="306.6" text-anchor="middle">SomeClass.camel_case_var → 5</text>
</svg>
<figcaption>The metaclass edits the namespace dict after the body runs and before the class object exists.</figcaption>
</figure>

### Source 3: Steelkiwi — step-by-step class creation, metaclass vs decorator
**URL:** https://steelkiwi.com/blog/how-does-types-of-metaclasses-workpython-world/
**Author:** Steelkiwi

- "A metaclass is a class that creates classes."
- The class creation pipeline: `__prepare__` builds the namespace, `__new__` creates the class object from the namespace, `__init__` initializes the class. The class body `exec`s into the namespace *before* the class is passed to a decorator.
- "A class can't be given a metaclass directly, that's why metaclasses are inherited from base classes." Classes created by metaclass A have metaclass A.
- Metaclass vs decorator: "a decorator runs on an already-created class, so it does not run when the class is subclassed. A metaclass's hooks run during creation, so every class created by that metaclass gets the modification."
- "The main use case for metaclasses is to modify a class at creation time... not at instance creation time." Wrapper: "Don't use metaclasses for something a class decorator can do."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="For class Foo with metaclass Meta and a decorator: Meta.__prepare__, then the class body runs, then Meta.__new__, Meta.__init__, and finally the decorator. For class Bar(Foo): the same four metaclass steps run again, but no decorator runs."><title>For class Foo with metaclass Meta and a decorator: Meta.__prepare__, then the class body runs, then Meta.__new__, Meta.__init__, and finally the decorator. For class Bar(Foo): the same four metaclass steps run again, but no decorator runs.</title><desc>Metaclass hooks run for every class that inherits the metaclass; a decorator runs once, on the finished class it decorates.</desc>
<defs><marker id="d090cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="120" y="22" text-anchor="middle">@deco</text>
<text class="s mono" x="120" y="40" text-anchor="middle">class Foo(metaclass=Meta)</text>
<text class="s m" x="360" y="22" text-anchor="middle">(metaclass inherited)</text>
<text class="s mono" x="360" y="40" text-anchor="middle">class Bar(Foo)</text>
<rect class="bxa" x="20" y="54" width="200" height="32" rx="5"/>
<text class="s mono" x="120" y="73.6" text-anchor="middle">Meta.__prepare__</text>
<path class="ln" d="M120,86 V98" marker-end="url(#d090cm)"/>
<rect class="bx" x="20" y="100" width="200" height="32" rx="5"/>
<text class="s mono" x="120" y="119.6" text-anchor="middle">exec class body</text>
<path class="ln" d="M120,132 V144" marker-end="url(#d090cm)"/>
<rect class="bxa" x="20" y="146" width="200" height="32" rx="5"/>
<text class="s mono" x="120" y="165.6" text-anchor="middle">Meta.__new__</text>
<path class="ln" d="M120,178 V190" marker-end="url(#d090cm)"/>
<rect class="bxa" x="20" y="192" width="200" height="32" rx="5"/>
<text class="s mono" x="120" y="211.6" text-anchor="middle">Meta.__init__</text>
<path class="ln" d="M120,224 V236" marker-end="url(#d090cm)"/>
<rect class="bxo" x="20" y="238" width="200" height="32" rx="5"/>
<text class="s mono ok" x="120" y="257.6" text-anchor="middle">deco(Foo) runs</text>
<rect class="bxa" x="260" y="54" width="200" height="32" rx="5"/>
<text class="s mono" x="360" y="73.6" text-anchor="middle">Meta.__prepare__</text>
<path class="ln" d="M360,86 V98" marker-end="url(#d090cm)"/>
<rect class="bx" x="260" y="100" width="200" height="32" rx="5"/>
<text class="s mono" x="360" y="119.6" text-anchor="middle">exec class body</text>
<path class="ln" d="M360,132 V144" marker-end="url(#d090cm)"/>
<rect class="bxa" x="260" y="146" width="200" height="32" rx="5"/>
<text class="s mono" x="360" y="165.6" text-anchor="middle">Meta.__new__</text>
<path class="ln" d="M360,178 V190" marker-end="url(#d090cm)"/>
<rect class="bxa" x="260" y="192" width="200" height="32" rx="5"/>
<text class="s mono" x="360" y="211.6" text-anchor="middle">Meta.__init__</text>
<path class="ln" d="M360,224 V236" marker-end="url(#d090cm)"/>
<rect class="bxw" x="260" y="238" width="200" height="32" rx="5"/>
<text class="s wa" x="360" y="257.6" text-anchor="middle">no decorator runs</text>
<text class="s m" x="240" y="290" text-anchor="middle">hooks repeat for every subclass; the decorator does not</text>
</svg>
<figcaption>Metaclass hooks run for every class that inherits the metaclass; a decorator runs once, on the finished class it decorates.</figcaption>
</figure>

## The single fact

A metaclass is `type`'s own tool for subclasses: `type` is the metaclass of every class, and subclassing it gives `__prepare__`, `__new__`, `__init__`, and `__call__` hooks that run *before* a class decorator fires and *for* every subclass, which is why Django's `ModelBase` builds model classes and why metaclasses earn the "nuclear option" label.

## Source list

1. `realpython-metaclasses.md` — `type` is the metaclass, custom `Meta(type)` with `__new__`
2. `ibm-metaprogramming.md` — the four metaclass hooks, the camelCase→snake_case example
3. `steelkiwi-metaclasses.md` — step-by-step class creation, metaclass vs decorator, subclass propagation