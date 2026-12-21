# 049 — Class basics and __init__

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A class's basics: `__init__` is the constructor's initializer, run automatically on instantiation. The instantiation process has two steps: `__new__` creates the empty object, and `__init__` initializes it. `self` holds the new instance. Instance attributes belong to the instance; class attributes are shared by all instances.

---

## Deep reads

### Source 1: Python official tutorial — `__init__`, instance vs class attributes
**URL:** https://docs.python.org/3/tutorial/classes.html

- "Classes provide a means of bundling data and functionality together. Creating a new class creates a new type of object."
- Class instantiation uses function notation: `x = MyClass()` — "Just pretend that the class object is a parameterless function that returns a new instance of the class."
- "Many classes like to create objects with instances customized to a specific initial state. Therefore a class may define a special method named `__init__()`. When a class defines an `__init__()` method, class instantiation automatically invokes `__init__()` for the newly created class instance."
- "Arguments given to the class instantiation operator are passed on to `__init__()`." The `Complex` example: `x = Complex(3.0, -4.5)` → `x.r, x.i = (3.0, -4.5)`.
- **Instance attributes:** "Data attributes correspond to 'instance variables'... Data attributes need not be declared; like local variables, they spring into existence when they are first assigned to."
- **Method objects:** "A method is a function that 'belongs to' an object. `x.f` is a method object, not a function object."
- **Instance vs class:** "instance variables are for data unique to each instance and class variables are for attributes and methods shared by all instances." `Dog.kind = 'canine'` (class) vs `Dog(name)` → `self.name` (instance).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Class Dog holds kind = 'canine'. Instance d holds name = 'Fido' and instance e holds name = 'Buddy'. Looking up d.name finds it on the instance; d.kind is not on the instance, so lookup goes up to the class."><title>Class Dog holds kind = 'canine'. Instance d holds name = 'Fido' and instance e holds name = 'Buddy'. Looking up d.name finds it on the instance; d.kind is not on the instance, so lookup goes up to the class.</title><desc>Each instance keeps its own name; kind lives once on the class and every instance reaches it by falling back to the class.</desc>
<defs><marker id="d070a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="20" width="200" height="62" rx="6"/>
<text class="mono ac" x="240" y="44" text-anchor="middle">class Dog</text>
<text class="s mono" x="240" y="68" text-anchor="middle">kind = 'canine'</text>
<rect class="bxo" x="20" y="140" width="180" height="62" rx="6"/>
<text class="mono" x="110" y="164" text-anchor="middle">d</text>
<text class="s mono" x="110" y="188" text-anchor="middle">name = 'Fido'</text>
<rect class="bxo" x="280" y="140" width="180" height="62" rx="6"/>
<text class="mono" x="370" y="164" text-anchor="middle">e</text>
<text class="s mono" x="370" y="188" text-anchor="middle">name = 'Buddy'</text>
<path class="ln dash" d="M110,140 L190,84" marker-end="url(#d070a)"/>
<path class="ln dash" d="M370,140 L290,84" marker-end="url(#d070a)"/>
<text class="s m" x="240" y="108" text-anchor="middle">not on instance?</text>
<text class="s m" x="240" y="124" text-anchor="middle">look in class</text>
<line class="gr" x1="20" y1="222" x2="460" y2="222"/>
<text class="s mono" x="20" y="244">d.name → 'Fido'   (instance)</text>
<text class="s mono" x="20" y="264">d.kind → 'canine' (class, shared)</text>
</svg>
<figcaption>Each instance keeps its own name; kind lives once on the class and every instance reaches it by falling back to the class.</figcaption>
</figure>

### Source 2: Real Python — the two-step instantiation process
**URL:** https://realpython.com/python-class-constructor/

- Python's instantiation process "runs through two separate steps":
  1. Create a new instance of the target class (via `.__new__()`).
  2. Initialize the new instance with an appropriate initial state (via `.__init__()`).
- `.__new__()` creates and returns a new empty object. Then `.__init__()` takes the resulting object along with the class constructor's arguments.
- "`__init__()` takes the new object as its first argument, `self`. Then it sets any required instance attribute to a valid state using the arguments that the class constructor passed to it."
- "Without counting `self`, the arguments to `.__init__()` are the same ones that you passed in the call to the class constructor. So, in a way, the `.__init__()` signature defines the signature of the class constructor."
- Example: `Rectangle(21, 42)` → `rectangle.width` = 21, `rectangle.height` = 42.

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="Rectangle(21, 42) runs in two steps. Step 1: __new__(cls) returns a new empty object. Step 2: __init__(self, 21, 42) sets width = 21 and height = 42 on that same object. The object is returned and the name rectangle refers to it."><title>Rectangle(21, 42) runs in two steps. Step 1: __new__(cls) returns a new empty object. Step 2: __init__(self, 21, 42) sets width = 21 and height = 42 on that same object. The object is returned and the name rectangle refers to it.</title><desc>__new__ makes an empty object, __init__ fills that same object from the call's arguments, then the name gets the finished object.</desc>
<defs><marker id="d070b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d070c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">steps</text>
<text class="h" x="300" y="22">the object</text>
<rect class="bx" x="20" y="36" width="230" height="40" rx="6"/>
<text class="mono" x="135" y="61" text-anchor="middle">Rectangle(21, 42)</text>
<text class="s m" x="300" y="61">args: 21, 42</text>
<path class="la" d="M135,76 V104" marker-end="url(#d070b)"/>
<rect class="bxa" x="20" y="106" width="230" height="52" rx="6"/>
<text class="s ac" x="32" y="126">step 1: create</text>
<text class="mono" x="32" y="148">__new__(cls)</text>
<path class="la" d="M250,132 H298" marker-end="url(#d070b)"/>
<rect class="bx" x="300" y="110" width="160" height="44" rx="6"/>
<text class="s m" x="380" y="137" text-anchor="middle">empty object</text>
<path class="la" d="M135,158 V186" marker-end="url(#d070b)"/>
<rect class="bxa" x="20" y="188" width="230" height="52" rx="6"/>
<text class="s ac" x="32" y="208">step 2: initialize</text>
<text class="mono" x="32" y="230">__init__(self,21,42)</text>
<path class="ln dash" d="M380,154 V184" marker-end="url(#d070c)"/>
<text class="s m" x="372" y="174" text-anchor="end">same obj = self</text>
<path class="la" d="M250,214 H298" marker-end="url(#d070b)"/>
<rect class="bxo" x="300" y="186" width="160" height="56" rx="6"/>
<text class="s mono" x="312" y="208">width  = 21</text>
<text class="s mono" x="312" y="230">height = 42</text>
<path class="la" d="M135,240 V268" marker-end="url(#d070b)"/>
<rect class="bxo" x="20" y="270" width="230" height="40" rx="6"/>
<text class="mono" x="135" y="295" text-anchor="middle">rectangle = obj</text>
<path class="lo" d="M380,242 V268"/>
<text class="s ok" x="300" y="295">rectangle.width</text>
<text class="s ok" x="300" y="313">→ 21</text>
<line class="gr" x1="20" y1="330" x2="460" y2="330"/>
<text class="s m" x="20" y="354">args after self = constructor args</text>
</svg>
<figcaption>__new__ makes an empty object, __init__ fills that same object from the call's arguments, then the name gets the finished object.</figcaption>
</figure>

### Source 3: Princeton introCS — the four steps of object creation
**URL:** https://introcs.cs.princeton.edu/python/32class/

- "A data type is a set of values and a set of operations defined on those values. In Python, instance variables implement the values."
- "`__init__()` is a special method that defines and initializes the instance variables." The default construction process "creates a new object of the specified type, calls the `__init__()` method to define and initialize the instance variables, and returns a reference to the new object."
- **The four steps of object creation** (memory diagram):
  1. Python creates the object and calls `__init__()`, with `self` referencing the new object and the other parameters set to their values.
  2. The constructor defines and initializes the instance variables within the object.
  3. After the constructor finishes, Python automatically returns the `self` reference to the client.
  4. The client assigns that reference to the variable.
- "The parameter variables `x0`, `y0`, and `q0` go out of scope when `__init__()` is finished, but the objects they reference are still accessible via the new object's instance variables."

<figure class="dg">
<svg viewBox="0 0 480 388" role="img" aria-label="Top: inside __init__, the frame holds self, x0, y0 and q0. self points to the new Charge object; x0, y0, q0 point to three float values, and the object's _rx, _ry, _q point to the same values. Bottom: after return the frame is gone, the client variable c points to the object, and the floats are still reached through _rx, _ry, _q."><title>Top: inside __init__, the frame holds self, x0, y0 and q0. self points to the new Charge object; x0, y0, q0 point to three float values, and the object's _rx, _ry, _q point to the same values. Bottom: after return the frame is gone, the client variable c points to the object, and the floats are still reached through _rx, _ry, _q.</title><desc>The parameters die with the __init__ frame, but the values live on because the object's instance variables still point to them.</desc>
<defs><marker id="d070d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d070e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d070f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">1. inside __init__</text>
<rect class="bx" x="20" y="36" width="120" height="124" rx="5"/>
<text class="s m" x="80" y="54" text-anchor="middle">__init__ frame</text>
<text class="s mono" x="32" y="74">self</text><text class="s mono" x="32" y="98">x0</text><text class="s mono" x="32" y="122">y0</text><text class="s mono" x="32" y="146">q0</text>
<path class="la" d="M90,70 C230,70 230,58 328,58" marker-end="url(#d070d)"/>
<path class="ln" d="M80,94 H198" marker-end="url(#d070e)"/><path class="ln" d="M80,118 H198" marker-end="url(#d070e)"/><path class="ln" d="M80,142 H198" marker-end="url(#d070e)"/>
<rect class="bx" x="200" y="86" width="70" height="20" rx="3"/><text class="s" x="235" y="101" text-anchor="middle">float</text>
<rect class="bx" x="200" y="110" width="70" height="20" rx="3"/><text class="s" x="235" y="125" text-anchor="middle">float</text>
<rect class="bx" x="200" y="134" width="70" height="20" rx="3"/><text class="s" x="235" y="149" text-anchor="middle">float</text>
<rect class="bxa" x="330" y="36" width="130" height="124" rx="5"/>
<text class="mono ac" x="395" y="62" text-anchor="middle">Charge</text>
<line class="gr" x1="330" y1="74" x2="460" y2="74"/>
<text class="s mono" x="400" y="101">_rx</text><text class="s mono" x="400" y="125">_ry</text><text class="s mono" x="400" y="149">_q</text>
<path class="lo" d="M396,96 H272" marker-end="url(#d070f)"/><path class="lo" d="M396,120 H272" marker-end="url(#d070f)"/><path class="lo" d="M396,144 H272" marker-end="url(#d070f)"/>
<line class="gr" x1="20" y1="180" x2="460" y2="180"/>
<text class="h" x="20" y="206">2. after return</text>
<rect class="bx dash" x="20" y="220" width="120" height="70" rx="5"/>
<text class="s m" x="80" y="250" text-anchor="middle">frame gone</text>
<text class="s m" x="80" y="270" text-anchor="middle">x0 y0 q0 too</text>
<rect class="bx" x="200" y="246" width="70" height="20" rx="3"/><text class="s" x="235" y="261" text-anchor="middle">float</text>
<rect class="bx" x="200" y="270" width="70" height="20" rx="3"/><text class="s" x="235" y="285" text-anchor="middle">float</text>
<rect class="bx" x="200" y="294" width="70" height="20" rx="3"/><text class="s" x="235" y="309" text-anchor="middle">float</text>
<rect class="bxa" x="330" y="196" width="130" height="124" rx="5"/>
<text class="mono ac" x="395" y="222" text-anchor="middle">Charge</text>
<line class="gr" x1="330" y1="234" x2="460" y2="234"/>
<text class="s mono" x="400" y="261">_rx</text><text class="s mono" x="400" y="285">_ry</text><text class="s mono" x="400" y="309">_q</text>
<path class="lo" d="M396,256 H272" marker-end="url(#d070f)"/><path class="lo" d="M396,280 H272" marker-end="url(#d070f)"/><path class="lo" d="M396,304 H272" marker-end="url(#d070f)"/>
<rect class="bxo" x="20" y="340" width="120" height="34" rx="5"/>
<text class="s m" x="32" y="362">client</text><text class="mono ok" x="100" y="363">c</text>
<path class="la" d="M140,357 H395 V324" marker-end="url(#d070d)"/>
</svg>
<figcaption>The parameters die with the __init__ frame, but the values live on because the object's instance variables still point to them.</figcaption>
</figure>

## The single fact

The class constructor is two calls working together: `__new__` creates the empty instance, `__init__` initializes it. `self` is the new instance. The `__init__` signature is the constructor signature. Instance attributes live on the instance; class attributes are shared by all instances — instance lookup wins over class lookup.

## Source list

1. `python-tutorial-init.md` — `__init__` for initial state, instance vs class attributes, method objects
2. `realpython-init.md` — the two-step `__new__`/`__init__` instantiation process
3. `princeton-objects.md` — the four steps of object creation (memory diagram)
