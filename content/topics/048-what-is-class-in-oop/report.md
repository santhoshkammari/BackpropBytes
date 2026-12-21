# 048 — What is Class in OOP

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A class is a **blueprint** (form template), a **factory** for creating objects, and a **type**. In Python, the three words — class, type, and data type — mean the same thing. Instantiation creates an instance from the class in three steps: the class object creates the instance, `__init__` runs with `self`, and the name binds to the new object.

---

## Deep reads

### Source 1: Invent with Python — blueprint, type == class == data type
**URL:** https://inventwithpython.com/beyond/chapter15.html

- "OOP is a programming language feature that allows you to group variables and functions together into new data types, called classes, from which you can create objects."
- "In Python, class, type, and data type have the same meaning. Like a paper or electronic form, a class is a blueprint for Python objects (also called instances)." The class = blank form, instance = filled-out form.
- Spreadsheet analogy: column headers = class, individual rows = instances.

<figure class="dg">
<svg viewBox="0 0 500 262" role="img" aria-label="A table. The header row with columns make, color and mpg is the class Car, the blank form. Rows car1, car2 and car3 are instances, each a filled-in form. type(car2) points from the row back to the header row."><title>A table. The header row with columns make, color and mpg is the class Car, the blank form. Rows car1, car2 and car3 are instances, each a filled-in form. type(car2) points from the row back to the header row.</title><desc>The class fixes the columns once; every instance fills in its own values, and type() of any row leads back to the class.</desc>
<defs><marker id="d069a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Class = header row, instance = row</text>
<rect class="bxa" x="20" y="44" width="390" height="34"/>
<text class="mono ac" x="30" y="66">class Car</text>
<text class="mono" x="168" y="66" text-anchor="middle">make</text>
<text class="mono" x="265" y="66" text-anchor="middle">color</text>
<text class="mono" x="362" y="66" text-anchor="middle">mpg</text>
<rect class="bx" x="20" y="78" width="390" height="32"/>
<rect class="bxo" x="20" y="110" width="390" height="32"/>
<rect class="bx" x="20" y="142" width="390" height="32"/>
<line class="gr" x1="120" y1="44" x2="120" y2="174"/><line class="gr" x1="217" y1="44" x2="217" y2="174"/><line class="gr" x1="314" y1="44" x2="314" y2="174"/>
<text class="mono" x="30" y="99">car1</text><text x="168" y="99" text-anchor="middle">Ford</text><text x="265" y="99" text-anchor="middle">red</text><text x="362" y="99" text-anchor="middle">30</text>
<text class="mono ok" x="30" y="131">car2</text><text x="168" y="131" text-anchor="middle">Kia</text><text x="265" y="131" text-anchor="middle">blue</text><text x="362" y="131" text-anchor="middle">35</text>
<text class="mono" x="30" y="163">car3</text><text x="168" y="163" text-anchor="middle">Fiat</text><text x="265" y="163" text-anchor="middle">white</text><text x="362" y="163" text-anchor="middle">40</text>
<path class="la" d="M412,126 C448,126 448,61 414,61" marker-end="url(#d069a)"/>
<text class="s mono ac" x="452" y="98">type()</text>
<line class="gr" x1="20" y1="196" x2="480" y2="196"/>
<text class="s" x="20" y="220">header row = class = blank form (blueprint)</text>
<text class="s" x="20" y="242">each row = instance = filled-in form</text>
</svg>
<figcaption>The class fixes the columns once; every instance fills in its own values, and type() of any row leads back to the class.</figcaption>
</figure>

- "What goes into the class depends on what the program needs to do." The `Car` example: a car-dealership class needs `milesPerGallon`, a video game needs `explodeWithLargeFireball`.
- "Creating a class creates a new type of object. Using a `class` statement to define a class is similar to `def` statements that define new functions."
- `type()` on an object returns the class object (also called a "type object").

### Source 2: Think Python — class object as factory, instantiation
**URL:** https://greenteapress.com/thinkpython2/html/thinkpython2016.html

- "A programmer-defined type is also called a class."
- "Defining a class named Point creates a class object. The class object is like a factory for creating objects."
- "To create a Point, you call Point as if it were a function. Creating a new object is called instantiation, and the object is an instance of the class."

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="The class object Point acts as a factory. Calling Point() twice makes two separate instances. The names p1 and p2 refer to them, and type of each instance is Point."><title>The class object Point acts as a factory. Calling Point() twice makes two separate instances. The names p1 and p2 refer to them, and type of each instance is Point.</title><desc>One class object makes many separate instances; each call returns a new object that a name can refer to.</desc>
<defs><marker id="d069b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d069c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="84" width="130" height="60" rx="6"/>
<text class="s m" x="85" y="106" text-anchor="middle">class object</text>
<text class="mono" x="85" y="128" text-anchor="middle">Point</text>
<text class="s m" x="85" y="164" text-anchor="middle">the factory</text>
<rect class="bxo" x="220" y="30" width="150" height="56" rx="6"/>
<text class="s" x="295" y="52" text-anchor="middle">instance 1</text>
<text class="s mono" x="295" y="74" text-anchor="middle">type is Point</text>
<rect class="bxo" x="220" y="142" width="150" height="56" rx="6"/>
<text class="s" x="295" y="164" text-anchor="middle">instance 2</text>
<text class="s mono" x="295" y="186" text-anchor="middle">type is Point</text>
<path class="la" d="M150,104 L218,62" marker-end="url(#d069b)"/>
<path class="la" d="M150,124 L218,168" marker-end="url(#d069b)"/>
<text class="s mono ac" x="150" y="58">Point()</text>
<text class="s mono ac" x="150" y="198">Point()</text>
<rect class="bx" x="410" y="40" width="50" height="36" rx="5"/><text class="mono" x="435" y="63" text-anchor="middle">p1</text>
<rect class="bx" x="410" y="152" width="50" height="36" rx="5"/><text class="mono" x="435" y="175" text-anchor="middle">p2</text>
<path class="ln" d="M410,58 H372" marker-end="url(#d069c)"/>
<path class="ln" d="M410,170 H372" marker-end="url(#d069c)"/>
<text class="s m" x="20" y="226">call the class = instantiation; result = instance</text>
</svg>
<figcaption>One class object makes many separate instances; each call returns a new object that a name can refer to.</figcaption>
</figure>

- "Every object is an instance of some class, so 'object' and 'instance' are interchangeable. But in this chapter I use 'instance' to indicate that I am talking about a programmer-defined type."
- Glossary: `class`: a programmer-defined type; `class object`: an object that contains information about a programmer-defined type; `instance`: an object that belongs to a class; `instantiate`: to create a new object; `attribute`: one of the named values associated with an object.

### Source 3: Object-Oriented Python textbook — class == type, three instantiation steps
**URL:** https://object-oriented-python.github.io/3_objects.html

- "A type or class is an abstraction defined by a set of possible values, and a set of operators valid for objects of that type." Every object in Python has a type.
- "'class' is essentially synonymous with 'type', so 'what is the class of `foo`' is the same as saying 'what is the type of `foo`'." In code, `type` determines the type of an object, while `class` defines new types.
- **The three steps of instantiation:**
  1. Python creates an object of type `Polynomial`.
  2. The `__init__()` special method is called, the new `Polynomial` object passed as `self`, the arguments passed as the rest of the parameters.
  3. The name in the surrounding scope is associated with the `Polynomial`.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Three steps of p = Polynomial(...). Step 1: Python creates an empty object of type Polynomial. Step 2: __init__ runs with self pointing at the new object and fills its attributes from the arguments. Step 3: the name p is bound to the object."><title>Three steps of p = Polynomial(...). Step 1: Python creates an empty object of type Polynomial. Step 2: __init__ runs with self pointing at the new object and fills its attributes from the arguments. Step 3: the name p is bound to the object.</title><desc>Instantiation makes the object first, lets __init__ fill it through self, and only then binds your name to it.</desc>
<defs><marker id="d069d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d069e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="20" y="24">p = Polynomial(...)</text>
<circle class="bxa" cx="34" cy="76" r="13"/><text class="ac" x="34" y="81" text-anchor="middle">1</text>
<text x="56" y="72">create object</text>
<text class="s m" x="56" y="92">of type Polynomial</text>
<rect class="bx" x="290" y="52" width="170" height="52" rx="6"/>
<text class="s mono" x="375" y="74" text-anchor="middle">Polynomial</text>
<text class="s m" x="375" y="94" text-anchor="middle">(empty)</text>
<line class="gr" x1="20" y1="124" x2="460" y2="124"/>
<circle class="bxa" cx="34" cy="168" r="13"/><text class="ac" x="34" y="173" text-anchor="middle">2</text>
<text x="56" y="164">run __init__</text>
<text class="s m" x="56" y="184">self, other args</text>
<rect class="bx" x="200" y="150" width="56" height="34" rx="5"/><text class="mono" x="228" y="172" text-anchor="middle">self</text>
<path class="la" d="M256,167 H288" marker-end="url(#d069d)"/>
<rect class="bxa" x="290" y="142" width="170" height="52" rx="6"/>
<text class="s mono" x="375" y="164" text-anchor="middle">Polynomial</text>
<text class="s" x="375" y="184" text-anchor="middle">attrs set from args</text>
<line class="gr" x1="20" y1="214" x2="460" y2="214"/>
<circle class="bxa" cx="34" cy="258" r="13"/><text class="ac" x="34" y="263" text-anchor="middle">3</text>
<text x="56" y="254">bind the name</text>
<text class="s m" x="56" y="274">in caller scope</text>
<rect class="bxo" x="200" y="240" width="56" height="34" rx="5"/><text class="mono ok" x="228" y="262" text-anchor="middle">p</text>
<path class="lo" d="M256,257 H288" marker-end="url(#d069e)"/>
<rect class="bxo" x="290" y="232" width="170" height="52" rx="6"/>
<text class="s mono" x="375" y="254" text-anchor="middle">Polynomial</text>
<text class="s" x="375" y="274" text-anchor="middle">ready to use</text>
<text class="s m" x="20" y="316">same object in all three rows, new arrow each step</text>
</svg>
<figcaption>Instantiation makes the object first, lets __init__ fill it through self, and only then binds your name to it.</figcaption>
</figure>

- Glossary: `instance: an object of a particular class`, `instantiate: to create an instance of a class by calling its constructor`, `method: a function defined within a class`, `encapsulation: the bundling up of attributes and methods into an object which can be dealt with as a single unit`.

## The single fact

A class in Python is a **type** — the three words are synonyms. It is simultaneously a blueprint (the form template), a factory (the class object that creates instances), and an abstraction (possible values + operators). Instantiation is the three-step call: create object → constructor with `self` → bind to a name.

## Source list

1. `inventwithpython-blueprint.md` — the blueprint/form analogy, type == class == data type
2. `thinkpython-class-object.md` — the class object as factory, instantiation, glossary
3. `oop-textbook-classes.md` — class == type, three instantiation steps, glossary
