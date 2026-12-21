# 050 — self as explicit receiver

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

`self` is the explicit receiver of a method call. Methods are **plain functions** — the instance object is passed as the first argument automatically. `inst.method()` is exactly `Class.func(inst)`. Python does not assume a `self`/`this` keyword, because "Explicit is better than implicit": methods can be called as free functions, and free functions can be used as methods.

---

## Deep reads

### Source 1: Python Like You Mean It — the self argument
**URL:** https://www.pythonlikeyoumeanit.com/Module4_OOP/Methods.html

- An instance method is a function defined within the body of a class. `self` is the "de facto first-argument for any instance method."
- **The teaching error:** `Dummy.func(2)` returns `2`, but `inst.func(2)` raises `TypeError: func() takes 1 positional argument but 2 were given`. "When you call an instance method (e.g. `func`) from an instance object (e.g. `inst`), Python automatically passes that instance object as the first argument, in addition to any other arguments."

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="func has one parameter, self. Dummy.func(2) sends one value, 2, into self and returns 2. inst.func(2) sends two values, inst and 2, because Python adds inst first; 2 has no slot, so it raises TypeError: takes 1 positional argument but 2 were given."><title>func has one parameter, self. Dummy.func(2) sends one value, 2, into self and returns 2. inst.func(2) sends two values, inst and 2, because Python adds inst first; 2 has no slot, so it raises TypeError: takes 1 positional argument but 2 were given.</title><desc>Calling through the instance quietly adds the instance as the first value, so a one-slot method gets two values and fails.</desc>
<defs><marker id="d072a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d072b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h mono" x="20" y="24">def func(self)  # 1 slot</text>
<text class="s m" x="20" y="58">call</text><text class="s m" x="200" y="58">values sent</text><text class="s m" x="330" y="58">slot</text>
<rect class="bx" x="20" y="70" width="150" height="36" rx="5"/><text class="mono" x="95" y="93" text-anchor="middle">Dummy.func(2)</text>
<rect class="bx" x="200" y="74" width="40" height="28" rx="4"/><text class="mono" x="220" y="93" text-anchor="middle">2</text>
<path class="ln" d="M240,88 H326" marker-end="url(#d072a)"/>
<rect class="bxo" x="330" y="72" width="70" height="32" rx="4"/><text class="mono" x="365" y="93" text-anchor="middle">self</text>
<text class="ok" x="412" y="93">→ 2</text>
<line class="gr" x1="20" y1="126" x2="460" y2="126"/>
<rect class="bx" x="20" y="146" width="150" height="36" rx="5"/><text class="mono" x="95" y="169" text-anchor="middle">inst.func(2)</text>
<rect class="bxa" x="190" y="150" width="56" height="28" rx="4"/><text class="mono ac" x="218" y="169" text-anchor="middle">inst</text>
<rect class="bx" x="252" y="150" width="40" height="28" rx="4"/><text class="mono" x="272" y="169" text-anchor="middle">2</text>
<path class="ln" d="M218,150 C218,134 365,134 365,146" marker-end="url(#d072a)"/>
<rect class="bxo" x="330" y="148" width="70" height="32" rx="4"/><text class="mono" x="365" y="169" text-anchor="middle">self</text>
<path class="lw" d="M272,178 V200" marker-end="url(#d072b)"/>
<text class="s ac" x="190" y="198" text-anchor="end">added by Python</text>
<text class="s wa" x="284" y="214">no slot left</text>
<rect class="bxw" x="20" y="226" width="440" height="28" rx="4"/>
<text class="s mono wa" x="30" y="245">TypeError: takes 1 positional but 2 given</text>
</svg>
<figcaption>Calling through the instance quietly adds the instance as the first value, so a one-slot method gets two values and fails.</figcaption>
</figure>

- "Thus, `inst.func()` is equivalent to `Dummy.func(inst)`."
- "The accepted convention is to call this first argument `self`. There is no significance to this name beyond it being the widely-adopted convention among Python users."
- `Number(4.0)` → `x.add(2.0)` → `6.0`, where `x` gets passed to `self`. Calling from the class: `Number.add(x, 2.0)` → `6.0`.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two calls, x.add(2.0) and Number.add(x, 2.0), reach the same function add. In the first, Python inserts x as self. Both fill the slots self = x and the next slot = 2.0, and both return 6.0, where x = Number(4.0)."><title>Two calls, x.add(2.0) and Number.add(x, 2.0), reach the same function add. In the first, Python inserts x as self. Both fill the slots self = x and the next slot = 2.0, and both return 6.0, where x = Number(4.0).</title><desc>The dotted call is only sugar: both forms fill the same slots of one function and give the same 6.0.</desc>
<defs><marker id="d072c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d072d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d072e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono m" x="20" y="22">x = Number(4.0)</text>
<rect class="bxa" x="20" y="38" width="200" height="38" rx="6"/><text class="mono" x="120" y="62" text-anchor="middle">x.add(2.0)</text>
<rect class="bx" x="260" y="38" width="200" height="38" rx="6"/><text class="mono" x="360" y="62" text-anchor="middle">Number.add(x, 2.0)</text>
<path class="la" d="M120,76 L200,124" marker-end="url(#d072c)"/>
<path class="ln" d="M360,76 L280,124" marker-end="url(#d072d)"/>
<text class="s ac" x="20" y="104">Python puts x</text>
<text class="s ac" x="20" y="120">in first</text>
<text class="s m" x="460" y="104" text-anchor="end">you pass x</text>
<text class="s m" x="460" y="120" text-anchor="end">yourself</text>
<rect class="bx" x="110" y="126" width="260" height="76" rx="6"/>
<text class="s m" x="240" y="146" text-anchor="middle">one plain function: add</text>
<rect class="bxa" x="126" y="158" width="110" height="32" rx="4"/><text class="mono" x="181" y="179" text-anchor="middle">self = x</text>
<rect class="bx" x="244" y="158" width="110" height="32" rx="4"/><text class="mono" x="299" y="179" text-anchor="middle">2.0</text>
<path class="lo" d="M240,202 V228" marker-end="url(#d072e)"/>
<rect class="bxo" x="190" y="230" width="100" height="36" rx="6"/><text class="mono ok" x="240" y="253" text-anchor="middle">6.0</text>
</svg>
<figcaption>The dotted call is only sugar: both forms fill the same slots of one function and give the same 6.0.</figcaption>
</figure>

### Source 2: Python official tutorial — instance object as first argument
**URL:** https://docs.python.org/3/tutorial/classes.html

- "There are no shorthands for referencing the object's members from its methods: the method function is declared with an explicit first argument representing the object, which is provided implicitly by the call."
- "The special thing about methods is that the instance object is passed as the first argument of the function. In our example, the call `x.f()` is exactly equivalent to `MyClass.f(x)`."
- "In general, calling a method with a list of n arguments is equivalent to calling the corresponding function with an argument list that is created by inserting the method's instance object before the first argument."
- "There is no shorthand for referencing data attributes (or other methods!) from within methods."
- "Often, the first argument of a method is called `self`. This is nothing more than a convention: the name `self` has absolutely no special meaning to Python."

### Source 3: Stack Overflow — why Python makes self explicit
**URL:** https://stackoverflow.com/questions/11794918/why-does-python-make-self-explicit

- "Python's objects are actually just bags of properties (attributes)... they don't have any special binding to the class other than being an attribute of its instances."
- "Method calling syntax is just a bit of sugar, taking care of passing the first parameter for you. In fact, methods are just plain functions, and you can call them as such, passing the first parameter explicitly."
- Other OOP flavors (Java, C++) pass `self`/`this` implicitly and "do not allow calling methods as free functions." Python does.
- "Explicit is better than implicit."
- Bound method (`a.somefunc`) vs unbound method (`A.somefunc`): the bound method already provides the instance.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="A.somefunc is just the plain function. a.somefunc is a bound method object with two fields: __func__ points to that function and __self__ points to the instance a. Calling a.somefunc() runs __func__(__self__)."><title>A.somefunc is just the plain function. a.somefunc is a bound method object with two fields: __func__ points to that function and __self__ points to the instance a. Calling a.somefunc() runs __func__(__self__).</title><desc>The bound method is a small package that already holds the instance, which is why you never pass self yourself.</desc>
<defs><marker id="d072f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d072g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="200" height="38" rx="6"/><text class="mono" x="120" y="54" text-anchor="middle">A.somefunc</text>
<rect class="bxa" x="300" y="40" width="160" height="50" rx="6"/>
<text class="s m" x="380" y="60" text-anchor="middle">plain function</text>
<text class="s mono" x="380" y="80" text-anchor="middle">somefunc</text>
<path class="ln" d="M220,49 H298" marker-end="url(#d072g)"/>
<rect class="bxa" x="20" y="110" width="200" height="98" rx="6"/>
<text class="mono ac" x="120" y="134" text-anchor="middle">a.somefunc</text>
<text class="s m" x="120" y="152" text-anchor="middle">bound method</text>
<line class="gr" x1="20" y1="162" x2="220" y2="162"/>
<text class="s mono" x="32" y="182">__func__</text><circle class="fa" cx="206" cy="178" r="4"/>
<text class="s mono" x="32" y="200">__self__</text><circle class="fa" cx="206" cy="196" r="4"/>
<path class="la" d="M210,178 C260,178 270,110 330,92" marker-end="url(#d072f)"/>
<path class="la" d="M210,196 C250,196 260,186 298,186" marker-end="url(#d072f)"/>
<rect class="bxo" x="300" y="166" width="160" height="40" rx="6"/>
<text class="s mono" x="380" y="191" text-anchor="middle">instance a</text>
<line class="gr" x1="20" y1="228" x2="460" y2="228"/>
<text class="s mono" x="20" y="252">a.somefunc() = __func__(__self__)</text>
</svg>
<figcaption>The bound method is a small package that already holds the instance, which is why you never pass self yourself.</figcaption>
</figure>

## The single fact

`self` is explicit because Python did not invent a `this` keyword: methods are functions whose first parameter is the instance object. `inst.method()` is sugar for `Class.func(inst)`. The "no shorthand" rule — data attributes must be written `self.x` — makes the receiver visible in every method body.

## Source list

1. `plym-write.md` — the self argument, `inst.func()` == `Dummy.func(inst)`, convention
2. ` python-tutorial-methods.md` — instance object as first argument, no shorthand, `self` convention
3. `stackoverflow-self-explicit.md` — why Python makes self explicit, methods are functions
