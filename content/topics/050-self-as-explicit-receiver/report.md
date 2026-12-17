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
- "Thus, `inst.func()` is equivalent to `Dummy.func(inst)`."
- "The accepted convention is to call this first argument `self`. There is no significance to this name beyond it being the widely-adopted convention among Python users."
- `Number(4.0)` → `x.add(2.0)` → `6.0`, where `x` gets passed to `self`. Calling from the class: `Number.add(x, 2.0)` → `6.0`.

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

## The single fact

`self` is explicit because Python did not invent a `this` keyword: methods are functions whose first parameter is the instance object. `inst.method()` is sugar for `Class.func(inst)`. The "no shorthand" rule — data attributes must be written `self.x` — makes the receiver visible in every method body.

## Source list

1. `plym-write.md` — the self argument, `inst.func()` == `Dummy.func(inst)`, convention
2. ` python-tutorial-methods.md` — instance object as first argument, no shorthand, `self` convention
3. `stackoverflow-self-explicit.md` — why Python makes self explicit, methods are functions
