# 015 — The Spaghetti Script

**Part:** Python & Scientific Computing · **Status:** done · **Started:** 2026-12-20 · **Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A spaghetti script is a script that works but has no seams: reading the input, cleaning it, computing the answer, printing it and saving it are one top-to-bottom block, all sharing the same module-level names. No single line is wrong. The problem is that no line can be understood, tested or changed without the rest of the file.

In the structured-design vocabulary it is one unit with **low cohesion** (it does input handling, calculation and output formatting at once) and **high coupling** (every part reaches into every other part's variables). In Python the unit is the module, so the script is also one namespace with one import-time side effect. The fix is not "fewer lines": it is boundaries around single responsibilities, with thin connections between them.

---

## How it works inside

### 1. A script is a module, and the module has one namespace

The Python tutorial is precise about this: "Each module has its own private namespace, which is used as the global namespace by all functions defined in the module." At the top level, every assignment is a key in that dict. A function that reads a name without assigning it locally resolves it in the module namespace **at call time**.

```python
rows = [10, 20]

def total():
    return sum(rows)      # reads the module global, not an argument

rows.append(30)
print(total())            # 60: the answer depends on when you call it
```

`total()` has no inputs and no contract. Its result depends on the module's history. `global rows` lets a function rebind the name too, so the dependency runs both ways. The docs put it plainly: if you know what you are doing, "you can touch a module's global variables with the same notation used to refer to its functions, `modname.itemname`."

### 2. Every shared name is a wire between lines

Collard's software-engineering notes classify this as **common coupling**: "All modules have read/write access to a global data block." It is the coupling of global variables, and its cost is diagnostic: "To determine why a variable has a particular state, you have to examine all the modules." Side effects mean every line of every function is part of the explanation.

Mutable objects make the wire invisible. Passing a list or DataFrame into a function that mutates it in place is a hidden output: the caller's object changed, but nothing was returned. Execution order becomes part of the interface (**temporal coupling**): a function only works after some other line has run. A script grows these dependencies one convenience at a time, and each one is reasonable on its own.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: four functions inside one module all read and write the same global names, so every function is connected to every other through shared state. Right: the same steps in a chain, each function taking an input and returning an output, so each link carries only the data the next step needs.">
<defs><marker id="d015a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One shared namespace</text>
<text class="h" x="270" y="22">Explicit data flow</text>
<rect class="bx" x="20" y="34" width="210" height="180" rx="8"/>
<text class="s m" x="30" y="54">module globals</text>
<rect class="bxa" x="60" y="112" width="130" height="32" rx="5"/>
<text class="mono s" x="125" y="133" text-anchor="middle">df, model, path</text>
<rect class="bx" x="32" y="62" width="68" height="26" rx="4"/><text class="mono s" x="66" y="80" text-anchor="middle">load()</text>
<rect class="bx" x="150" y="62" width="68" height="26" rx="4"/><text class="mono s" x="184" y="80" text-anchor="middle">clean()</text>
<rect class="bx" x="32" y="164" width="68" height="26" rx="4"/><text class="mono s" x="66" y="182" text-anchor="middle">train()</text>
<rect class="bx" x="150" y="164" width="68" height="26" rx="4"/><text class="mono s" x="184" y="182" text-anchor="middle">plot()</text>
<path class="lw" d="M66,88 L80,112"/>
<path class="lw" d="M184,88 L170,112"/>
<path class="lw" d="M66,164 L80,144"/>
<path class="lw" d="M184,164 L170,144"/>
<text class="s wa" x="125" y="200" text-anchor="middle">every function touches every name</text>
<text class="s m" x="125" y="240" text-anchor="middle">common coupling</text>
<text class="s m" x="125" y="258" text-anchor="middle">one change can break any other</text>
<rect class="bx" x="290" y="44" width="150" height="30" rx="5"/><text class="mono s" x="365" y="63" text-anchor="middle">load()</text>
<path class="la" d="M365,74 V100" marker-end="url(#d015a)"/><text class="mono s ac" x="375" y="90">df</text>
<rect class="bx" x="290" y="100" width="150" height="30" rx="5"/><text class="mono s" x="365" y="119" text-anchor="middle">clean()</text>
<path class="la" d="M365,130 V156" marker-end="url(#d015a)"/><text class="mono s ac" x="375" y="146">X, y</text>
<rect class="bx" x="290" y="156" width="150" height="30" rx="5"/><text class="mono s" x="365" y="175" text-anchor="middle">train()</text>
<path class="la" d="M365,186 V212" marker-end="url(#d015a)"/><text class="mono s ac" x="375" y="202">model</text>
<rect class="bx" x="290" y="212" width="150" height="30" rx="5"/><text class="mono s" x="365" y="231" text-anchor="middle">plot()</text>
<text class="s m" x="365" y="258" text-anchor="middle">data coupling: only what is needed</text>
</svg>
<figcaption>On the left, four functions share one global block, so every function is wired to every other. On the right, each step returns exactly what the next one takes.</figcaption>
</figure>

### 3. Branches multiply the paths you must hold in your head

McCabe's cyclomatic complexity measures "the amount of decision logic in a single software module." For a control-flow graph with `e` edges and `n` nodes, `v(G) = e - n + 2`; for a structured program with `p` binary decisions, `v(G) = p + 1`. It is the number of independent paths, which is also the minimum number of tests you need to cover them.

A 30-line function with a loop and two nested `if`s has complexity 4. Split it into four named functions with at most one decision each and each unit has complexity 1 or 2. The decisions do not disappear; they are distributed so that each unit fits in your head, gets a name, and can be tested alone. This is the modern form of Dijkstra's argument: with arbitrary jumps it is hard to know where you are, while sequence, selection and iteration give a small set of coordinates for the execution path.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: one function drawn as nested boxes with a loop and two ifs. Three decisions give complexity 4 and four independent paths. Right: the same work split into five functions, each with at most one decision, so each unit has complexity 1 or 2 and can be tested alone.">
<defs><marker id="d015b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One unit, nested</text>
<text class="h" x="270" y="22">Five units, flat</text>
<rect class="bx" x="20" y="40" width="210" height="180" rx="6"/>
<text class="mono s m" x="30" y="60">def score(rows):</text>
<rect class="bxa" x="34" y="66" width="182" height="136" rx="5"/>
<text class="mono s" x="44" y="86">for r in rows:</text>
<rect class="bx" x="48" y="94" width="154" height="100" rx="5"/>
<text class="mono s" x="58" y="114">if r.ok:</text>
<rect class="bx" x="62" y="122" width="126" height="64" rx="5"/>
<text class="mono s" x="72" y="142">if r.value &gt; 0:</text>
<rect class="bxo" x="78" y="150" width="94" height="26" rx="4"/>
<text class="mono s" x="125" y="168" text-anchor="middle">out.append</text>
<text class="s wa" x="125" y="240" text-anchor="middle">3 decisions → complexity 4</text>
<text class="s m" x="125" y="258" text-anchor="middle">4 independent paths = 4 tests</text>
<rect class="bx" x="280" y="44" width="160" height="28" rx="4"/><text class="mono s" x="290" y="63">parse()</text><text class="s m" x="420" y="63">1</text>
<rect class="bx" x="280" y="82" width="160" height="28" rx="4"/><text class="mono s" x="290" y="101">clean()</text><text class="s m" x="420" y="101">2</text>
<rect class="bx" x="280" y="120" width="160" height="28" rx="4"/><text class="mono s" x="290" y="139">features()</text><text class="s m" x="420" y="139">2</text>
<rect class="bx" x="280" y="158" width="160" height="28" rx="4"/><text class="mono s" x="290" y="177">train()</text><text class="s m" x="420" y="177">2</text>
<rect class="bx" x="280" y="196" width="160" height="28" rx="4"/><text class="mono s" x="290" y="215">report()</text><text class="s m" x="420" y="215">1</text>
<text class="s m" x="360" y="258" text-anchor="middle">each unit small enough to test alone</text>
</svg>
<figcaption>Splitting does not delete decisions; it keeps each unit small enough to name, hold and test.</figcaption>
</figure>

### 4. Nothing has a name a test can call

A module's statements run when it is imported, and only the first time. Without the `if __name__ == "__main__":` guard, importing the script to test one function executes the whole pipeline: reads files, starts training, writes output. When the file is run as a script its `__name__` is `"__main__"`; when imported it is the module name and the guarded block is skipped. That guard is the smallest possible seam, and spaghetti scripts usually lack it.

The notebook version has the same disease with a nicer face: state lives in the kernel namespace, cells can run out of order, and a result that only works after running cells 1, 5, 2, 7 is not reproducible. "Restart and run all" is the honest test.

---

## Code that runs: one report, three shapes

The same small report, first as a script. Everything is top-level, the grade rule is duplicated, and `average` is a global that later lines can change.

```python
scores = [("ann", 91), ("bob", 78), ("cy", 55)]

count = 0
for name, score in scores:
    count += score
average = count / len(scores)
print("average:", average)

for name, score in scores:
    if score >= 90:   grade = "A"
    elif score >= 80: grade = "B"
    elif score >= 70: grade = "C"
    elif score >= 60: grade = "D"
    else:             grade = "F"
    print(name, grade)
```

```
average: 74.66666666666667
ann A
bob C
cy F
```

Now with named pieces. `average` and `grade` are pure: same input, same output, no file, no print, no global read. `report` composes them, and `main` is the only place that does I/O.

```python
def average(values):
    return sum(values) / len(values) if values else 0.0

def grade(score):
    for cutoff, letter in ((90, "A"), (80, "B"), (70, "C"), (60, "D")):
        if score >= cutoff:
            return letter
    return "F"

def report(rows):
    avg = average([s for _, s in rows])
    return avg, [(name, grade(s)) for name, s in rows]

if __name__ == "__main__":
    avg, lines = report([("ann", 91), ("bob", 78), ("cy", 55)])
    print(f"average: {avg}")
    for name, letter in lines:
        print(name, letter)
```

The output is identical, but now the pieces can be checked without running the program: `average([85, 90, 100]) == 91.666...`, `grade(89.9) == "B"`, `grade(59) == "F"`. When the rows and the rules really do change together, the class version is justified: `GradeBook(rows)` stores the data, and `average()` and `report()` are methods that use it. The class is not decoration; it is the place where the invariant "these rows and these rules belong together" is kept.

---

## Getting out: a refactor you can trust

The danger of cleaning a working script is that it keeps running while the numbers silently change. Refactor with a reference, one step at a time:

1. **Freeze the behavior.** Run the original and save its output as `golden.txt`.
2. **Make one change.** Move one block into a function, or separate one responsibility. Do not change two things at once.
3. **Run again and compare.** `python new.py > out.txt` then `diff golden.txt out.txt` (or `cmp`). No diff means the behavior is preserved.
4. **Keep or undo.** If the diff is non-empty, undo and understand why before continuing.
5. **Repeat, then tighten.** Once the pieces are separate, delete the globals, pass arguments, return values, add asserts for the pure functions, and only then consider a class.

Two rules keep this honest. The Rule of Three: extract on the third repeat, not the first, because a wrong abstraction costs more than duplication. And make it work first, then restructure: refactoring is easier against a working reference than against a blank file.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A loop with four steps: run the original, save its output, make one change, run and compare. Arrows go clockwise and the loop repeats until the diff is empty. The center says one change at a time and compare before and after.">
<defs><marker id="d015c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="160" y="20" width="160" height="36" rx="5"/><text class="s" x="240" y="43" text-anchor="middle">run the original</text>
<rect class="bx" x="340" y="122" width="120" height="40" rx="5"/><text class="s" x="400" y="139" text-anchor="middle">save the output</text><text class="mono s m" x="400" y="155" text-anchor="middle">golden.txt</text>
<rect class="bxo" x="160" y="230" width="160" height="36" rx="5"/><text class="s" x="240" y="253" text-anchor="middle">run and compare</text>
<rect class="bx" x="20" y="122" width="120" height="40" rx="5"/><text class="s" x="80" y="139" text-anchor="middle">make one</text><text class="s" x="80" y="155" text-anchor="middle">small change</text>
<path class="ln" d="M320,38 H400 V122" marker-end="url(#d015c)"/>
<path class="ln" d="M400,162 V248 H320" marker-end="url(#d015c)"/>
<path class="ln" d="M160,248 H80 V162" marker-end="url(#d015c)"/>
<path class="ln" d="M80,122 V38 H160" marker-end="url(#d015c)"/>
<text class="s m" x="410" y="88">freeze</text>
<text class="s m" x="330" y="222">compare</text>
<text class="s m" x="98" y="222">keep or undo</text>
<text class="s m" x="410" y="188">diff</text>
<text class="s m" x="240" y="140" text-anchor="middle">one change at a time</text>
<text class="s m" x="240" y="160" text-anchor="middle">empty diff = behavior kept</text>
</svg>
<figcaption>The reference output turns a risky rewrite into a loop with a pass/fail check at every turn.</figcaption>
</figure>

---

## Pitfalls

- **Extraction without decoupling.** `def clean(): global df` is the same script wearing a function name. A function is only a boundary if data goes in through parameters and comes out through the return value.
- **Refactoring without a golden output.** "It looks cleaner" is not evidence. Compare bytes before and after.
- **Mutable defaults.** `def add(row, acc=[])` reuses one list across calls. Use `acc=None` and create the list inside.
- **In-place mutation.** `df.dropna(inplace=True)`, `items.sort()` and `list.append()` change the caller's object; `dropna()`, `sorted()` and `+` return new ones. Pick one style and state it in the function's contract.
- **Hidden I/O.** A function that reads a file, an environment variable or a global config cannot be tested with plain data. Push I/O to `main` and keep the middle pure.
- **Over-extraction.** Five one-line functions with vague names are not structure. Extract by responsibility, on the third repeat.
- **The class-shaped namespace.** A class with only `@staticmethod`s and no state is a module in disguise. A class earns its keep by guarding an invariant over data.
- **Tests written after the refactor** that assert the new behavior instead of the old. The golden output is the test you had before you started.
- **Confusing length with the problem.** A 300-line script with pure functions and a `main()` can be healthy; a 40-line script that mutates six globals is not.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: a script whose test must run a file read, global setup, model fitting and printing in order. Right: a function average that takes a list and returns a number, so a test needs only the list.">
<defs><marker id="d015d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="22">Script: test needs the world</text>
<text class="s" x="270" y="22">Function: test needs a list</text>
<rect class="bx" x="20" y="38" width="200" height="30" rx="4"/><text class="mono s" x="120" y="58" text-anchor="middle">read a file</text>
<path class="ln" d="M120,68 V90" marker-end="url(#d015d)"/>
<rect class="bx" x="20" y="92" width="200" height="30" rx="4"/><text class="mono s" x="120" y="112" text-anchor="middle">set the globals</text>
<path class="ln" d="M120,122 V144" marker-end="url(#d015d)"/>
<rect class="bx" x="20" y="146" width="200" height="30" rx="4"/><text class="mono s" x="120" y="166" text-anchor="middle">fit the model</text>
<path class="ln" d="M120,176 V198" marker-end="url(#d015d)"/>
<rect class="bx" x="20" y="200" width="200" height="30" rx="4"/><text class="mono s" x="120" y="220" text-anchor="middle">print and save</text>
<text class="s wa" x="120" y="256" text-anchor="middle">one test = the whole run, in order</text>
<rect class="bxa" x="280" y="38" width="170" height="30" rx="4"/><text class="mono s" x="365" y="58" text-anchor="middle">[85, 90, 100]</text>
<path class="la" d="M365,68 V94" marker-end="url(#d015d)"/>
<rect class="bxa" x="280" y="96" width="170" height="40" rx="5"/><text class="mono s" x="365" y="121" text-anchor="middle">average(values)</text>
<path class="lo" d="M365,136 V162" marker-end="url(#d015d)"/>
<rect class="bxo" x="280" y="164" width="170" height="34" rx="5"/><text class="mono s ok" x="365" y="186" text-anchor="middle">91.666...</text>
<text class="s m" x="365" y="222" text-anchor="middle">no file, no order, no GPU</text>
<text class="s m" x="365" y="244" text-anchor="middle">one assert</text>
</svg>
<figcaption>The script forces a test through every step in order; a pure function can be called with one list and checked with one assert.</figcaption>
</figure>

---

## Deep reads

### Source 1: Wikipedia — Spaghetti code
**URL:** https://en.wikipedia.org/wiki/Spaghetti_code

- **Definition:** "Spaghetti code is computer source code with convoluted control flow, with statements directing program execution without structure, instead resembling cooked spaghetti, twisted and tangled. The code tends to be hard to understand or maintain."
- **Origin:** the term grew out of the structured-programming debate of the 1970s. Martin Hopkins wrote in 1972 that the point of removing `goto` was the hope that programs "will not look like a bowl of spaghetti."
- **The OO anti-pattern:** spaghetti code also describes object-oriented code written in a procedural style, "such as by creating classes whose methods are overly long and messy, or forsaking object-oriented concepts like polymorphism."
- Richard Hamming traced the image to early machine-code patching: jump to empty space, insert instructions, jump back, until "the control path of the program through storage soon took on the appearance of a can of spaghetti."

### Source 2: NIST / McCabe — cyclomatic complexity
**URL:** https://nvlpubs.nist.gov/nistpubs/legacy/sp/nistspecialpublication500-235.pdf

- "Cyclomatic complexity measures the amount of decision logic in a single software module." It is "based entirely on the structure of software's control flow graph."
- **Formula:** `v(G) = e - n + 2`, where `e` is edges and `n` is nodes. It equals the number of linearly independent paths through the module.
- **Counting shortcut:** with `p` binary decision predicates, `v(G) = p + 1`. Multiway decisions add one less than the number of outgoing edges.
- **Why it matters:** it "gives the number of recommended tests for software" and is used "to keep software reliable, testable, and manageable." The metric is independent of physical size: adding straight-line statements does not change it.

### Source 3: Collard — Coupling & Cohesion
**URL:** https://mlcollard.net/cpsc680f25/notes/Coupling-and-Cohesion.html

- **Cohesion** is the "degree of connectivity among the elements of a single module." Maximize internal interaction. Functional cohesion ("performs a single action or achieves a single goal") is superior; coincidental cohesion ("multiple, completely unrelated actions") is the worst.
- **Coupling** is the "dependency between elements." Minimize external interaction: loosely coupled modules are easier to comprehend, test, reuse and replace.
- **Common coupling** is global coupling: "All modules have read/write access to a global data block." The cost is that "to determine why a variable has a particular state, you have to examine all the modules," plus side effects and schema changes that ripple everywhere.
- **The ladder:** content coupling (worst), common, control, stamp, data, message (best). Data coupling passes "only required data"; message coupling uses a non-private format.
- **Tightly coupled:** "Change in one module leads to changes in other modules; difficult to test/reuse individual parts."

### Source 4: LearnPath — structuring code instead of spaghetti
**URL:** https://learnwithpath.com/blog/how-to-structure-code-instead-of-spaghetti

- **The definition to remember:** a script written top to bottom with no separation between input handling, business logic and output "has every line implicitly dependent on every other line. Change one variable near the top and you have to re-read the whole file to know what else broke."
- In the cohesion/coupling vocabulary: "A spaghetti script is ... a single unit with almost no cohesion ... glued together with maximum coupling (every part reaches directly into every other part's variables)."
- **The fix:** "draw boundaries around single responsibilities and keep the connections between them thin."
- **SRP:** a unit "should have only one reason to change." A `process_order` that validates, charges and emails has three reasons to change and should be three functions.
- **Two practical rules:** count branches, not lines (McCabe is a gut check); and make it work first, then restructure the working code.

### Source 5: Python Tutorial — Modules
**URL:** https://docs.python.org/3/tutorial/modules.html

- "Each module has its own private namespace, which is used as the global namespace by all functions defined in the module."
- "A module can contain executable statements as well as function definitions. These statements initialize the module. Python executes them only the first time it loads the module."
- **The guard:** running `python fibo.py` executes the module with `__name__` set to `"__main__"`. Adding `if __name__ == "__main__":` makes the file usable "as a script as well as an importable module," because the block "only runs if the module is executed as the 'main' file."
- **Reach:** "if you know what you are doing you can touch a module's global variables with the same notation used to refer to its functions, `modname.itemname`."

### Source 6: DataField — a grade script refactored

**URL:** https://datafield.dev/intro-cs-python/part-02/chapter-06/case-study-01.html

- The "blob" reads scores, computes averages, decides grades, prints, and computes class statistics in one top-to-bottom block.
- The letter-grade `if/elif` chain appears twice, once for students and once for the class average: "If he misses one? The individual grades and the class grade use different scales. That is a real bug waiting to happen."
- The refactor gives each piece one responsibility: `parse_scores`, `calculate_average`, `determine_grade`, `calculate_class_stats`, `print_report`, `main`.
- The payoff is stated as five changes: grading logic in one place, one responsibility per function, reusable functions, a `main()` that reads like the story, and tests that become possible.

## The single fact

A spaghetti script is not "a long script"; it is one unit with low cohesion and high coupling. The cure is boundaries: pure functions with explicit inputs and outputs, a thin `main` that does the I/O, a module that can be imported without running, and a test that can call one piece with plain data. Measure decisions per unit, not lines per file.

## Source list

1. `wikipedia-spaghetti-code.md` — definition, history, the OO anti-pattern
2. `nist-cyclomatic-complexity.md` — McCabe's metric, formula, counting shortcut, use for tests
3. `collard-coupling-cohesion.md` — cohesion and coupling types, common coupling, the ladder
4. `learnpath-structure-code.md` — the script definition, SRP, Rule of Three, branch counting
5. `python-modules.md` — module namespace, import-time execution, `__main__` guard
6. `datafield-grade-refactor.md` — the duplicated grade chain and the function-by-function refactor
