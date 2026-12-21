# 055 — Composition: When You're Building Your Own Thing

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Composition is the builder's default: build small classes that each do one thing, then wire them together by passing objects in. Its signature is the dependency-injection refactoring: framework inheritance (`class X(FrameworkBase)`) → dataclass + `Protocol` + injected components. The call site decides: `report = Reporter(loader=..., formatter=..., destination=...)`.

---

## Deep reads

### Source 1: Redowan's Reflections — escaping the template pattern
**URL:** https://rednafi.com/python/escape-template-pattern/
**Author:** Redowan Abdel-Rahman, Redowan's Reflections

- The infectious template pattern: an ABC with abstract methods + concrete methods that depend on implementation. "Users then utilize the concrete methods defined in the ABC class. The API is defined by what the user must implement."
- The webhook example: `BaseWebhook(ABC)` with `@abstractmethod get_message`/`get_url` and concrete `send()` — users inherit and implement, then call `webhook.send()`.
- **Refactoring to composition:** "We'll refactor the code... to take advantage of composition and structural subtyping."
- `typing.Protocol` formalizes the shape. "The type checker will ensure that they conform to the defined protocols. Notice that neither of the components inherits from the protocol classes."
- The `Webhook` dataclass: `Webhook(message, retriever, dispatcher)` — "a final dataclass that takes instances of the Message, Retriever, and Dispatcher classes in the constructor... we're using the protocol classes instead of the concrete ones."
- "**You own the design:** 'We've completely eliminated subclassing from our public API. Injecting dependencies in this manner is also known as the strategy pattern.'"
- Explicitness: "You'll have to be explicit about where a method is coming from when calling it... No 'goose chase program flow.'"
- Tradeoffs: composition is more verbose on wiring ("crafting the code together will be more complex"), but "you get a more readable and testable design substrate."

<figure class="dg">
<svg viewBox="0 0 480 352" role="img" aria-label="Before: a user class inherits BaseWebhook, an abstract base with abstract get_message and get_url and a concrete send. After: a Webhook dataclass receives message, retriever and dispatcher objects in its constructor; each only matches a Protocol shape and inherits nothing."><title>Before: a user class inherits BaseWebhook, an abstract base with abstract get_message and get_url and a concrete send. After: a Webhook dataclass receives message, retriever and dispatcher objects in its constructor; each only matches a Protocol shape and inherits nothing.</title><desc>The template pattern makes users subclass the base; the refactor passes small parts into a dataclass, and each part only has to match a Protocol.</desc>
<defs><marker id="d081a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d081b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Before: template pattern</text>
<rect class="bxw" x="20" y="34" width="220" height="82" rx="5"/>
<text x="130" y="54" text-anchor="middle">BaseWebhook(ABC)</text>
<text class="s mono" x="32" y="74">get_message() abstract</text>
<text class="s mono" x="32" y="90">get_url()     abstract</text>
<text class="s mono" x="32" y="106">send()        concrete</text>
<rect class="bx" x="300" y="50" width="160" height="48" rx="5"/><text x="380" y="70" text-anchor="middle">UserWebhook</text><text class="s m" x="380" y="88" text-anchor="middle">fills both</text>
<path class="lw" d="M300,74 H243" marker-end="url(#d081a)"/><text class="s wa" x="271" y="66" text-anchor="middle">is a</text>
<text class="s m" x="20" y="138">user calls send(); base calls back into the subclass</text>
<path class="gr" d="M20,152 H460"/>
<text class="h" x="20" y="178">After: dataclass + Protocol + DI</text>
<rect class="bxa" x="20" y="190" width="440" height="40" rx="5"/><text x="240" y="215" text-anchor="middle">Webhook(message, retriever, dispatcher)</text>
<rect class="bxo" x="20" y="270" width="130" height="44" rx="5"/><text x="85" y="289" text-anchor="middle">Message</text><text class="s m" x="85" y="306" text-anchor="middle">shape only</text>
<rect class="bxo" x="175" y="270" width="130" height="44" rx="5"/><text x="240" y="289" text-anchor="middle">Retriever</text><text class="s m" x="240" y="306" text-anchor="middle">shape only</text>
<rect class="bxo" x="330" y="270" width="130" height="44" rx="5"/><text x="395" y="289" text-anchor="middle">Dispatcher</text><text class="s m" x="395" y="306" text-anchor="middle">shape only</text>
<path class="la" d="M85,270 V233" marker-end="url(#d081b)"/><path class="la" d="M240,270 V233" marker-end="url(#d081b)"/><path class="la" d="M395,270 V233" marker-end="url(#d081b)"/>
<text class="s ac" x="162" y="256" text-anchor="middle">passed in</text>
<text class="s m" x="240" y="338" text-anchor="middle">no subclassing in the public API</text>
</svg>
<figcaption>The template pattern makes users subclass the base; the refactor passes small parts into a dataclass, and each part only has to match a Protocol.</figcaption>
</figure>

### Source 2: Textbook of Python — composition over inheritance
**URL:** https://www.textbookofpython.com/chapter/inheritance.html
**Author:** Textbook of Python

- "Inheritance models 'is-a' relationships. But not every relationship is 'is-a.' A car has an engine — it is not a kind of engine. A hospital has patients — it is not a kind of patient."
- "Composition means giving an object an attribute that is itself another object." The `Car`/`Engine` example: "If you later need an electric motor instead of a petrol engine, you swap the component — no inheritance hierarchy needs restructuring."
- "A practical rule of thumb: use inheritance when the child genuinely is a specialised version of the parent and will be used wherever the parent is expected. Use composition for everything else. Most of the time, composition is the right choice."
- **The is-a test:** "can you say 'X is a Y' and have it make sense? A `SavingsAccount` is a `BankAccount` — that works. A `Hospital` is a `Patient` — that is nonsensical."
- Mixins: "a small class designed to be inherited alongside other classes, adding a specific piece of functionality without being a standalone base class."

### Source 3: Software Patterns Lexicon — the composition questions
**URL:** https://softwarepatternslexicon.com/python/principles-of-object-oriented-design/composition-over-inheritance/
**Author:** Software Patterns Lexicon

- "Composition over inheritance is the design guideline that says: prefer building objects out of smaller collaborators instead of creating deep class hierarchies."
- "Inheritance asks: 'What kind of thing is this?' ↔ Composition asks: 'What capabilities does this object need?'"
- Composition structure: `report = Reporter(loader=CsvLoader(path), formatter=MarkdownFormatter(), destination=EmailDestination(client))`.
- **The decision checklist for composition:** "Can this behavior be represented as a function?", "Can this responsibility be delegated to a small object?", "Can a `Protocol` describe what the client needs?", "Can the component be passed into the constructor?", "Would a fake implementation make testing easier?", "Are there multiple independent dimensions of variation?"
- "Use composition when behavior needs to vary independently, runtime swapping is useful, testing requires replacing dependencies, you are tempted to create many subclasses for combinations of features, the relationship is 'uses-a' rather than 'is-a'."

<figure class="dg">
<svg viewBox="0 0 500 290" role="img" aria-label="The call site builds CsvLoader with a path, MarkdownFormatter, and EmailDestination with a client, and passes them as loader, formatter and destination into Reporter. In a test, a fake loader can be passed instead."><title>The call site builds CsvLoader with a path, MarkdownFormatter, and EmailDestination with a client, and passes them as loader, formatter and destination into Reporter. In a test, a fake loader can be passed instead.</title><desc>Reporter never builds its own parts; the call site chooses them, so a test can pass a fake in place of the real loader.</desc>
<defs><marker id="d081c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d081d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">The call site wires the parts</text>
<rect class="bxo" x="10" y="40" width="152" height="46" rx="5"/><text class="s" x="86" y="60" text-anchor="middle">CsvLoader</text><text class="s mono m" x="86" y="77" text-anchor="middle">(path)</text>
<rect class="bxo" x="174" y="40" width="152" height="46" rx="5"/><text class="s" x="250" y="60" text-anchor="middle">MarkdownFormatter</text><text class="s mono m" x="250" y="77" text-anchor="middle">()</text>
<rect class="bxo" x="338" y="40" width="152" height="46" rx="5"/><text class="s" x="414" y="60" text-anchor="middle">EmailDestination</text><text class="s mono m" x="414" y="77" text-anchor="middle">(client)</text>
<path class="la" d="M86,86 V148" marker-end="url(#d081c)"/><path class="la" d="M250,86 V148" marker-end="url(#d081c)"/><path class="la" d="M414,86 V148" marker-end="url(#d081c)"/>
<text class="s mono ac" x="80" y="122" text-anchor="end">loader=</text>
<text class="s mono ac" x="244" y="122" text-anchor="end">formatter=</text>
<text class="s mono ac" x="408" y="122" text-anchor="end">destination=</text>
<rect class="bxa" x="10" y="150" width="480" height="44" rx="5"/><text x="250" y="177" text-anchor="middle">Reporter(loader, formatter, destination)</text>
<rect class="bx dash" x="10" y="234" width="152" height="40" rx="5"/><text class="s" x="86" y="258" text-anchor="middle">fake loader</text>
<path class="ln dash" d="M86,234 V197" marker-end="url(#d081d)"/>
<text class="s m" x="176" y="252">in a test: swap one part,</text>
<text class="s m" x="176" y="268">Reporter code unchanged</text>
</svg>
<figcaption>Reporter never builds its own parts; the call site chooses them, so a test can pass a fake in place of the real loader.</figcaption>
</figure>

## The single fact

Composition is the builder's tool: you own the design, so you compose components and inject dependencies via `Protocol` shapes instead of forcing subclassing into your public API. The template pattern (inheritance from a framework) is the default trap; dataclass + Protocol + DI is the escape. The tradeoff: more verbose wiring, more readable and testable code.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="With 3 loaders, 3 formatters and 3 destinations, one subclass per combination needs 3 times 3 times 3 equals 27 classes; composition needs 3 plus 3 plus 3 equals 9 small classes. Adding one more formatter adds 9 subclasses but only 1 small class."><title>With 3 loaders, 3 formatters and 3 destinations, one subclass per combination needs 3 times 3 times 3 equals 27 classes; composition needs 3 plus 3 plus 3 equals 9 small classes. Adding one more formatter adds 9 subclasses but only 1 small class.</title><desc>Independent choices multiply as subclasses but only add up as composed parts.</desc>
<text class="h" x="120" y="22" text-anchor="middle">Subclass per combo</text>
<text class="h" x="360" y="22" text-anchor="middle">Compose parts</text>
<rect class="bxw" x="22" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="44" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="66" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="88" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="110" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="132" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="154" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="176" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="198" y="40" width="18" height="18" rx="2"/>
<rect class="bxw" x="22" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="44" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="66" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="88" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="110" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="132" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="154" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="176" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="198" y="62" width="18" height="18" rx="2"/>
<rect class="bxw" x="22" y="84" width="18" height="18" rx="2"/>
<rect class="bxw" x="44" y="84" width="18" height="18" rx="2"/>
<rect class="bxw" x="66" y="84" width="18" height="18" rx="2"/>
<rect class="bxw" x="88" y="84" width="18" height="18" rx="2"/>
<rect class="bxw" x="110" y="84" width="18" height="18" rx="2"/>
<rect class="bxw" x="132" y="84" width="18" height="18" rx="2"/>
<rect class="bxw" x="154" y="84" width="18" height="18" rx="2"/>
<rect class="bxw" x="176" y="84" width="18" height="18" rx="2"/>
<rect class="bxw" x="198" y="84" width="18" height="18" rx="2"/>
<text class="s m" x="292" y="38" text-anchor="middle">load</text>
<rect class="bxo" x="264" y="46" width="56" height="18" rx="2"/>
<rect class="bxo" x="264" y="68" width="56" height="18" rx="2"/>
<rect class="bxo" x="264" y="90" width="56" height="18" rx="2"/>
<text class="s m" x="360" y="38" text-anchor="middle">format</text>
<rect class="bxo" x="332" y="46" width="56" height="18" rx="2"/>
<rect class="bxo" x="332" y="68" width="56" height="18" rx="2"/>
<rect class="bxo" x="332" y="90" width="56" height="18" rx="2"/>
<text class="s m" x="428" y="38" text-anchor="middle">send</text>
<rect class="bxo" x="400" y="46" width="56" height="18" rx="2"/>
<rect class="bxo" x="400" y="68" width="56" height="18" rx="2"/>
<rect class="bxo" x="400" y="90" width="56" height="18" rx="2"/>
<path class="gr" d="M240,10 V140"/>
<text class="wa" x="120" y="132" text-anchor="middle">3 × 3 × 3 = 27</text>
<text class="ok" x="360" y="132" text-anchor="middle">3 + 3 + 3 = 9</text>
<text class="s m" x="240" y="170" text-anchor="middle">Add one more formatter:</text>
<text class="wa" x="120" y="198" text-anchor="middle">27 → 36 (+9)</text>
<text class="ok" x="360" y="198" text-anchor="middle">9 → 10 (+1)</text>
</svg>
<figcaption>Independent choices multiply as subclasses but only add up as composed parts.</figcaption>
</figure>

## Source list

1. `redowan-template.md` — escaping the template pattern: ABC + concrete → dataclass + Protocol + DI
2. `textbookofpython-building.md` — composition over inheritance, the is-a test, mixins
3. `softwarepatterns-building.md` — the composition questions, decision checklist, the Reporter example
