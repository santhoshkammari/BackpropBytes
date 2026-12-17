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

## The single fact

Composition is the builder's tool: you own the design, so you compose components and inject dependencies via `Protocol` shapes instead of forcing subclassing into your public API. The template pattern (inheritance from a framework) is the default trap; dataclass + Protocol + DI is the escape. The tradeoff: more verbose wiring, more readable and testable code.

## Source list

1. `redowan-template.md` — escaping the template pattern: ABC + concrete → dataclass + Protocol + DI
2. `textbookofpython-building.md` — composition over inheritance, the is-a test, mixins
3. `softwarepatterns-building.md` — the composition questions, decision checklist, the Reporter example
