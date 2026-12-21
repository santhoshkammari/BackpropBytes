# 081 — Coroutines with async/await

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A coroutine is an object representing a computation that can be paused and resumed — it is created by a coroutine function (`async def`), which does not run when called but returns a coroutine object that must be awaited or run in an event loop. The two, often conflated as "coroutine", are a coroutine function (the `async def` definition) and a coroutine object (the thing returned by calling it). The `await` expression suspends execution of the coroutine until the awaited awaitable completes and returns the result; an awaitable is one of a native coroutine, a Task, or a Future (an object with `__await__`). Tasks are coroutines tied to the event loop, created by `asyncio.create_task()`, and scheduled automatically — they pause between awaits so that other coroutines can run, whereas awaiting a bare coroutine is the same as calling a regular function and does not cede control. When a coroutine function is called without being awaited and without being scheduled as a task, asyncio emits a `RuntimeWarning: coroutine 'test' was never awaited`.

---

## Deep reads

### Source 1: Real Python — coroutine definition
**URL:** https://realpython.com/ref/glossary/coroutine/
**Author:** Real Python

- "In Python, a coroutine is an object representing a computation that can be paused and resumed. Coroutines can be entered, exited, and resumed at many different points. It's the object you get when you call a coroutine function."
- "To execute the code in a coroutine, you need to `await` it or run it in an event loop."
- Example: `async def greet(name): print(f'Hello, {name}!'); await asyncio.sleep(1); print(f'How are you?')`. Calling `greet('Pythonista')` creates the object; `main` awaits it.

<figure class="dg">
<svg viewBox="0 0 480 410" role="img" aria-label="Life of greet('Pythonista'): the call makes a coroutine object and runs no code. If never awaited, a RuntimeWarning. When awaited it runs and prints Hello, suspends at await asyncio.sleep(1) with its locals kept, resumes 1 second later, prints How are you, and is done."><title>Life of greet('Pythonista'): the call makes a coroutine object and runs no code. If never awaited, a RuntimeWarning. When awaited it runs and prints Hello, suspends at await asyncio.sleep(1) with its locals kept, resumes 1 second later, prints How are you, and is done.</title><desc>Calling a coroutine function only builds the object; the code runs when it is awaited, and it can pause and resume in the middle.</desc>
<defs><marker id="d104a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="14" width="250" height="34" rx="5"/><text class="mono" x="145" y="36" text-anchor="middle">greet('Pythonista')</text>
<path class="ln" d="M145,48 V74" marker-end="url(#d104a)"/><text class="s m" x="153" y="66">call</text>
<rect class="bx" x="20" y="76" width="250" height="44" rx="5"/><text x="145" y="95" text-anchor="middle">coroutine object</text><text class="s m" x="145" y="112" text-anchor="middle">no code has run</text>
<path class="ln dash" d="M270,98 H298" marker-end="url(#d104a)"/>
<rect class="bxw" x="300" y="76" width="170" height="44" rx="5"/><text class="s" x="385" y="95" text-anchor="middle">never awaited:</text><text class="s wa mono" x="385" y="112" text-anchor="middle">RuntimeWarning</text>
<path class="ln" d="M145,120 V146" marker-end="url(#d104a)"/><text class="s m" x="153" y="138">await / event loop</text>
<rect class="bxa" x="20" y="148" width="250" height="44" rx="5"/><text x="145" y="167" text-anchor="middle">running</text><text class="s" x="145" y="184" text-anchor="middle">prints Hello, Pythonista!</text>
<path class="ln" d="M145,192 V218" marker-end="url(#d104a)"/><text class="s mono" x="153" y="210">await asyncio.sleep(1)</text>
<rect class="bx dash" x="20" y="220" width="250" height="44" rx="5"/><text x="145" y="239" text-anchor="middle">suspended</text><text class="s m" x="145" y="256" text-anchor="middle">locals kept; loop runs others</text>
<path class="ln" d="M145,264 V290" marker-end="url(#d104a)"/><text class="s m" x="153" y="282">1 s later</text>
<rect class="bxa" x="20" y="292" width="250" height="44" rx="5"/><text x="145" y="311" text-anchor="middle">resumed</text><text class="s" x="145" y="328" text-anchor="middle">prints How are you?</text>
<path class="ln" d="M145,336 V362" marker-end="url(#d104a)"/>
<rect class="bxo" x="20" y="364" width="250" height="34" rx="5"/><text x="145" y="386" text-anchor="middle">done</text>
</svg>
<figcaption>Calling a coroutine function only builds the object; the code runs when it is awaited, and it can pause and resume in the middle.</figcaption>
</figure>

### Source 2: DataCamp — asyncio tutorial for beginners
**URL:** https://www.datacamp.com/tutorial/asyncio-introduction
**Author:** DataCamp

- "A coroutine is a special function that can give up control to its caller without losing its state. A coroutine is a consumer and an extension of a generator. One of their big benefits over threads is that they don't use very much memory to execute."
- "A coroutine is a special function that can give up control to its caller without losing its state."
- "Note that when you call a coroutine function, it doesn't actually execute. Instead it will return a coroutine object that you can pass to the event loop to have it executed either immediately or later on."
- "A future is basically an object that represents the result of work that hasn't completed. Your event loop can watch future objects and wait for them to finish. When a future finishes, it is set to done."
- "The last piece of information I want to mention is the Task. A Task is a wrapper for a coroutine and a subclass of Future."

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Awaitable types: anything with __await__. A native coroutine from async def, a Future whose result is set later, and a generator-based coroutine from types.coroutine are awaitables. Task is a subclass of Future and wraps a coroutine."><title>Awaitable types: anything with __await__. A native coroutine from async def, a Future whose result is set later, and a generator-based coroutine from types.coroutine are awaitables. Task is a subclass of Future and wraps a coroutine.</title><desc>await takes anything with __await__; a Task is a Future that drives a coroutine.</desc>
<defs><marker id="d104b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="120" y="14" width="240" height="44" rx="6"/><text x="240" y="33" text-anchor="middle">awaitable</text><text class="s m mono" x="240" y="50" text-anchor="middle">has __await__</text>
<path class="ln" d="M85,100 L160,60" marker-end="url(#d104b)"/>
<path class="ln" d="M240,100 V60" marker-end="url(#d104b)"/>
<path class="ln" d="M395,100 L320,60" marker-end="url(#d104b)"/>
<rect class="bx" x="20" y="100" width="130" height="46" rx="5"/><text x="85" y="119" text-anchor="middle">coroutine</text><text class="s m" x="85" y="136" text-anchor="middle">from async def</text>
<rect class="bx" x="175" y="100" width="130" height="46" rx="5"/><text x="240" y="119" text-anchor="middle">Future</text><text class="s m" x="240" y="136" text-anchor="middle">result set later</text>
<rect class="bx" x="330" y="100" width="130" height="46" rx="5"/><text class="s" x="395" y="119" text-anchor="middle">generator-based</text><text class="s m mono" x="395" y="136" text-anchor="middle">types.coroutine</text>
<path class="ln" d="M240,176 V148" marker-end="url(#d104b)"/>
<rect class="bxo" x="175" y="176" width="130" height="46" rx="5"/><text x="240" y="195" text-anchor="middle">Task</text><text class="s m" x="240" y="212" text-anchor="middle">runs a coroutine</text>
<path class="ln dash" d="M175,199 H85 V148" marker-end="url(#d104b)"/><text class="s m" x="130" y="192" text-anchor="middle">wraps</text>
<text class="s m" x="20" y="250">Solid arrow = is a kind of; dashed = wraps.</text>
</svg>
<figcaption>await takes anything with __await__; a Task is a Future that drives a coroutine.</figcaption>
</figure>

- One of their big benefits over threads is that they don't use very much memory to execute."
- The event loop: "An event loop basically waits for something to happen and then acts on the event. It is responsible for handling such things as I/O and system events."

### Source 3: PEP 492 — coroutines with async and await syntax
**URL:** https://peps.python.org/pep-0492/
**Author:** Python core (Victor Stinner, Yury Selivanov)

- "It is proposed to make coroutines a proper standalone concept in Python, and introduce new supporting syntax. The ultimate goal is to help establish a common, easily approachable, mental model of asynchronous programming in Python."
- "This PEP assumes that the asynchronous tasks are scheduled and coordinated by an Event Loop similar to that of stdlib module `asyncio.events.AbstractEventLoop`."
- "The following new `await` expression is used to obtain a result of coroutine execution: `async def read_data(db): data = await db.fetch('SELECT ...')`"
- "`await`, similarly to yield from, suspends execution of `read_data` coroutine until `db.fetch` awaitable completes and returns the result data."
- "`await` only accepts an awaitable, which can be one of: a native coroutine object returned from a native coroutine function; a generator-based coroutine object returned from a function decorated with `types.coroutine()`; an object with an `__await__` method returning an iterator."
- "Since, internally, coroutines are a special kind of generators, every `await` is suspended by a `yield` somewhere down the chain of `await` calls."

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="The await chain: the Task awaits read_data, which awaits db.fetch, which awaits an awaitable's __await__, which yields. The yield pauses every frame up to the event loop; later send resumes them down the chain."><title>The await chain: the Task awaits read_data, which awaits db.fetch, which awaits an awaitable's __await__, which yields. The yield pauses every frame up to the event loop; later send resumes them down the chain.</title><desc>Only the bottom of the chain really yields; every await above it pauses with it and resumes with it.</desc>
<defs><marker id="d104c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d104d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="40" y="14" width="220" height="42" rx="5"/><text x="150" y="40" text-anchor="middle">Task (event loop)</text>
<path class="ln" d="M150,56 V84" marker-end="url(#d104c)"/><text class="s ac" x="158" y="74">await</text>
<rect class="bxa" x="40" y="86" width="220" height="42" rx="5"/><text class="mono" x="150" y="112" text-anchor="middle">read_data(db)</text>
<path class="ln" d="M150,128 V156" marker-end="url(#d104c)"/><text class="s ac" x="158" y="146">await</text>
<rect class="bxa" x="40" y="158" width="220" height="42" rx="5"/><text class="s mono" x="150" y="184" text-anchor="middle">db.fetch('SELECT ...')</text>
<path class="ln" d="M150,200 V228" marker-end="url(#d104c)"/><text class="s ac" x="158" y="218">await</text>
<rect class="bxa" x="40" y="230" width="220" height="42" rx="5"/><text class="s mono" x="150" y="256" text-anchor="middle">awaitable.__await__()</text>
<path class="ln" d="M150,272 V294" marker-end="url(#d104c)"/>
<rect class="bx dash" x="40" y="296" width="220" height="42" rx="5"/><text class="s" x="150" y="322" text-anchor="middle">yield: suspend point</text>
<path class="ln dash" d="M262,326 H330 V30 H262" marker-end="url(#d104c)"/>
<path class="la" d="M262,48 H300 V306 H262" marker-end="url(#d104d)"/>
<text class="s" x="340" y="110">dashed: yield</text><text class="s m" x="340" y="128">pauses every</text><text class="s m" x="340" y="146">frame up to</text><text class="s m" x="340" y="164">the loop</text>
<text class="s ac" x="340" y="220">solid: .send()</text><text class="s m" x="340" y="238">resumes them</text><text class="s m" x="340" y="256">down the chain</text>
</svg>
<figcaption>Only the bottom of the chain really yields; every await above it pauses with it and resumes with it.</figcaption>
</figure>

- "To enable this behavior for coroutines, a new magic method called `__await__` is added."

## The single fact

A coroutine is a paused-and-resumed computation object created by `async def` and executed by `await` or the event loop; `await` suspends until an awaitable completes, and the awaitable types are coroutine, Task, and Future — tasks pause between awaits so other coroutines run, bare coroutines do not.

## Source list

1. `realpython-glossary.md` — the coroutine definition, coroutine function vs object
2. `datacamp-tutorial.md` — beginner vocabulary: event loop, coroutine, future, task
3. `pep492.md` — the formal await expression, the awaitable protocol `__await__`
