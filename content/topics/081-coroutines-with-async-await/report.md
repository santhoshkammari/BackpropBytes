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

### Source 2: DataCamp — asyncio tutorial for beginners
**URL:** https://www.datacamp.com/tutorial/asyncio-introduction
**Author:** DataCamp

- "A coroutine is a special function that can give up control to its caller without losing its state. A coroutine is a consumer and an extension of a generator. One of their big benefits over threads is that they don't use very much memory to execute."
- "A coroutine is a special function that can give up control to its caller without losing its state."
- "Note that when you call a coroutine function, it doesn't actually execute. Instead it will return a coroutine object that you can pass to the event loop to have it executed either immediately or later on."
- "A future is basically an object that represents the result of work that hasn't completed. Your event loop can watch future objects and wait for them to finish. When a future finishes, it is set to done."
- "The last piece of information I want to mention is the Task. A Task is a wrapper for a coroutine and a subclass of Future."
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
- "To enable this behavior for coroutines, a new magic method called `__await__` is added."

## The single fact

A coroutine is a paused-and-resumed computation object created by `async def` and executed by `await` or the event loop; `await` suspends until an awaitable completes, and the awaitable types are coroutine, Task, and Future — tasks pause between awaits so other coroutines run, bare coroutines do not.

## Source list

1. `realpython-glossary.md` — the coroutine definition, coroutine function vs object
2. `datacamp-tutorial.md` — beginner vocabulary: event loop, coroutine, future, task
3. `pep492.md` — the formal await expression, the awaitable protocol `__await__`
