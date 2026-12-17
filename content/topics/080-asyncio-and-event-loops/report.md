# 080 — asyncio and event loops

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The event loop is the heart of asyncio: it holds a collection of jobs, takes one and invokes it, then selects another job from its pool when that one pauses or completes. It rests when there are no jobs pending, and returns when I/O completes or timers expire. A coroutine function (`async def`) does not run when called — it creates a coroutine object that must be awaited or scheduled. Tasks are coroutines tied to an event loop, and creating a task automatically schedules it. The critical rule: awaiting a bare coroutine does not hand control back to the event loop — that behaves like calling a regular, synchronous Python function — so `await create_task(...)` is required to cede control, otherwise a single coroutine can monopolize the loop; `asyncio.run(main(), debug=True)` detects coroutines that monopolize for 100ms or longer. Internals: when asyncio awaits a socket, the socket is registered with the OS `select` in `rlist`/`wlist`, the loop calls `select` and waits, when a socket is ready the future tied to it is set to done, the task's callback resumes the coroutine via `.send()`.

---

## Deep reads

### Source 1: Python docs — conceptual overview of asyncio
**URL:** https://docs.python.org/3/howto/a-conceptual-overview-of-asyncio.html
**Author:** Python Documentation

- "Everything in asyncio happens relative to the event loop. It's the star of the show, but prefers to work behind the scenes, managing and coordinating resources."
- "The event loop contains a collection of jobs to be run. Some jobs are added directly by you, and some indirectly by asyncio. The event loop takes a job from its backlog of work and invokes it (or gives it control)... Once it pauses or completes, it returns control to the event loop. The event loop will then select another job from its pool and invoke it."
- "If there are no more jobs pending execution, the event loop is smart enough to rest and avoid needlessly wasting CPU cycles, and will come back when there's more work to be done, such as when I/O operations complete or timers expire."
- "Effective execution relies on jobs sharing well and cooperating; a greedy job could hog control and leave the other jobs to starve."
- "async def makes a function an asynchronous function (or coroutine function). Calling it creates and returns a coroutine object... Calling the async function does not execute the print statement. The terms 'coroutine function' and 'coroutine object' are often conflated as coroutine."
- "Roughly speaking, tasks are coroutines (not coroutine functions) tied to an event loop. A task also maintains a list of callback functions... Creating a task automatically schedules it for execution."
- "It's important to be aware that the task itself is not added to the event loop, only a callback to the task is. This matters if the task object you created is garbage collected before it's called by the event loop."
- "Unlike tasks, awaiting a coroutine does not hand control back to the event loop! ... The behavior of `await coroutine` is effectively the same as invoking a regular, synchronous Python function."
- "That example highlights how using only `await coroutine` could unintentionally hog control from other tasks and effectively stall the event loop. asyncio.run() can help you detect such occurrences via the debug=True flag... it will log any coroutines that monopolize execution for 100ms or longer."

### Source 2: Python docs — coroutines and tasks
**URL:** https://docs.python.org/3/library/asyncio-task.html
**Author:** Python Documentation

- "Coroutines declared with the async/await syntax is the preferred way of writing asyncio applications."
- "Note that simply calling a coroutine will not schedule it to be executed: main() returns a coroutine object."
- Three ways to run coroutines:
  1. `asyncio.run()` — the top-level entry point.
  2. Awaiting on a coroutine — sequential execution.
  3. `asyncio.create_task()` — concurrent execution as Tasks: "Note that expected output now shows that the snippet runs 1 second faster than before."
- "The asyncio.TaskGroup class provides a more modern alternative to create_task(): `async with asyncio.TaskGroup() as tg: task1 = tg.create_task(...)`."
- Awaitables: "There are three main types of awaitable objects: coroutines, Tasks, and Futures."
- "A Future is a special low-level awaitable object that represents an eventual result of an asynchronous operation... Normally there is no need to create Future objects at the application level code."
- "Important: In this documentation the term 'coroutine' can be used for two closely related concepts: a coroutine function: an async def function; a coroutine object: an object returned by calling a coroutine function."
- RuntimeWarning: "When a coroutine function is called, but not awaited... asyncio will emit a RuntimeWarning: coroutine 'test' was never awaited."

### Source 3: Tusamma Sal Sabil — asyncio internals
**URL:** https://medium.com/@tssovi/how-does-asyncio-works-f5386316b7fa
**Author:** Tusamma Sal Sabil

- "An event loop is a loop that can register tasks to be executed, execute them, delay or even cancel them... The event loop will run the function. When this function encounters the IO operation, the event loop will suspend this function to run another function. When the first function completes IO operation, this function will continue."
- "The IO part of the event loop is built upon a single crucial function called `select`. Select is a blocking function, implemented by the operating system underneath, that allows waiting on sockets for incoming or outgoing data."
- "If its `.send()` buffer is full, or the `.recv()` buffer is empty, the socket is registered to the `select` function (by simply adding it to one of the lists, `rlist` for `recv` and `wlist` for `send`) and the appropriate function `await`s a newly created `future` object, tied to that socket."
- "When all available tasks are waiting for futures, the event loop calls `select` and waits. When one of the sockets has incoming data, or its `send` buffer drained up, asyncio checks for the future object tied to that socket, and sets it to done."
- "The future is set to done, the task that added itself before with `add_done_callback()` rises up back to life, and calls `.send()` on the coroutine which resumes the inner-most coroutine (because of the `await` chain)."
- Tasks: "`Task is a subclass of Future` and can be created using: `asyncio.create_task()` accepts coroutines and wraps them as tasks. `loop.create_task()` only accepts coroutines. `asyncio.ensure_future()` accepts futures, coroutines and any awaitable objects."
- "In summary, asyncio uses generator capabilities, that allow pausing and resuming functions. It uses `yield from` capabilities... in order to halt function execution while it's waiting for IO to complete (by using the OS `select` function). And the best of all? While one function is paused, another may run and interleave."

## The single fact

asyncio is the event loop: it runs jobs until they pause, then runs another; coroutine functions create coroutine objects that must be awaited or scheduled as tasks; awaiting a bare coroutine does not yield to the loop, so tasks are needed to cede control; the loop's IO is built on `select`, where ready sockets set futures that wake tasks that resume coroutines.

## Source list

1. `python-docs-conceptual.md` — event loop as orchestrator, coroutine function vs object, tasks, awaiting rule, debug mode
2. `python-docs-tasks.md` — asyncio.run, create_task, TaskGroup, awaitables, futures, never-awaited warning
3. `tusamma-asyncio-internals.md` — select-based IO, future/task coroutine integration, task creation methods
