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

<figure class="dg">
<svg viewBox="0 0 480 284" role="img" aria-label="The event loop takes one ready job and runs it until it pauses at an await or completes. A paused job waits on I/O or a timer. With nothing ready, the loop rests in select until the OS reports a socket ready, then the waiting job is resumed into the ready queue."><title>The event loop takes one ready job and runs it until it pauses at an await or completes. A paused job waits on I/O or a timer. With nothing ready, the loop rests in select until the OS reports a socket ready, then the waiting job is resumed into the ready queue.</title><desc>One job runs at a time; a job gives control back only when it pauses, and the loop sleeps in select() when nothing is ready.</desc>
<defs><marker id="d103a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d103b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="32">ready jobs</text>
<rect class="bx" x="20" y="40" width="200" height="50" rx="5"/>
<rect class="bxa" x="34" y="52" width="50" height="26" rx="3"/><text class="s" x="59" y="69" text-anchor="middle">A</text>
<rect class="bxa" x="96" y="52" width="50" height="26" rx="3"/><text class="s" x="121" y="69" text-anchor="middle">B</text>
<rect class="bxa" x="158" y="52" width="50" height="26" rx="3"/><text class="s" x="183" y="69" text-anchor="middle">C</text>
<path class="la" d="M220,65 H288" marker-end="url(#d103b)"/><text class="s m" x="254" y="56" text-anchor="middle">take one</text>
<rect class="bxa" x="290" y="40" width="170" height="50" rx="5"/><text x="375" y="61" text-anchor="middle">run one job</text><text class="s m" x="375" y="79" text-anchor="middle">it has control</text>
<path class="la" d="M375,90 V128" marker-end="url(#d103b)"/>
<rect class="bx" x="290" y="130" width="170" height="50" rx="5"/><text class="s" x="375" y="151" text-anchor="middle">pauses at await</text><text class="s m" x="375" y="169" text-anchor="middle">or completes</text>
<path class="ln" d="M290,155 H222" marker-end="url(#d103a)"/><text class="s m" x="256" y="146" text-anchor="middle">paused</text>
<rect class="bx dash" x="20" y="130" width="200" height="50" rx="5"/><text x="120" y="151" text-anchor="middle">waiting jobs</text><text class="s m" x="120" y="169" text-anchor="middle">on I/O or a timer</text>
<path class="ln" d="M120,130 V92" marker-end="url(#d103a)"/><text class="s m" x="128" y="116">resumed</text>
<path class="ln dash" d="M375,180 V218" marker-end="url(#d103a)"/><text class="s m" x="383" y="203">no job ready</text>
<rect class="bx" x="270" y="220" width="190" height="50" rx="5"/><text class="s" x="365" y="240" text-anchor="middle">nothing ready:</text><text class="s" x="365" y="258" text-anchor="middle">loop rests in select()</text>
<path class="ln" d="M270,245 H120 V182" marker-end="url(#d103a)"/><text class="s m" x="195" y="238" text-anchor="middle">OS: ready</text>
</svg>
<figcaption>One job runs at a time; a job gives control back only when it pauses, and the loop sleeps in select() when nothing is ready.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 228" role="img" aria-label="Timeline of the docs example with a 1 second and a 2 second sleep. Awaiting them one after the other takes 3 seconds. Making both tasks first lets them sleep at the same time, so it takes 2 seconds."><title>Timeline of the docs example with a 1 second and a 2 second sleep. Awaiting them one after the other takes 3 seconds. Making both tasks first lets them sleep at the same time, so it takes 2 seconds.</title><desc>Two awaits in a row add their sleeps; two tasks sleep at the same time, so the run is 1 s shorter.</desc>
<text class="h" x="20" y="22">await one, then the other</text><text class="s wa" x="460" y="22" text-anchor="end">total 3 s</text>
<text class="s" x="20" y="47">1 s job</text><rect class="bxa" x="100" y="32" width="120" height="22"/><text class="s" x="160" y="47" text-anchor="middle">hello</text>
<text class="s" x="20" y="75">2 s job</text><rect class="bxa" x="220" y="60" width="240" height="22"/><text class="s" x="340" y="75" text-anchor="middle">world</text>
<text class="h" x="20" y="112">create_task both, then await</text><text class="s ok" x="460" y="112" text-anchor="end">total 2 s</text>
<text class="s" x="20" y="137">1 s job</text><rect class="bxo" x="100" y="122" width="120" height="22"/><text class="s" x="160" y="137" text-anchor="middle">hello</text>
<text class="s" x="20" y="165">2 s job</text><rect class="bxo" x="100" y="150" width="240" height="22"/><text class="s" x="220" y="165" text-anchor="middle">world</text>
<path class="ln" d="M100,196 H460 M100,192 V200 M220,192 V200 M340,192 V200 M460,192 V200"/>
<text class="s m" x="100" y="214" text-anchor="middle">0 s</text><text class="s m" x="220" y="214" text-anchor="middle">1 s</text><text class="s m" x="340" y="214" text-anchor="middle">2 s</text><text class="s m" x="452" y="214" text-anchor="middle">3 s</text>
</svg>
<figcaption>Two awaits in a row add their sleeps; two tasks sleep at the same time, so the run is 1 s shorter.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Sequence: the coroutine finds no data on recv and awaits a new future. The loop adds the socket to rlist and calls select, which waits. When the socket is ready the loop sets the future to done, and the done callback calls send on the coroutine, which resumes."><title>Sequence: the coroutine finds no data on recv and awaits a new future. The loop adds the socket to rlist and calls select, which waits. When the socket is ready the loop sets the future to done, and the done callback calls send on the coroutine, which resumes.</title><desc>Time runs down: a socket that is not ready parks the coroutine on a future, and select() is what wakes it.</desc>
<defs><marker id="d103c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="15" y="10" width="130" height="30" rx="5"/><text class="s" x="80" y="30" text-anchor="middle">task + coroutine</text>
<rect class="bx" x="175" y="10" width="130" height="30" rx="5"/><text class="s" x="240" y="30" text-anchor="middle">event loop</text>
<rect class="bx" x="335" y="10" width="130" height="30" rx="5"/><text class="s" x="400" y="30" text-anchor="middle">OS select()</text>
<path class="gr dash" d="M80,40 V324 M240,40 V324 M400,40 V324"/>
<rect class="bxw" x="15" y="52" width="130" height="26" rx="4"/><text class="s" x="80" y="69" text-anchor="middle">recv(): no data</text>
<path class="ln" d="M80,100 H238" marker-end="url(#d103c)"/><text class="s" x="160" y="93" text-anchor="middle">await future</text>
<path class="ln" d="M240,136 H398" marker-end="url(#d103c)"/><text class="s" x="320" y="129" text-anchor="middle">add to rlist</text>
<path class="ln" d="M240,172 H398" marker-end="url(#d103c)"/><text class="s" x="320" y="165" text-anchor="middle">select() waits</text>
<path class="ln" d="M400,208 H242" marker-end="url(#d103c)"/><text class="s" x="320" y="201" text-anchor="middle">socket ready</text>
<rect class="bxo" x="175" y="222" width="130" height="26" rx="4"/><text class="s" x="240" y="239" text-anchor="middle">future → done</text>
<path class="ln" d="M240,276 H82" marker-end="url(#d103c)"/><text class="s" x="160" y="269" text-anchor="middle">callback: .send()</text>
<rect class="bxo" x="10" y="290" width="140" height="26" rx="4"/><text class="s" x="80" y="307" text-anchor="middle">coroutine resumes</text>
</svg>
<figcaption>Time runs down: a socket that is not ready parks the coroutine on a future, and select() is what wakes it.</figcaption>
</figure>

- Tasks: "`Task is a subclass of Future` and can be created using: `asyncio.create_task()` accepts coroutines and wraps them as tasks. `loop.create_task()` only accepts coroutines. `asyncio.ensure_future()` accepts futures, coroutines and any awaitable objects."
- "In summary, asyncio uses generator capabilities, that allow pausing and resuming functions. It uses `yield from` capabilities... in order to halt function execution while it's waiting for IO to complete (by using the OS `select` function). And the best of all? While one function is paused, another may run and interleave."

## The single fact

asyncio is the event loop: it runs jobs until they pause, then runs another; coroutine functions create coroutine objects that must be awaited or scheduled as tasks; awaiting a bare coroutine does not yield to the loop, so tasks are needed to cede control; the loop's IO is built on `select`, where ready sockets set futures that wake tasks that resume coroutines.

## Source list

1. `python-docs-conceptual.md` — event loop as orchestrator, coroutine function vs object, tasks, awaiting rule, debug mode
2. `python-docs-tasks.md` — asyncio.run, create_task, TaskGroup, awaitables, futures, never-awaited warning
3. `tusamma-asyncio-internals.md` — select-based IO, future/task coroutine integration, task creation methods
