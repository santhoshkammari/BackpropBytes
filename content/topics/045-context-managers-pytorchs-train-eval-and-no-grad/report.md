# 045 — Context Managers — PyTorch's Train, Eval, and No-Grad

**Part:** Deep Learning
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Context managers are the protocol: something you *enter* (setup) and *exit* (cleanup), guaranteed to run `__exit__` even on exception. `with` is the language construct. PyTorch's `no_grad` and `inference_mode` are context managers that control the autograd engine. `train()`/`eval()` is the model's layer behaviour. A correct evaluation pass needs both switches.

---

## Deep reads

### Source 1: Real Python — the `with` statement protocol
**URL:** https://realpython.com/python-with-statement/

- PEP 343 added the `with` statement to factor out the common use cases of the `try ... finally` construct.
- A context manager is an object that implements the context manager protocol:
  1. `.__enter__()` — called by the `with` statement to enter the runtime context; return value bound to the `as` variable.
  2. `.__exit__()` — called when the `with` code block finishes, **even if an exception occurred**.
- The four steps: execute `expression` → call `.__enter__()` → execute the block → call `.__exit__()`.
- `open("hello.txt")` is a context manager; `__exit__()` closes the file.
- Class-based: add `__enter__` and `__exit__` to your class.
- Generator-based: `contextlib.contextmanager` — code before `yield` is setup, after `yield` is cleanup.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Flow of a with statement: evaluate the expression, call __enter__ and bind its result to the as name, run the block, then call __exit__ whether the block ends normally or with an exception."><title>Flow of a with statement: evaluate the expression, call __enter__ and bind its result to the as name, run the block, then call __exit__ whether the block ends normally or with an exception.</title><desc>Whether the block finishes or raises, the with statement always calls __exit__ after it.</desc>
<defs><marker id="d062a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d062b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d062c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="140" y="16" width="200" height="34" rx="5"/><text class="mono" x="240" y="38" text-anchor="middle">with expr as x:</text>
<path class="ln" d="M240,50 V70" marker-end="url(#d062a)"/>
<rect class="bx" x="140" y="72" width="200" height="34" rx="5"/><text x="240" y="94" text-anchor="middle">1  evaluate expr</text>
<path class="ln" d="M240,106 V126" marker-end="url(#d062a)"/>
<rect class="bxa" x="140" y="128" width="200" height="34" rx="5"/><text class="mono" x="240" y="150" text-anchor="middle">2  __enter__()</text>
<path class="la" d="M340,145 H366" marker-end="url(#d062b)"/><text class="s ac" x="370" y="150">result → x</text>
<path class="ln" d="M240,162 V182" marker-end="url(#d062a)"/>
<rect class="bx" x="140" y="184" width="200" height="34" rx="5"/><text x="240" y="206" text-anchor="middle">3  run the block</text>
<path class="ln" d="M200,218 V264" marker-end="url(#d062a)"/><text class="s" x="192" y="246" text-anchor="end">normal end</text>
<path class="lw dash" d="M280,218 V264" marker-end="url(#d062c)"/><text class="s wa" x="288" y="246">exception</text>
<rect class="bxo" x="140" y="266" width="200" height="34" rx="5"/><text class="mono" x="240" y="288" text-anchor="middle">4  __exit__()</text>
<text class="s ok" x="240" y="322" text-anchor="middle">runs in both cases</text>
</svg>
<figcaption>Whether the block finishes or raises, the with statement always calls __exit__ after it.</figcaption>
</figure>

### Source 2: PyTorch torch.no_grad — disables gradient calculation
**URL:** https://docs.pytorch.org/docs/main/generated/torch.no_grad.html

- "Context-manager that disables gradient calculation," useful for inference and for memory reduction.
- "In this mode, the result of every computation will have requires_grad=False, even when the inputs have requires_grad=True."
- **Exception:** factory functions are not affected (`torch.nn.Parameter` still gets `requires_grad=True`).
- **Thread-local:** "This context manager is thread local; it will not affect computation in other threads."
- "Also functions as a decorator."
- Memory cost of the tape: a forward pass of an MLP with 1,024 hidden units over 8,192 rows leaves 67 MB held by the graph; inside `torch.no_grad()` only 0.03 MB.
- A validation loop summing `total += loss` leaks memory (478 MB) unless `no_grad()` is used; `loss.item()` also releases the graph.

<figure class="dg">
<svg viewBox="0 0 480 170" role="img" aria-label="Bar chart: a normal forward pass of the MLP leaves 67 MB held by the graph; inside torch.no_grad only 0.03 MB."><title>Bar chart: a normal forward pass of the MLP leaves 67 MB held by the graph; inside torch.no_grad only 0.03 MB.</title><desc>The same forward pass keeps 67 MB of graph normally and almost nothing inside torch.no_grad().</desc>
<text class="h" x="20" y="24">Memory held by the graph</text>
<text class="s" x="20" y="64">normal pass</text>
<rect class="bxw" x="130" y="46" width="268" height="28" rx="2"/><text class="mono wa" x="406" y="65">67 MB</text>
<text class="s" x="20" y="112">in no_grad()</text>
<rect class="bxo" x="130" y="94" width="2" height="28" rx="0"/><text class="mono ok" x="140" y="113">0.03 MB</text>
<path class="gr" d="M130,132 H398"/>
<text class="s m" x="20" y="156">MLP: 1,024 hidden units, 8,192 rows</text>
</svg>
<figcaption>The same forward pass keeps 67 MB of graph normally and almost nothing inside torch.no_grad().</figcaption>
</figure>

### Source 3: PyTorch torch.inference_mode — the strictest variant
**URL:** https://docs.pytorch.org/docs/main/generated/torch.autograd.grad_mode.inference_mode.html

- "InferenceMode is analogous to `no_grad` and should be used when you are certain your operations will not interact with autograd."
- "Compared to `no_grad`, it removes additional overhead by disabling view tracking and version counter bumps."
- "It is also more restrictive, in that tensors created in this mode cannot be used in computations recorded by autograd."
- **Critical warning:** "inference_mode does NOT automatically set the model to evaluation mode. For proper inference behavior (e.g., disabling dropout, using running statistics in batch normalization), you must explicitly set your model to evaluation mode using model.eval() in addition to using this context manager."
- "Unlike some other mechanisms that locally enable or disable grad, entering inference_mode also disables forward-mode AD."
- Benchmark: on GPU with larger batch sizes, the difference among `no_grad`, `inference_mode`, and scripted models becomes negligible at batch size 8+. On CPU, `inference_mode` can be faster than `no_grad`.

## The single fact

Two different switches, two different jobs: `model.train()`/`model.eval()` changes layer behaviour (dropout, batch norm), while `torch.no_grad()`/`torch.inference_mode()` change the autograd engine (nothing recorded, requires_grad=False, view tracking off). A correct evaluation pass needs both. The class is what makes `with` the context manager protocol: `__enter__` sets up, `__exit__` tears down — guaranteed.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two by two grid. Rows: model.train() and model.eval(). Columns: autograd on and autograd off. train with autograd on is a training step; train with autograd off is wrong for eval because dropout is on; eval with autograd on is wasteful because the graph is kept; eval with autograd off is the correct evaluation pass."><title>Two by two grid. Rows: model.train() and model.eval(). Columns: autograd on and autograd off. train with autograd on is a training step; train with autograd off is wrong for eval because dropout is on; eval with autograd on is wasteful because the graph is kept; eval with autograd off is the correct evaluation pass.</title><desc>Only model.eval() together with no_grad or inference_mode gives a correct and cheap evaluation pass.</desc>
<text class="h" x="220" y="28" text-anchor="middle">autograd ON</text><text class="s m" x="220" y="46" text-anchor="middle">default</text>
<text class="h" x="390" y="28" text-anchor="middle">autograd OFF</text><text class="mono s m" x="390" y="46" text-anchor="middle">no_grad()</text>
<text class="mono" x="20" y="100">train()</text><text class="s m" x="20" y="120">dropout on</text>
<text class="mono" x="20" y="196">eval()</text><text class="s m" x="20" y="216">dropout off</text>
<rect class="bx" x="140" y="62" width="160" height="86" rx="6"/><text x="220" y="100" text-anchor="middle">training step</text><text class="s m" x="220" y="124" text-anchor="middle">the normal case</text>
<rect class="bxw" x="310" y="62" width="160" height="86" rx="6"/><text x="390" y="100" text-anchor="middle">wrong for eval</text><text class="s m" x="390" y="124" text-anchor="middle">dropout still on</text>
<rect class="bxw" x="140" y="158" width="160" height="86" rx="6"/><text x="220" y="196" text-anchor="middle">wasteful eval</text><text class="s m" x="220" y="220" text-anchor="middle">graph kept</text>
<rect class="bxo" x="310" y="158" width="160" height="86" rx="6"/><text x="390" y="196" text-anchor="middle">correct eval</text><text class="s m" x="390" y="220" text-anchor="middle">both switches set</text>
</svg>
<figcaption>Only model.eval() together with no_grad or inference_mode gives a correct and cheap evaluation pass.</figcaption>
</figure>

## Source list

1. `realpython-with-statement.md` — the `with` statement, `__enter__`/`__exit__` protocol, exception guarantees
2. `pytorch-no-grad.md` — `torch.no_grad`: disables gradient calculation, thread-local, decorator form, tape memory cost
3. `pytorch-inference-mode.md` — `torch.inference_mode`: view tracking, version counter, NOT `model.eval()`
