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

### Source 2: PyTorch torch.no_grad — disables gradient calculation
**URL:** https://docs.pytorch.org/docs/main/generated/torch.no_grad.html

- "Context-manager that disables gradient calculation," useful for inference and for memory reduction.
- "In this mode, the result of every computation will have requires_grad=False, even when the inputs have requires_grad=True."
- **Exception:** factory functions are not affected (`torch.nn.Parameter` still gets `requires_grad=True`).
- **Thread-local:** "This context manager is thread local; it will not affect computation in other threads."
- "Also functions as a decorator."
- Memory cost of the tape: a forward pass of an MLP with 1,024 hidden units over 8,192 rows leaves 67 MB held by the graph; inside `torch.no_grad()` only 0.03 MB.
- A validation loop summing `total += loss` leaks memory (478 MB) unless `no_grad()` is used; `loss.item()` also releases the graph.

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

## Source list

1. `realpython-with-statement.md` — the `with` statement, `__enter__`/`__exit__` protocol, exception guarantees
2. `pytorch-no-grad.md` — `torch.no_grad`: disables gradient calculation, thread-local, decorator form, tape memory cost
3. `pytorch-inference-mode.md` — `torch.inference_mode`: view tracking, version counter, NOT `model.eval()`
