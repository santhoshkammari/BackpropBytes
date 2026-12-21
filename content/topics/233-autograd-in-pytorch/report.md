# 233 — Autograd in PyTorch

**Part:** 05 Deep Learning > PyTorch & the Training Loop
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section long read (`content/book/ch08/03-pytorch-training.md`) → read the PyTorch autograd notes, tutorials and the three-part autograd internals blog series → cross-check each claim in two or more sources → run every code claim on torch 2.13 → report

## What this topic is about

Autograd is PyTorch's reverse-mode automatic differentiation engine. During the forward pass it records every operation that touched a tensor with `requires_grad=True`; the record is a directed acyclic graph of `Function` nodes. Calling `.backward()` walks that graph in reverse topological order, multiplies each node's local Jacobian by the incoming gradient (a vector–Jacobian product, VJP), and accumulates the result into the `.grad` field of the leaves. One forward and one backward pass give the exact gradient of a scalar loss for every parameter, at a cost that does not grow with the number of parameters (PyTorch autograd mechanics: https://docs.pytorch.org/docs/stable/notes/autograd.html; autograd tutorial: https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html).

Everything else in this topic follows from that design: the graph is dynamic (define-by-run), `.grad` accumulates instead of being overwritten, the graph is freed after one backward pass, and `no_grad`, `detach` and `inference_mode` exist to stop the recording. In-place operations are the sharp edge: they mutate values the graph saved, so a version counter detects the damage and raises.

## Autograd: the tape recorder

The usual mental model is a tape recorder. The forward pass records every operation ("chopped the carrot", "added salt") on a tape; the backward pass rewinds it, asking at each step how that step affected the final dish. The tape is the computation graph; rewinding is `.backward()`. The metaphor is common in explanations of autograd (for example Red Hat's overview: https://www.redhat.com/en/topics/ai/what-is-pytorch) and matches PyTorch's own description: autograd "records a graph recording all of the operations that created the data as you execute operations, giving you a directed acyclic graph whose leaves are the input tensors and roots are the output tensors" (https://docs.pytorch.org/docs/stable/notes/autograd.html).

"Tape-based" here means operator overloading plus reverse mode, not source-to-source transformation. Each tensor operation is intercepted as it runs and appends a node. In practice the tape is not a linear list but a DAG, because one tensor can feed several operations; the "record, then replay in reverse" picture is still the right one (PyTorch engine overview: https://pytorch.org/blog/overview-of-pytorch-autograd-engine/).

`requires_grad=True` switches the recorder on. It defaults to false, except for `nn.Parameter`, which defaults to true. In the forward pass an operation is recorded only if at least one input requires grad; in the backward pass only leaf tensors with `requires_grad=True` have gradients accumulated into `.grad` (autograd mechanics). That is also how freezing works: `param.requires_grad_(False)` removes that subtree from the graph.

The graph is **define-by-run**: it is rebuilt from scratch on every iteration, so ordinary Python control flow (`if`, loops, shapes that depend on the input) simply produces a different graph each time (autograd mechanics; autograd tutorial). Nothing has to be declared before it runs: what you run is what you differentiate.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Two forward passes of the same Python function. With x equal to 2 the branch x squared runs, so the graph ends in a PowBackward0 node. With x equal to -1 the branch sin(x) runs, so the graph ends in a SinBackward0 node instead. The if statement itself is never recorded.">
<defs><marker id="r189a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">define-by-run: the graph is what ran</text>
<text class="s m" x="20" y="46">iteration 1: x = 2, the if takes the first branch</text>
<rect class="bxa" x="20" y="56" width="64" height="32" rx="5"/>
<text x="52" y="77" text-anchor="middle">x = 2</text>
<path class="ln" d="M84,72 H132" marker-end="url(#r189a)"/>
<rect class="bx" x="134" y="56" width="96" height="32" rx="5"/>
<text x="182" y="77" text-anchor="middle">x ** 2 = 4</text>
<path class="ln" d="M230,72 H278" marker-end="url(#r189a)"/>
<rect class="bxo" x="280" y="56" width="72" height="32" rx="5"/>
<text x="316" y="77" text-anchor="middle">y = 4</text>
<text class="s m" x="134" y="104">grad_fn = PowBackward0</text>
<text class="s m" x="20" y="136">iteration 2: x = -1, the else branch runs</text>
<rect class="bxa" x="20" y="146" width="64" height="32" rx="5"/>
<text x="52" y="167" text-anchor="middle">x = -1</text>
<path class="ln" d="M84,162 H132" marker-end="url(#r189a)"/>
<rect class="bx" x="134" y="146" width="96" height="32" rx="5"/>
<text x="182" y="167" text-anchor="middle">sin(x) = -0.84</text>
<path class="ln" d="M230,162 H278" marker-end="url(#r189a)"/>
<rect class="bxo" x="280" y="146" width="72" height="32" rx="5"/>
<text x="316" y="167" text-anchor="middle">y = -0.84</text>
<text class="s m" x="134" y="194">grad_fn = SinBackward0</text>
<text class="s" x="20" y="228">The if is ordinary Python; autograd never sees it.</text>
<text class="s m" x="20" y="248">It records only the operations that actually ran, then throws the graph away.</text>
</svg>
<figcaption>Same function, different data, different graph: control flow changes the recorded nodes, and each forward pass starts a fresh tape.</figcaption>
</figure>

## The computational graph

The graph has four pieces worth naming (autograd mechanics; PyTorch blog series: https://pytorch.org/blog/computational-graphs-constructed-in-pytorch/):

- **Nodes are `Function` objects**, one per recorded operation, with names such as `PowBackward0`, `MulBackward0`, `AddBackward0`. They represent the backward half of the operation, not the forward op.
- **Each output tensor has `.grad_fn`**, a pointer to the node that created it. Leaves (parameters, inputs) have `grad_fn=None`; non-leaves always have one.
- **Edges point from a node to the nodes that produced its inputs** (`next_functions` in Python, `Edge {function, input_nr}` in C++). That is the opposite of the forward direction, and it is the direction gradients flow.
- **Leaves are the inputs, roots are the outputs**, and the whole thing is a DAG.

**Saved tensors.** Many operations need their input or output again in backward, so the graph keeps a reference to it. `x.pow(2)` saves `x`, reachable as `y.grad_fn._saved_self`. This is a large part of why training needs more memory than inference: the graph itself stores no copies, but it keeps tensors alive that would otherwise be freed (saved tensors hooks tutorial: https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html). `torch.autograd.graph.saved_tensors_hooks` can pack and unpack those tensors, which is how activation offloading and checkpointing are built.

**Engine details.** Each `grad_fn` node carries a topological number (`topological_nr_`) that the engine uses to discard branches it does not need. Execution is driven by one worker thread per device with a ready queue: a node's dependency count reaches zero when all of its consumers have deposited their gradients, and only then does it run (PyTorch engine overview; how graphs are executed: https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/).

## The backward pass with .backward()

The mechanics of one backward call:

1. **Seed.** For a scalar output the incoming gradient is 1, since ∂y/∂y = 1. For a non-scalar output, `.backward()` requires the `gradient` argument, the "vector" in the VJP; `Q.sum().backward()` is the usual shortcut (autograd tutorial).
2. **VJP at every node.** A node receives the upstream gradient ḡ, multiplies it by its local Jacobian, and sends one result along each input edge. Where several paths meet, the contributions are added.
3. **Reverse topological order.** A node runs only after every consumer has contributed, so all paths into it are summed before it fires.
4. **Accumulate into leaves.** The results land in `.grad` of the leaves through a hidden `AccumulateGrad` node, one per leaf (ezyang on autograd and mutation: https://blog.ezyang.com/2026/03/autograd-and-mutation/).

Worked example, `y = x**2 + 2*x + 1` at `x = 3`: `y = 16` and `dy/dx = 2x + 2 = 8`. Node by node, the seed 1 enters `AddBackward0` (the `+1`), splits into both branches, `PowBackward0` returns `2x = 6`, `MulBackward0` returns `2`, and the final `AddBackward0` sums them: `6 + 2 = 8`.

**The graph is consumed.** After `.backward()` the saved buffers are freed. A second backward on the same graph raises `Trying to backward through the graph a second time...` unless `retain_graph=True` is passed. `retain_graph` defaults to the value of `create_graph` (torch.autograd.backward: https://docs.pytorch.org/docs/main/generated/torch.autograd.backward.html).

**Higher-order gradients.** `create_graph=True` makes the backward pass itself differentiable, so you can differentiate the gradient: Hessians, Hessian-vector products, gradient penalties, MAML-style tasks. `torch.autograd.grad(outputs, inputs, create_graph=True)` is the recommended form, because `.backward(create_graph=True)` leaves a reference cycle between parameter and gradient that can leak memory (docs; double backward tutorial: https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html).

**`.grad` vs `autograd.grad`.** `torch.autograd.grad(outputs, inputs)` returns the gradients instead of writing them into `.grad`, and computes only the paths needed for the requested inputs. Use it for higher-order derivatives or when you do not want to disturb parameter state (torch.autograd.grad: https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html).

**Non-differentiable functions.** For points where a derivative does not exist, PyTorch applies a fixed rule set: exact derivative if it exists, otherwise the minimum-norm subgradient (convex), supergradient (concave), a value by continuity, or an arbitrary value such as `NaN` for out-of-domain inputs (autograd mechanics).

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Graph of z = x squared + x at x = 2. Forward: x squared is 4, the identity branch carries x = 2, and the sum is 6. Backward: the seed 1 goes to both branches; the power branch contributes 2x = 4 and the identity branch 1, so x.grad is 5.">
<defs><marker id="r189b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r189b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one backward pass: local VJPs add up</text>
<rect class="bxa" x="20" y="104" width="70" height="34" rx="5"/>
<text x="55" y="126" text-anchor="middle">x = 2</text>
<rect class="bx" x="150" y="34" width="100" height="34" rx="5"/>
<text x="200" y="56" text-anchor="middle">x² = 4</text>
<rect class="bx" x="150" y="174" width="100" height="34" rx="5"/>
<text x="200" y="196" text-anchor="middle">x = 2</text>
<rect class="bxo" x="320" y="104" width="100" height="34" rx="5"/>
<text x="370" y="126" text-anchor="middle">z = 6</text>
<path class="ln" d="M90,112 L120,112 V56 H148" marker-end="url(#r189b)"/>
<path class="ln" d="M90,130 L120,130 V186 H148" marker-end="url(#r189b)"/>
<path class="ln" d="M250,51 H285 V112 H318" marker-end="url(#r189b)"/>
<path class="ln" d="M250,191 H285 V130 H318" marker-end="url(#r189b)"/>
<path class="la dash" d="M320,121 H290 V46 H252" marker-end="url(#r189b2)"/>
<text class="s ac" x="300" y="38" text-anchor="middle">1</text>
<path class="la dash" d="M320,130 H290 V196 H252" marker-end="url(#r189b2)"/>
<text class="s ac" x="300" y="216" text-anchor="middle">1</text>
<path class="la dash" d="M150,51 H118 V96 H92" marker-end="url(#r189b2)"/>
<text class="s ac" x="120" y="88" text-anchor="middle">2x = 4</text>
<path class="la dash" d="M150,191 H118 V146 H92" marker-end="url(#r189b2)"/>
<text class="s ac" x="120" y="166" text-anchor="middle">1</text>
<text class="s ok" x="20" y="248">x.grad = 4 + 1 = 5</text>
<text class="s m" x="200" y="248">the two paths into x are summed</text>
</svg>
<figcaption>Backward sends a VJP along every edge; when two branches reach the same tensor, their contributions are added, which is why the final gradient is 5 and not 4.</figcaption>
</figure>

## Gradient storage with .grad

**Only leaves get `.grad` by default.** Every tensor has the attribute, but autograd writes to it only for leaf tensors with `requires_grad=True`. An intermediate tensor's `.grad` stays `None` (and reading it prints a warning). `.retain_grad()` opts a non-leaf in; it is a no-op on a leaf and an error on a tensor that does not require grad (leaf vs non-leaf tutorial: https://docs.pytorch.org/tutorials/beginner/understanding_leaf_vs_nonleaf_tutorial.html).

**Shape and layout.** `.grad` matches the tensor's shape, dtype and device. Its strides follow the "default gradient layouts" rule: if `.grad` is `None` and the parameter is dense, the gradient is created with the parameter's strides; otherwise it is contiguous; once allocated, accumulation is in-place and preserves the layout. Setting `param.grad = None` each step lets it be recreated with the right layout and is sometimes faster than zeroing (PyTorch autograd docs).

**It accumulates, never overwrites.** Each `.backward()` adds into `.grad`, which is why a training loop must clear it with `optimizer.zero_grad()` or `param.grad = None`. The same property is what makes gradient accumulation across micro-batches work: four backward calls before one optimizer step give the sum of four mini-batch gradients, i.e. the gradient of the effective larger batch (provided the loss is scaled correctly).

**Hooks.** `tensor.register_hook(fn)` sees the gradient as it flows through that tensor and may return a replacement (gradient clipping, inspection, straight-through estimators). `retain_grad` plus hooks are the standard debugging tools, and `torch.autograd.set_detect_anomaly(True)` adds the forward traceback to a backward error and checks for NaN.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Top: a leaf x is used in two forward graphs and two backward calls; its .grad box holds 6 after the first and 12 after the second, because gradients add. Bottom: an intermediate h between x and loss has no .grad box by default; retain_grad() gives it one, holding 4.">
<defs><marker id="r189c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r189c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">.grad is an accumulator</text>
<rect class="bxa" x="20" y="40" width="70" height="32" rx="5"/>
<text x="55" y="61" text-anchor="middle">x = 3</text>
<rect class="bxo" x="230" y="40" width="110" height="32" rx="5"/>
<text x="285" y="61" text-anchor="middle">x.grad = 6</text>
<path class="la dash" d="M228,50 H120 V56 H92" marker-end="url(#r189c2)"/>
<text class="s ac" x="160" y="42" text-anchor="middle">backward 1: +6</text>
<rect class="bxo" x="230" y="84" width="110" height="32" rx="5"/>
<text x="285" y="105" text-anchor="middle">x.grad = 12</text>
<path class="la dash" d="M228,94 H120 V88 H92" marker-end="url(#r189c2)"/>
<text class="s ac" x="160" y="112" text-anchor="middle">backward 2: +6</text>
<line class="gr" x1="20" y1="136" x2="460" y2="136"/>
<text class="h" x="20" y="160">intermediates are different</text>
<rect class="bxa" x="20" y="176" width="70" height="32" rx="5"/>
<text x="55" y="197" text-anchor="middle">x = 2</text>
<rect class="bx" x="150" y="176" width="90" height="32" rx="5"/>
<text x="195" y="197" text-anchor="middle">h = 3x = 6</text>
<rect class="bx" x="300" y="176" width="90" height="32" rx="5"/>
<text x="345" y="197" text-anchor="middle">loss = 4h</text>
<path class="ln" d="M90,192 H148" marker-end="url(#r189c)"/>
<path class="ln" d="M240,192 H298" marker-end="url(#r189c)"/>
<rect class="bx dash" x="150" y="224" width="150" height="0.1"/>
<text class="s wa" x="195" y="232" text-anchor="middle">h.grad = None → retain_grad() → 4</text>
<text class="s m" x="300" y="232" text-anchor="middle">only leaves are filled by backward</text>
</svg>
<figcaption>Two backward calls add into the same leaf, so the second reads 12; an intermediate keeps nothing unless you ask with retain_grad().</figcaption>
</figure>

## no_grad and detach

There are three grad modes plus a per-tensor switch, and they are not interchangeable (autograd mechanics; torch.no_grad: https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html):

| Mode | Records graph? | Extra autograd bookkeeping | Tensors usable in grad mode later? | Typical use |
|---|---|---|---|---|
| default (grad mode) | yes | yes | yes | forward pass |
| `torch.no_grad()` | no | still tracks versions and views | yes, as constants | evaluation, optimizer step |
| `torch.inference_mode()` | no | skips version and view tracking | no | serving, pure inference |

- **`no_grad`** is a context manager and decorator. Inside it computations behave as if no input requires grad, so outputs have `requires_grad=False` and no `grad_fn`. They can still be used later in a recorded computation as constants. It is thread local. Factory functions that create tensors with an explicit `requires_grad` argument (such as `nn.Parameter`) are not affected.
- **`inference_mode`** is the stricter, faster version. Tensors created inside it are *inference tensors*: they cannot be saved for backward later, so reusing one in a recorded computation raises `Inference tensors cannot be saved for backward`. Use it only where nothing downstream needs autograd.
- **`detach()`** acts on one tensor. It returns a new tensor sharing storage with the original, with `requires_grad=False` and no `grad_fn`. Because it shares storage *and the version counter*, in-place writes through either alias are visible and can still trigger autograd's correctness check. Use `.detach().clone()` when you need an independent copy.
- **`.data`** is the legacy version of detach. It shares storage but has its own version counter, so in-place mutations through it bypass the check and can produce silently wrong gradients. Modern code should use `detach()` or `no_grad`.

`model.eval()` is not a grad switch at all: it only changes layer behavior (dropout off, BatchNorm uses running statistics). Correct evaluation uses both `model.eval()` and a grad context.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four panels. Default: y = x times 3 has requires_grad True and a MulBackward0 grad_fn. no_grad: same computation has requires_grad False and can be reused later in grad mode. detach: a tensor sharing storage with y, requires_grad False, sharing the version counter. inference_mode: requires_grad False, marked as an inference tensor, which cannot be saved for backward later.">
<text class="h" x="20" y="22">four switches, four different jobs</text>
<rect class="bx" x="20" y="40" width="210" height="106" rx="6"/>
<text class="s ac" x="32" y="60">default (grad mode)</text>
<text class="s mono" x="32" y="82">y = x * 3</text>
<text class="s" x="32" y="104">requires_grad = True</text>
<text class="s" x="32" y="124">grad_fn = MulBackward0</text>
<rect class="bx" x="250" y="40" width="210" height="106" rx="6"/>
<text class="s ac" x="262" y="60">with torch.no_grad():</text>
<text class="s mono" x="262" y="82">y = x * 3</text>
<text class="s" x="262" y="104">requires_grad = False</text>
<text class="s ok" x="262" y="124">reusable later as a constant</text>
<rect class="bx" x="20" y="162" width="210" height="106" rx="6"/>
<text class="s ac" x="32" y="182">y.detach()</text>
<text class="s mono" x="32" y="204">d = y.detach()</text>
<text class="s" x="32" y="226">shares storage and version</text>
<text class="s wa" x="32" y="246">in-place writes still visible</text>
<rect class="bx" x="250" y="162" width="210" height="106" rx="6"/>
<text class="s ac" x="262" y="182">with torch.inference_mode():</text>
<text class="s mono" x="262" y="204">y = x * 3</text>
<text class="s" x="262" y="226">requires_grad = False</text>
<text class="s wa" x="262" y="246">cannot be saved for backward</text>
<text class="s m" x="20" y="290">model.eval() is a fifth, unrelated switch: it changes dropout and BatchNorm, not gradients.</text>
</svg>
<figcaption>no_grad stops recording for a block, detach cuts one tensor out, inference_mode stops recording harder, and eval() is about layers, not gradients.</figcaption>
</figure>

## In-place operations

An in-place op (`x.add_()`, `relu_`, `y[0] = ...`) overwrites a tensor's storage. That is dangerous for autograd because a node may need the old value later to compute a derivative. PyTorch does not silently continue with wrong numbers:

- Every tensor has a **version counter**, bumped by every in-place operation (including views).
- When a tensor is saved for backward, its version is recorded with it.
- When `saved_tensors` is unpacked in backward, the recorded version is compared with the current one. A mismatch raises `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation` (autograd mechanics; lernapparat on in-place ops: https://lernapparat.de/pytorch-inplace).

Other rules:

- **A leaf that requires grad cannot be modified in place** outside `no_grad`: `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`. Optimizers do exactly that update under `torch.no_grad()` (`p -= lr * p.grad`), which is allowed. The version counter still bumps, so an old graph that saved `p` will still be caught.
- **Views** are handled by rewriting the graph: the base gets a `CopySlices` backward node and the view's `grad_fn` is rebased on top of it (ezyang: https://blog.ezyang.com/2026/03/autograd-and-mutation/).
- **Custom Functions** must call `ctx.mark_dirty(input)` for any input modified in place, or the engine cannot check correctness (FunctionCtx.mark_dirty: https://docs.pytorch.org/docs/stable/generated/torch.autograd.function.FunctionCtx.mark_dirty.html).
- **`detach()` shares the version counter; `.data` does not.** That is why `.data` mutations are invisible to the check and can give wrong gradients with no error.
- Prefer out-of-place. In-place ReLU is the classic culprit. `torch.autograd.set_detect_anomaly(True)` names the offending operation and adds its forward traceback.

<figure class="dg">
<svg viewBox="0 0 480 294" role="img" aria-label="Timeline. First y = x.sigmoid() saves y with version 0. Then y.relu_() changes y in place, so its version becomes 1 while the saved entry still says 0. Finally backward unpacks the saved tensor, compares 0 with 1, and raises a RuntimeError. A note at the bottom says an optimizer update under no_grad is allowed because nothing saved the parameter.">
<defs><marker id="r189d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">why in-place breaks backward</text>
<rect class="bx" x="20" y="40" width="150" height="34" rx="5"/>
<text class="s mono" x="95" y="61" text-anchor="middle">y = x.sigmoid()</text>
<rect class="bxa" x="210" y="40" width="150" height="34" rx="5"/>
<text class="s" x="285" y="61" text-anchor="middle">SigmoidBackward0 saves y</text>
<text class="s ok" x="390" y="61">version 0</text>
<path class="ln" d="M95,74 V102" marker-end="url(#r189d)"/>
<rect class="bx" x="20" y="104" width="150" height="34" rx="5"/>
<text class="s mono" x="95" y="125" text-anchor="middle">y.relu_()</text>
<rect class="bxw" x="210" y="104" width="150" height="34" rx="5"/>
<text class="s" x="285" y="125" text-anchor="middle">y is overwritten</text>
<text class="s wa" x="390" y="125">version 1</text>
<path class="ln" d="M95,138 V166" marker-end="url(#r189d)"/>
<rect class="bx" x="20" y="168" width="150" height="34" rx="5"/>
<text class="s mono" x="95" y="189" text-anchor="middle">y.sum().backward()</text>
<rect class="bxw" x="210" y="168" width="230" height="34" rx="5"/>
<text class="s wa" x="325" y="189" text-anchor="middle">saved 0 ≠ current 1 → RuntimeError</text>
<text class="s m" x="20" y="230">The check runs at unpack time, so the error points at backward,</text>
<text class="s m" x="20" y="248">not at the innocent-looking in-place line that caused it.</text>
<line class="gr" x1="20" y1="260" x2="460" y2="260"/>
<text class="s ok" x="20" y="282">Allowed: with no_grad(): p -= lr * p.grad (the optimizer step, nothing saved p)</text>
</svg>
<figcaption>A version counter is stamped on every saved tensor; an in-place op invalidates the stamp, and backward refuses to return a wrong gradient.</figcaption>
</figure>

## Custom autograd functions

Write a `torch.autograd.Function` when the operation cannot be expressed with built-in differentiable ops, when it wraps NumPy or a C++/CUDA kernel, or when fusing several ops saves memory. If ordinary PyTorch ops already express it, do not: autograd already records their backward (Extending PyTorch: https://docs.pytorch.org/docs/stable/notes/extending.html).

The recommended (PyTorch 2.0+) shape has three static methods:

```python
import torch

class Square(torch.autograd.Function):
    @staticmethod
    def forward(x):                      # runs with grad disabled
        return x * x

    @staticmethod
    def setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)          # tensors go here, not on ctx

    @staticmethod
    def backward(ctx, grad_out):          # one grad per forward output
        (x,) = ctx.saved_tensors
        return 2 * x * grad_out            # one grad per forward input

y = Square.apply(torch.tensor(3.0, requires_grad=True))   # y = 9, grad_fn = SquareBackward0
```

Rules that matter (Extending PyTorch; FunctionCtx docs: https://docs.pytorch.org/docs/stable/generated/torch.autograd.function.FunctionCtx.save_for_backward.html):

- `forward` runs with grad disabled; its outputs get the Function as `grad_fn`. It may return several tensors.
- `setup_context` (or a combined `forward(ctx, ...)`) stores what backward needs. `save_for_backward` is for tensors: it lets the engine free them after backward, avoids reference cycles, and works with checkpointing and saved-tensor hooks. Non-tensors go directly on `ctx`.
- `backward` returns one value per forward input, `None` for non-tensors or inputs that do not need gradients. `ctx.needs_input_grad` is a tuple of booleans that lets you skip unnecessary work.
- `ctx.mark_non_differentiable(...)` marks outputs that are not differentiable; `ctx.mark_dirty(...)` marks inputs modified in place; `ctx.set_materialize_grads(False)` avoids materializing zero gradients.
- **Double backward** works automatically if `backward` is written with differentiable ops. If not, decorate it with `@once_differentiable` so a second derivative raises a clear error instead of returning wrong values. Intermediates kept on `ctx` (rather than saved as inputs/outputs) break double backward.
- Validate with `torch.autograd.gradcheck` on double-precision inputs (it compares the analytic Jacobian with finite differences) and `torch.autograd.gradgradcheck` for second derivatives. My `Square` above passes both.

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="A custom Function. Forward takes x and w with grad disabled and produces out, which gets the Function as grad_fn. setup_context saves x and w for backward. Backward receives grad_out and returns grad_x and grad_w, one gradient per input. If backward is written with differentiable operations, create_graph records it and second derivatives work.">
<defs><marker id="r189e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r189e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">inside a custom Function</text>
<text class="s m" x="20" y="44">forward (grad disabled)</text>
<rect class="bx" x="20" y="54" width="54" height="30" rx="5"/>
<text x="47" y="74" text-anchor="middle">x</text>
<rect class="bx" x="20" y="94" width="54" height="30" rx="5"/>
<text x="47" y="114" text-anchor="middle">w</text>
<rect class="bxa" x="140" y="74" width="120" height="30" rx="5"/>
<text x="200" y="94" text-anchor="middle">forward(x, w)</text>
<rect class="bxo" x="330" y="74" width="80" height="30" rx="5"/>
<text x="370" y="94" text-anchor="middle">out</text>
<path class="ln" d="M74,69 L110,69 V84 H138" marker-end="url(#r189e)"/>
<path class="ln" d="M74,109 L110,109 V94 H138" marker-end="url(#r189e)"/>
<path class="ln" d="M260,89 H328" marker-end="url(#r189e)"/>
<text class="s m" x="370" y="122" text-anchor="middle">out.grad_fn = MyFnBackward</text>
<text class="s m" x="20" y="152">setup_context</text>
<rect class="bx" x="140" y="134" width="270" height="30" rx="5"/>
<text class="s mono" x="275" y="154" text-anchor="middle">ctx.save_for_backward(x, w)</text>
<path class="ln dash" d="M200,104 V132" marker-end="url(#r189e)"/>
<text class="h" x="20" y="196">backward (recorded if create_graph)</text>
<rect class="bx" x="20" y="208" width="90" height="30" rx="5"/>
<text x="65" y="228" text-anchor="middle">grad_out</text>
<rect class="bxa" x="160" y="208" width="130" height="30" rx="5"/>
<text x="225" y="228" text-anchor="middle">backward(ctx, g)</text>
<rect class="bxo" x="340" y="202" width="100" height="26" rx="5"/>
<text class="s" x="390" y="220" text-anchor="middle">grad_x</text>
<rect class="bxo" x="340" y="232" width="100" height="26" rx="5"/>
<text class="s" x="390" y="250" text-anchor="middle">grad_w</text>
<path class="la" d="M110,223 H158" marker-end="url(#r189e2)"/>
<path class="la" d="M290,218 L338,214" marker-end="url(#r189e2)"/>
<path class="la" d="M290,228 L338,240" marker-end="url(#r189e2)"/>
<text class="s m" x="20" y="276">one returned gradient per forward input, None if not needed</text>
<text class="s ok" x="20" y="294">gradcheck on double inputs proves the formula</text>
</svg>
<figcaption>Forward computes with grad off, ctx carries the saved tensors, and backward turns one upstream gradient into one gradient per input.</figcaption>
</figure>

## Debugging checklist

- **`.grad` is None**: the tensor is not a leaf, or `requires_grad=False`, or the loss does not depend on it. Check `is_leaf`, `requires_grad`, and the graph path.
- **`element 0 of tensors does not require grad`**: the loss has no `grad_fn`; something in the chain is detached, under `no_grad`, or built from non-float tensors.
- **`Trying to backward through the graph a second time`**: the graph was freed; re-run the forward or pass `retain_graph=True`.
- **`modified by an inplace operation`**: find the `_` op or view write; use `set_detect_anomaly(True)`.
- **`Inference tensors cannot be saved for backward`**: a tensor made in `inference_mode` leaked into training; clone it outside the block or use `no_grad` instead.
- **Loss looks fine but nothing learns**: parameters missing from the optimizer (plain Python list instead of `nn.ModuleList`), missing `zero_grad`, or a stray `detach`.

## Recall

1. What does `.backward()` actually use as the starting gradient, and what do you pass for a non-scalar output?
2. Why does `x.grad` read 12 after two backward passes, and what are the two ways to clear it?
3. Which tensors get `.grad` populated by default, and how do you get an intermediate's gradient?
4. What is the difference between `no_grad`, `detach` and `inference_mode`?
5. Why can an in-place operation make backward fail, and how does PyTorch detect it?
6. What must a custom `Function.backward` return, and how do you prove it correct?

<details><summary>Answers</summary>

1. For a scalar output the seed is 1 (∂y/∂y). For a non-scalar output you must pass `gradient`, the vector in the vector–Jacobian product; `output.sum().backward()` is the common shortcut.
2. Gradients accumulate: each backward adds into `.grad` instead of replacing it. Clear with `optimizer.zero_grad()` (keeps the allocation) or `param.grad = None` (frees it).
3. Only leaf tensors with `requires_grad=True`. Call `.retain_grad()` on a non-leaf before backward to keep its gradient.
4. `no_grad` disables recording for a block, and its outputs can be reused later as constants. `detach` cuts one tensor out of the graph while sharing its storage and version counter. `inference_mode` also disables recording but skips version/view bookkeeping, and tensors created inside cannot be used in autograd later.
5. In-place ops overwrite values that a backward node saved. Every tensor has a version counter bumped by in-place ops; the version is recorded when the tensor is saved, and checked again when backward unpacks it. A mismatch raises.
6. One gradient per forward input (or `None`), matching shapes. Prove it with `torch.autograd.gradcheck` on double-precision inputs, and `gradgradcheck` for second derivatives.

</details>

## Related on BackpropBytes

- [PyTorch Training](../notes/pytorch-training.html) — the long read of this section
- [Frameworks: TensorFlow, Keras & JAX](../notes/frameworks-tensorflow-keras-jax.html) — how the other frameworks do autodiff
- [05 Deep Learning · Full syllabus](../syllabus/05-deep-learning.html)

## Sources

- PyTorch, *Autograd mechanics*: https://docs.pytorch.org/docs/stable/notes/autograd.html
- PyTorch, *A Gentle Introduction to torch.autograd*: https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html
- PyTorch, *Automatic Differentiation with torch.autograd*: https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html
- PyTorch, *Understanding requires_grad, retain_grad, Leaf, and Non-leaf Tensors*: https://docs.pytorch.org/tutorials/beginner/understanding_leaf_vs_nonleaf_tutorial.html
- PyTorch, *Extending PyTorch*: https://docs.pytorch.org/docs/stable/notes/extending.html
- PyTorch, *PyTorch: Defining New autograd Functions*: https://docs.pytorch.org/tutorials/beginner/examples_autograd/polynomial_custom_function.html
- PyTorch, *Double Backward with Custom Functions*: https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html
- PyTorch, *Hooks for autograd saved tensors*: https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html
- PyTorch, *torch.Tensor.backward*: https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html
- PyTorch, *torch.autograd.grad*: https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html
- PyTorch, *torch.no_grad*: https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html
- PyTorch, *torch.Tensor.detach*: https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html
- PyTorch, *torch.Tensor.register_hook*: https://docs.pytorch.org/docs/stable/generated/torch.Tensor.register_hook.html
- PyTorch, *Overview of PyTorch Autograd Engine*: https://pytorch.org/blog/overview-of-pytorch-autograd-engine/
- PyTorch, *How Computational Graphs are Constructed in PyTorch*: https://pytorch.org/blog/computational-graphs-constructed-in-pytorch/
- PyTorch, *How Computational Graphs are Executed in PyTorch*: https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/
- Edward Yang, *Autograd and Mutation*: https://blog.ezyang.com/2026/03/autograd-and-mutation/
- Lernapparat, *PyTorch inplace operations*: https://lernapparat.de/pytorch-inplace
- PyTorch, *In-place operations with autograd* (forum discussion): https://discuss.pytorch.org/t/when-inplace-operation-are-allowed-and-when-not/169583
- Red Hat, *What is PyTorch?* (tape-recorder framing): https://www.redhat.com/en/topics/ai/what-is-pytorch
