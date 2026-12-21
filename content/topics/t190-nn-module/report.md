# 190 — nn.Module

**Part:** Deep Learning
**Section:** PyTorch & the Training Loop
**Status:** done
**Started:** 2026-12-21
**Method:** Read the source → probe the behaviour → cross-check the docs.

## What we are looking at

`nn.Module` is the base class of every layer, loss and model in `torch.nn`. It has two jobs: **register state** (parameters, buffers, child modules) and **define a call**. Registration is the clever part. When you write `self.fc = nn.Linear(8, 4)`, PyTorch's `__setattr__` intercepts the assignment and files that object in a private dict. Every other feature you know — `.parameters()`, `.state_dict()`, `.to(device)`, `.train()`, optimizer parameter groups, `.named_modules()` — is a walk over those dicts. Nothing is scanned later; the assignment itself is the hook.

---

## Deep reads

### Source 1: `torch/nn/modules/module.py` (installed torch 2.13.0, 3053 lines)
**Path:** `/home/ng6309/.local/lib/python3.10/site-packages/torch/nn/modules/module.py`

- `__init__` creates `_parameters`, `_buffers`, `_modules`, `_non_persistent_buffers_set`, the hook dicts and `training = True`. It writes them with `super().__setattr__` on purpose: its own `__setattr__` is the thing being set up, so it cannot be used yet.
- `__setattr__` dispatches on the value type in a fixed order: `Parameter` → `_parameters`; `Module` → `_modules`; `Buffer`, or a name already in `_buffers` → `_buffers`; everything else → a plain attribute in `__dict__`.
- `__getattr__` is the fallback for names not found normally: it checks `_parameters`, then `_buffers`, then `_modules`, then raises `AttributeError`.
- `__call__` is `_wrapped_call_impl` → `_call_impl`, which runs hooks around `forward()` and has a fast path that calls `forward` directly when no hooks exist.
- `_named_members` is the shared engine under `named_parameters` / `named_buffers`: it walks `named_modules()`, and for each member builds `module_prefix + "." + key`.
- `state_dict()` is built by `_save_to_state_dict` from `_parameters` and `_buffers` (skipping non-persistent buffers), then recursing into every child with its name as prefix. It does not deduplicate.
- `apply(fn)` is `for module in self.children(): module.apply(fn)` and then `fn(self)` — post-order, children first.

### Source 2: PyTorch docs, `torch.nn.Module`
**URL:** https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html

- "Base class for all neural network modules." Submodules assigned as regular attributes are registered, and `__init__()` of the parent must be called before assigning anything.
- `forward` "should be overridden by all subclasses", but users should call the module, not `forward`, because the call path runs hooks.
- Documents `register_buffer`, `register_parameter`, `add_module`, `get_submodule`, `get_parameter`, `apply`, `train`, `eval`, `to`, `state_dict`, `load_state_dict`, `named_modules`, `named_parameters`, `named_buffers`, `children`, `modules`, `parameters`, `buffers`.
- `train(mode=True)` sets the training flag on the module and all children; `eval()` is equivalent to `train(False)`.

### Source 3: PyTorch docs, `torch.nn` overview
**URL:** https://docs.pytorch.org/docs/2.16/nn.html

- `Parameter` is "a kind of Tensor that is to be considered a module parameter"; `Buffer` is "a kind of Tensor that should not be considered a model parameter".
- The `torch.nn` namespace is the "basic building blocks for graphs": containers (`Sequential`, `ModuleList`, `ModuleDict`, `ParameterList`, `ParameterDict`), layers, losses, and `functional`.

### Source 4: PyTorch notes, "Modules"
**URL:** https://docs.pytorch.org/docs/2.16/notes/modules.html

- Modules are "building blocks of stateful computation", tightly integrated with autograd, and easy to transform (save/restore, move devices, prune, quantize).
- The note shows a custom `MyLinear(weight, bias)` module and the recommended `nn.Sequential` composition, then says: for anything past the simplest case, define a custom module for full control.

### Source 5: `torch.nn.Sequential`, `ModuleList`, `ModuleDict`
**URLs:** https://docs.pytorch.org/docs/2.16/generated/torch.nn.Sequential.html · https://docs.pytorch.org/docs/2.16/generated/torch.nn.ModuleList.html · https://docs.pytorch.org/docs/2.16/generated/torch.nn.ModuleDict.html

- `Sequential`: chains modules; accepts modules or an `OrderedDict[str, Module]` (names come from the dict); `forward` feeds each output into the next; supports `append`, indexing, slicing.
- `ModuleList`: "holds submodules in a list"; indexable and iterable; registered so all `Module` methods see them; **no `forward`**.
- `ModuleDict`: same idea keyed by string; ordered by insertion; rejects keys containing `"."`.
- Docs state the difference plainly: a `ModuleList` is a list for storing modules, while the layers in a `Sequential` are connected in a cascading way.

### Source 6: `torch.nn.parameter.Parameter`
**URL:** https://docs.pytorch.org/docs/2.16/generated/torch.nn.parameter.Parameter.html

- `Parameter(data=None, requires_grad=True)` is a `Tensor` subclass with a special property: assigned as a module attribute, it is automatically added to `parameters()`. Assigning a plain Tensor has no such effect, deliberately, because plain tensors are often just cached state.

### Source 7: `torch.optim` and `Optimizer.add_param_group`
**URLs:** https://docs.pytorch.org/docs/2.16/optim.html · https://docs.pytorch.org/docs/2.16/generated/torch.optim.Optimizer.add_param_group.html

- An optimizer takes an iterable of `Parameter`s, `(name, Parameter)` pairs, or dicts. Each dict defines a parameter group and must have a `params` key; other keys override that group's hyperparameters.
- The docs' own example separates bias parameters into a group with `weight_decay = 0`.
- Parameters must have a deterministic order (no sets, no dict-value iterators).
- `add_param_group` adds a group later, e.g. to unfreeze layers during fine-tuning.

### Source 8: `torch.nn.functional`
**URL:** https://docs.pytorch.org/docs/2.16/nn.functional.html

- `F.linear`, `F.relu`, `F.dropout`, `F.cross_entropy` and friends are stateless functions. The `torch.nn` layer classes are wrappers that hold the state and call these functions in `forward`.
- `F.dropout(input, p=0.5, training=True, inplace=False)` defaults `training=True`; `nn.Dropout` instead reads `self.training`, which `eval()` turns off.

### Source 9: "What is torch.nn really?" (Jeremy Howard, fast.ai)
**URL:** https://pytorch.org/tutorials/beginner/nn_tutorial.html

- Builds the same model four ways: raw tensors and manual gradients, then `nn.functional`, then `nn.Module`, then `nn.Sequential`/optimizer. Shows that `nn.Module` is convenience, not magic: the math is the same and the module mainly holds parameters and defines `forward`.
- Demonstrates `self.parameters()` as the bridge from a module to the optimizer.

### Source 10: "What is a state_dict" recipe
**URL:** https://docs.pytorch.org/tutorials/recipes/recipes/what_is_state_dict.html

- `state_dict` maps each layer to its parameter tensor; only layers with learnable parameters and registered buffers have entries. Optimizers also have a `state_dict` with their state and hyperparameters.

### Source 11: forum and blog cross-checks
**URLs:**
- https://discuss.pytorch.org/t/when-should-i-use-nn-modulelist-and-when-should-i-use-nn-sequential/5463
- https://discuss.pytorch.org/t/weight-decay-only-for-weights-of-nn-linear-and-nn-conv/114348
- https://discuss.pytorch.org/t/case-for-calling-forward-manually/222547
- https://dev-discuss.pytorch.org/t/pytorch-hooks-part-2-nn-module-hooks/250
- https://mlinterviewnotes.com/courses/pytorch/10-nn-module-internals/
- https://kernels.rudrite.com/pytorch/modules/what-the-object-holds

- Forum: a plain Python list of modules leaves the optimizer with "no parameters"; `ModuleList` exists to make them visible. `ModuleList` has no `forward`.
- Forum and `optim` docs: weight decay is commonly applied to weights only, with biases and normalization parameters excluded.
- Forum and docs: calling `forward()` directly skips hooks; call the module.
- `dev-discuss` (albanD): `__call__` is required so hooks and JIT tracing work; the call path handles pre-hooks, forward, forward hooks, backward hooks.
- mlinterviewnotes and Rudrite Kernels both state: `named_parameters()` deduplicates tied weights by identity, while `state_dict()` keeps every alias name over the same storage; `apply` is children-first. Both match the probes below.

---

## Point notes

### 1. nn.Module: The Building Block That Registers Itself

A `Parameter` is a `Tensor` subclass. That is the whole marker: same storage, same math, plus the fact that `Module.__setattr__` recognises it. A plain `torch.Tensor` assigned to `self.w` is just an attribute; it does not show up in `parameters()`, does not move with `.to()`, and is not saved in `state_dict()`.

`Module.__setattr__` is a type dispatch. In order:

1. `isinstance(value, Parameter)` → register in `_parameters`.
2. the name is already a parameter → only a `Parameter` or `None` may replace it, otherwise `TypeError`.
3. `isinstance(value, Module)` → register in `_modules`.
4. the name is already a child module → only a `Module` or `None` may replace it.
5. `isinstance(value, Buffer)` or the name is already a buffer → `_buffers`.
6. otherwise → `object.__setattr__`, a normal attribute.

Every branch first removes the name from the other registries and from `__dict__`, so one name means one thing. Before `super().__init__()` the registries do not exist yet, and assignment raises `AttributeError: cannot assign parameters before Module.__init__() call`.

<figure class="dg">
<svg viewBox="0 0 500 380" role="img" aria-label="Module.__setattr__ dispatch. A Parameter goes to _parameters, a Module to _modules, a Buffer or an existing buffer name to _buffers, and anything else becomes a plain attribute in __dict__.">
<defs><marker id="t190d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Assignment is registration</text>
<text class="mono s m" x="20" y="46">self.fc = nn.Linear(8, 4)</text>
<rect class="bxa" x="30" y="60" width="250" height="34" rx="6"/>
<text class="mono" x="155" y="82" text-anchor="middle">Module.__setattr__</text>
<path class="ln" d="M155,94 V116" marker-end="url(#t190d1a)"/>
<rect class="bx" x="30" y="116" width="250" height="36" rx="6"/>
<text class="mono s" x="155" y="139" text-anchor="middle">isinstance(v, Parameter)</text>
<rect class="bxo" x="340" y="116" width="140" height="36" rx="6"/>
<text class="mono s" x="410" y="139" text-anchor="middle">_parameters</text>
<path class="ln" d="M280,134 H340" marker-end="url(#t190d1a)"/>
<path class="ln" d="M155,152 V180" marker-end="url(#t190d1a)"/>
<text class="s m" x="166" y="170">no</text>
<rect class="bx" x="30" y="180" width="250" height="36" rx="6"/>
<text class="mono s" x="155" y="203" text-anchor="middle">isinstance(v, Module)</text>
<rect class="bxo" x="340" y="180" width="140" height="36" rx="6"/>
<text class="mono s" x="410" y="203" text-anchor="middle">_modules</text>
<path class="ln" d="M280,198 H340" marker-end="url(#t190d1a)"/>
<path class="ln" d="M155,216 V244" marker-end="url(#t190d1a)"/>
<text class="s m" x="166" y="234">no</text>
<rect class="bx" x="30" y="244" width="250" height="36" rx="6"/>
<text class="mono s" x="155" y="267" text-anchor="middle">Buffer, or name in _buffers</text>
<rect class="bxo" x="340" y="244" width="140" height="36" rx="6"/>
<text class="mono s" x="410" y="267" text-anchor="middle">_buffers</text>
<path class="ln" d="M280,262 H340" marker-end="url(#t190d1a)"/>
<path class="ln" d="M155,280 V308" marker-end="url(#t190d1a)"/>
<text class="s m" x="166" y="298">no</text>
<rect class="bx" x="30" y="308" width="250" height="36" rx="6"/>
<text class="mono s" x="155" y="331" text-anchor="middle">anything else</text>
<rect class="bx" x="340" y="308" width="140" height="36" rx="6"/>
<text class="mono s" x="410" y="331" text-anchor="middle">__dict__ (plain)</text>
<path class="ln" d="M280,326 H340" marker-end="url(#t190d1a)"/>
<text class="s m" x="300" y="318">else</text>
</svg>
<figcaption>Only Parameter, Module and Buffer values are registered; everything else stays an ordinary Python attribute.</figcaption>
</figure>

The read side is `__getattr__`, which only runs when normal attribute lookup fails. It checks `_parameters`, `_buffers`, then `_modules`, which is why `self.fc` works even though `fc` is not in `self.__dict__`.

Names may not contain `"."`: `register_parameter`, `register_buffer` and `add_module` reject it with `KeyError`, because the dot is the separator in every full name.

### 2. Module Basics

The minimum a layer must do:

```python
class Scale(nn.Module):
    def __init__(self, dim):
        super().__init__()                 # always first
        self.w = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.w
```

`forward` is your code; `__call__` is the entry point. `Module.__call__ = _wrapped_call_impl`, which goes to `_call_impl`: fast path (no hooks) calls `forward` directly, slow path runs forward pre-hooks, `forward`, then forward hooks. Calling `model.forward(x)` yourself skips all hooks — confirmed by probe: a pre-hook that zeroed the input had no effect on a direct `forward` call.

`train()` / `eval()`: `train(mode=True)` sets `self.training = mode` on this module and recursively on every child, then returns `self`. `eval()` is exactly `train(False)`. Layers that behave differently in training (Dropout, BatchNorm) read `self.training` in their own `forward`. `train(False)` and `eval()` are the same switch.

`.to(device=..., dtype=...)`: `Module.to` calls `_apply(fn)`, which recurses into children, applies `fn` to every parameter and buffer, and returns `self`. So the module version is in place, unlike tensor `.to()`, which returns a new tensor:

```python
m.to(torch.float64) is m        # True
t.to(torch.float64) is t        # False, t is unchanged
```

Two gotchas, both verified: `.to(dtype)` only casts floating and complex tensors, so an integer buffer (a step counter) stays `int64`; and a plain tensor attribute is not a buffer, so it does not move at all.

`zero_grad(set_to_none=True)` is the default: after it, `p.grad is None`, not a zero tensor. That saves memory and is why code must check `if p.grad is not None`.

`state_dict()` / `load_state_dict()`: the first returns an `OrderedDict` of dotted name → detached tensor for every parameter and persistent buffer. It is a shallow copy of references, not a snapshot: mutating a tensor in the dict mutates the model. `load_state_dict(sd, strict=True)` copies values into the existing tensors under `no_grad`; `strict=False` returns `_IncompatibleKeys(missing_keys, unexpected_keys)` instead of raising.

Other basics worth naming: `requires_grad_()`, `register_buffer`, `register_parameter`, `add_module`, `get_submodule`, `get_parameter`, `extra_repr`, and `_get_name`.

### 3. Sequential vs Functional

`nn.Linear` is a small module: it stores `weight` and `bias` as parameters and its `forward` is `F.linear(x, self.weight, self.bias)`. `nn.ReLU` wraps `F.relu`; `nn.Dropout` wraps `F.dropout` but passes `training=self.training`, while a raw `F.dropout` call defaults to `training=True` and will still drop in eval unless you pass the flag.

`nn.Sequential` is a container whose `forward` is the chain: output of child `0` into child `1`, and so on. Its children are named `"0"`, `"1"`, … (or the keys of an `OrderedDict`), which is why checkpoint keys look like `head.1.weight`. It is indexable (`seq[0]`), sliceable, and `append`-able.

The functional style is the same math with the state in your hands:

```python
seq = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))

W1, b1 = seq[0].weight, seq[0].bias
W2, b2 = seq[2].weight, seq[2].bias
y = F.linear(F.relu(F.linear(x, W1, b1)), W2, b2)   # equal to seq(x)
```

Probe: both give the same output (`allclose` true) and 114 numbers for 4→16→2. The difference is not the numbers, it is the ownership: `Sequential` registers the tensors, names them, saves them, moves them; functional code leaves all of that to you.

<figure class="dg">
<svg viewBox="0 0 500 260" role="img" aria-label="Left: nn.Sequential holding Linear 4 to 16, ReLU and Linear 16 to 2 as registered children. Right: the same math written with F.linear and F.relu on tensors you own. Both use 114 numbers and give the same output.">
<defs><marker id="t190d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="250" y="22" text-anchor="middle">same math, same numbers</text>
<rect class="bx" x="20" y="40" width="210" height="210" rx="6"/>
<rect class="bx" x="270" y="40" width="210" height="210" rx="6"/>
<text class="h" x="125" y="62" text-anchor="middle">nn.Sequential</text>
<text class="h" x="375" y="62" text-anchor="middle">functional</text>
<rect class="bxa" x="45" y="80" width="160" height="30" rx="4"/>
<text class="mono s" x="125" y="100" text-anchor="middle">Linear(4, 16)</text>
<rect class="bxa" x="45" y="130" width="160" height="30" rx="4"/>
<text class="mono s" x="125" y="150" text-anchor="middle">ReLU()</text>
<rect class="bxa" x="45" y="180" width="160" height="30" rx="4"/>
<text class="mono s" x="125" y="200" text-anchor="middle">Linear(16, 2)</text>
<path class="ln" d="M125,110 V130" marker-end="url(#t190d3a)"/>
<path class="ln" d="M125,160 V180" marker-end="url(#t190d3a)"/>
<text class="s m" x="125" y="230" text-anchor="middle">holds the parameters</text>
<text class="mono s m" x="125" y="244" text-anchor="middle">114 numbers</text>
<text class="mono s" x="282" y="88">h = F.linear(x, W1, b1)</text>
<text class="mono s" x="282" y="118">h = F.relu(h)</text>
<text class="mono s" x="282" y="148">z = F.linear(h, W2, b2)</text>
<text class="s m" x="375" y="190" text-anchor="middle">W1, b1, W2, b2 are tensors</text>
<text class="s m" x="375" y="208" text-anchor="middle">you move, save and name them</text>
<text class="mono s m" x="375" y="226" text-anchor="middle">also 114 numbers</text>
</svg>
<figcaption>Sequential registers the tensors for you; functional code is the same computation with the state left in your hands.</figcaption>
</figure>

`ModuleList` and `ModuleDict` sit between the two styles: they register modules (so `parameters()`, `.to()`, `state_dict()` see them) but have no `forward`. You write the loop. Rule of thumb: a fixed chain → `Sequential`; branching, residual, reuse or a loop → custom module with `ModuleList`/`ModuleDict`; one stateless op → `F.*`.

### 4. Custom Block Composition

A block is a module that composes other modules:

```python
class Block(nn.Module):
    def __init__(self, dim, p=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, dim)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return x + self.drop(self.fc2(self.act(self.fc1(self.norm(x)))))
```

The rules that matter:

- `super().__init__()` first, every time. Assigning before it fails.
- Assign submodules as attributes. A plain Python list of modules is invisible: probe showed `parameters()` returns 0 for `self.layers = [Linear, Linear, Linear]` and 6 for the same thing in `nn.ModuleList`.
- Inside `forward`, call children as `self.fc1(x)`, not `self.fc1.forward(x)`, so their hooks run too.
- Reusing one instance (`self.a = lin; self.b = lin`) ties the weights: one tensor, two call sites, gradients summed. That is how embedding and output head share a matrix.
- Override `extra_repr()` to put constructor facts into `repr` (e.g. `in_features=4, out_features=2, bias=True`).
- Compose at every level: `nn.Sequential(Block(d), Block(d))`, `nn.ModuleList([Block(d) for _ in range(depth)])`, or a `ModuleDict({"enc": ..., "dec": ...})`.
- Initialization is a separate pass: `@torch.no_grad() def init(m): ...; model.apply(init)`.

The repr is built from the tree: `repr(module)` prints the module, then every child indented by name, using each child's `extra_repr`. It is the cheapest way to see what you actually built.

### 5. Nested Modules

A module is a node with a dict of children. The tree is the model. Nested containers are just deeper nodes:

```
Net
├── embed: Linear
├── blocks: ModuleList
│   ├── 0: Block
│   │   ├── norm: LayerNorm
│   │   ├── fc1: Linear
│   │   ├── act: GELU
│   │   ├── fc2: Linear
│   │   └── drop: Dropout
│   └── 1: Block
└── head: Sequential
    ├── 0: LayerNorm
    └── 1: Linear
```

Three different walks, each with its own rule:

| call | includes | order | duplicates |
| --- | --- | --- | --- |
| `children()` / `named_children()` | direct children only | registration | n/a |
| `modules()` / `named_modules()` | self and all descendants | parent before child (pre-order) | removed by default |
| `parameters()` / `named_parameters()` | all parameters | depth-first | removed by default |
| `apply(fn)` | every submodule and self | children before parent (post-order) | follows the tree |

The root module appears in `named_modules()` under the empty name `""`. `modules(remove_duplicate=False)` and `named_modules(remove_duplicate=False)` show a shared subtree once per path.

Everything that transforms a module uses the same recursion: `.to()`, `.float()`, `.train()`, `.eval()`, `.requires_grad_()`, `.apply()`. They only see registered children. That is the practical reason the plain-list bug is silent: the forward pass still works, but the optimizer and `.to()` miss the layers.

Shared modules have one identity and many paths:

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A single Linear assigned to both a and b. named_parameters lists a.weight and a.bias once, while state_dict contains a.weight, a.bias, b.weight and b.bias, all pointing at the same storage.">
<defs><marker id="t190d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One module, two names</text>
<text class="mono s m" x="20" y="46">self.a = lin; self.b = lin</text>
<rect class="bx" x="70" y="70" width="90" height="32" rx="4"/>
<text class="mono" x="115" y="91" text-anchor="middle">a</text>
<rect class="bx" x="320" y="70" width="90" height="32" rx="4"/>
<text class="mono" x="365" y="91" text-anchor="middle">b</text>
<rect class="bxa" x="150" y="140" width="180" height="36" rx="4"/>
<text class="mono" x="240" y="163" text-anchor="middle">one Linear</text>
<path class="ln" d="M115,102 L200,140" marker-end="url(#t190d4a)"/>
<path class="ln" d="M365,102 L280,140" marker-end="url(#t190d4a)"/>
<rect class="bx" x="20" y="200" width="210" height="70" rx="6"/>
<text class="h" x="125" y="222" text-anchor="middle">named_parameters()</text>
<text class="mono s" x="125" y="242" text-anchor="middle">a.weight, a.bias</text>
<text class="s m" x="125" y="260" text-anchor="middle">seen once</text>
<rect class="bx" x="250" y="200" width="210" height="70" rx="6"/>
<text class="h" x="355" y="222" text-anchor="middle">state_dict()</text>
<text class="mono s" x="355" y="242" text-anchor="middle">a.weight ... b.weight</text>
<text class="s m" x="355" y="260" text-anchor="middle">both names, one storage</text>
<path class="ln" d="M200,176 L125,200" marker-end="url(#t190d4a)"/>
<path class="ln" d="M280,176 L355,200" marker-end="url(#t190d4a)"/>
</svg>
<figcaption>Tied weights are one parameter under two names: the parameter walk deduplicates, the state dict does not.</figcaption>
</figure>

### 6. Parameter Naming and Access

Every parameter name is a path from the root: `blocks.1.fc2.weight`. `_named_members` builds it:

```python
for module_prefix, module in self.named_modules(prefix=prefix):
    for k, v in get_members_fn(module):
        name = module_prefix + ("." if module_prefix else "") + k
        yield name, v
```

So the name is not stored anywhere; it is computed by walking. Renaming an attribute renames the checkpoint keys, which is why attribute names are part of the model's public contract.

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="The module tree flattened by named_modules: root Net under the empty name, then embed, blocks, blocks.0, blocks.0.norm, blocks.0.fc1, blocks.1, blocks.1.fc1 highlighted, head and head.0. The dotted name is the path from the root.">
<text class="h" x="20" y="24">named_modules() walks the tree</text>
<text class="s m" x="20" y="42">parent first, then children</text>
<text class="mono s" x="30" y="70">''</text>
<text class="s m" x="340" y="70">Net</text>
<text class="mono s" x="50" y="96">embed</text>
<text class="s m" x="340" y="96">Linear</text>
<text class="mono s" x="50" y="122">blocks</text>
<text class="s m" x="340" y="122">ModuleList</text>
<text class="mono s" x="70" y="148">blocks.0</text>
<text class="s m" x="340" y="148">Block</text>
<text class="mono s" x="90" y="174">blocks.0.norm</text>
<text class="s m" x="340" y="174">LayerNorm</text>
<text class="mono s" x="90" y="200">blocks.0.fc1</text>
<text class="s m" x="340" y="200">Linear</text>
<text class="mono s" x="70" y="226">blocks.1</text>
<text class="s m" x="340" y="226">Block</text>
<rect class="bxa" x="20" y="236" width="300" height="24" rx="4"/>
<text class="mono s" x="90" y="252">blocks.1.fc1</text>
<text class="s m" x="340" y="252">Linear</text>
<text class="mono s" x="50" y="278">head</text>
<text class="s m" x="340" y="278">Sequential</text>
<text class="mono s" x="70" y="304">head.0</text>
<text class="s m" x="340" y="304">Linear</text>
<text class="s m" x="20" y="336">the dotted name is the path from the root</text>
</svg>
<figcaption>Each row is a module; the name on the left is exactly the attribute path used by parameters, buffers and checkpoints.</figcaption>
</figure>

Rules and consequences:

- `named_parameters(prefix="", recurse=True, remove_duplicate=True)`. Deduplication uses a `memo` set of tensor identities, first name wins. `remove_duplicate=False` lists aliases too (probe: `a.weight, a.bias, b.weight, b.bias`).
- `parameters()` is `named_parameters()` with the names dropped. Its order is deterministic: registration order, depth-first.
- `named_buffers()` includes non-persistent buffers; `state_dict()` does not.
- `get_parameter("blocks.1.fc2.bias")`, `get_submodule("blocks.1.fc2")` fetch one object by path (error message: ``Linear has no attribute `nope` ``).
- `prefix` on `named_parameters` lets you extract a subtree's names without building a new module.
- `state_dict()` keeps every alias: a tied weight appears as `a.weight` and `b.weight`, both referencing one storage. Loading writes the same tensor twice, which is harmless only if the values agree.
- Wrappers change names: DDP adds `module.`, `torch.compile` adds `_orig_mod.`. That is the usual cause of "all keys unexpected" on load.

### 7. Parameter Groups

`optimizer = AdamW(model.parameters(), lr=1e-3)` puts everything in one group. An optimizer actually stores a list of group dicts:

```python
optimizer.param_groups == [
    {"params": [...], "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8,
     "weight_decay": 0.01, "amsgrad": False, ...}
]
```

Pass dicts instead of tensors and each dict becomes a group. Every group must have `params`; other keys override the optimizer defaults for that group only. The standard use is a different learning rate per layer, or no weight decay for biases and normalization parameters:

```python
decay, no_decay = [], []
for name, p in model.named_parameters():
    (no_decay if p.ndim < 2 else decay).append(p)

opt = torch.optim.AdamW([
    {"params": decay, "weight_decay": 0.01},
    {"params": no_decay, "weight_decay": 0.0},
], lr=1e-3)
```

The `ndim < 2` rule is a shortcut: linear and conv weights are matrices, biases are vectors, LayerNorm/BatchNorm scales and shifts are vectors. Embedding tables are 2-D and do get decay; if you want to skip them, match on names too. Probe on the `Net` above: 6 tensors in the decay group, 12 in the no-decay group.

<figure class="dg">
<svg viewBox="0 0 500 270" role="img" aria-label="named_parameters is split by shape into two optimizer groups: 2-D weights go to group 0 with weight decay 0.01, and 1-D biases and normalization parameters go to group 1 with weight decay 0. The probe found 6 and 12 tensors.">
<defs><marker id="t190d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One list, two groups</text>
<text class="s m" x="20" y="44">split by shape, then pass two dicts</text>
<rect class="bxa" x="20" y="58" width="200" height="32" rx="6"/>
<text class="mono s" x="120" y="79" text-anchor="middle">named_parameters()</text>
<rect class="bx" x="20" y="100" width="200" height="130" rx="6"/>
<text class="mono s" x="35" y="124">fc1.weight</text>
<text class="s m" x="205" y="124" text-anchor="end">(2-D)</text>
<text class="mono s" x="35" y="154">fc1.bias</text>
<text class="s m" x="205" y="154" text-anchor="end">(1-D)</text>
<text class="mono s" x="35" y="184">norm.weight</text>
<text class="s m" x="205" y="184" text-anchor="end">(1-D)</text>
<text class="mono s" x="35" y="214">norm.bias</text>
<text class="s m" x="205" y="214" text-anchor="end">(1-D)</text>
<rect class="bxo" x="290" y="72" width="190" height="76" rx="6"/>
<text class="h" x="385" y="96" text-anchor="middle">group 0</text>
<text class="mono s" x="385" y="118" text-anchor="middle">weight_decay 0.01</text>
<text class="s m" x="385" y="138" text-anchor="middle">6 tensors</text>
<rect class="bx" x="290" y="170" width="190" height="76" rx="6"/>
<text class="h" x="385" y="194" text-anchor="middle">group 1</text>
<text class="mono s" x="385" y="216" text-anchor="middle">weight_decay 0.0</text>
<text class="s m" x="385" y="236" text-anchor="middle">12 tensors</text>
<path class="ln" d="M220,115 C250,115 260,110 290,110" marker-end="url(#t190d5a)"/>
<text class="s m" x="255" y="103" text-anchor="middle">2-D and up</text>
<path class="ln" d="M220,190 C250,190 260,208 290,208" marker-end="url(#t190d5a)"/>
<text class="s m" x="255" y="182" text-anchor="middle">1-D</text>
</svg>
<figcaption>A shape test turns one parameter iterator into two optimizer groups with different weight decay.</figcaption>
</figure>

Details that bite:

- A parameter in two groups raises `ValueError: some parameters appear in more than one parameter group`. `named_parameters()` deduplicates tied weights, so this is less likely if you use it.
- Order must be deterministic (no sets, no dict-value iterators).
- `add_param_group` adds a group later, e.g. to unfreeze a backbone; it receives the optimizer defaults.
- Optimizer `state_dict()` stores group hyperparameters plus per-parameter state keyed by index. Loading it into a model with a different group structure misreads the state.
- `zero_grad()` defaults to `set_to_none=True` (see above), and `step()` reads only parameters that have gradients.

### 8. Module Introspection

The module tree is a full data structure, so you can ask it questions without running a forward pass:

| question | call |
| --- | --- |
| what does the model look like? | `print(model)`, `model.extra_repr()` |
| which modules exist, with names? | `model.named_modules()` |
| direct children only? | `model.named_children()` |
| how many parameters, where? | `sum(p.numel() for p in model.parameters())`, `model.named_parameters()` |
| what will be saved? | `list(model.state_dict())` |
| what non-persistent state exists? | `model.named_buffers()` vs `state_dict()` |
| one object by path? | `model.get_submodule("blocks.1.fc2")` |
| is it in train mode? | `model.training`, `child.training` |
| per-layer hook? | `m.register_forward_hook(fn)` → handle, `handle.remove()` |
| custom init everywhere? | `model.apply(init_fn)` |

Two walks look similar but differ in direction:

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left, named_modules visits Net, blocks, blocks.0, then blocks.0.fc1, parent first. Right, apply(fn) calls fn on blocks.0.fc1, then blocks.0, then blocks, then Net, children first.">
<text class="h" x="20" y="24">Two orders of the same tree</text>
<rect class="bx" x="20" y="44" width="210" height="190" rx="6"/>
<rect class="bx" x="250" y="44" width="210" height="190" rx="6"/>
<text class="h" x="125" y="68" text-anchor="middle">named_modules()</text>
<text class="s m" x="125" y="86" text-anchor="middle">parent first</text>
<text class="mono s" x="40" y="116">1  Net</text>
<text class="mono s" x="40" y="142">2  blocks</text>
<text class="mono s" x="40" y="168">3  blocks.0</text>
<text class="mono s" x="40" y="194">4  blocks.0.fc1</text>
<text class="h" x="355" y="68" text-anchor="middle">apply(fn)</text>
<text class="s m" x="355" y="86" text-anchor="middle">children first</text>
<text class="mono s" x="270" y="116">1  blocks.0.fc1</text>
<text class="mono s" x="270" y="142">2  blocks.0</text>
<text class="mono s" x="270" y="168">3  blocks</text>
<text class="mono s" x="270" y="194">4  Net</text>
<text class="s m" x="240" y="258" text-anchor="middle">naming walks down; init and .to() act on the way back up</text>
</svg>
<figcaption>named_modules is pre-order (parent first); apply is post-order (children first), which is why initialization sees every child already done.</figcaption>
</figure>

Hooks are the runtime introspection tool. `register_forward_pre_hook` can rewrite the input tuple, `register_forward_hook` can rewrite the output, and both return a `RemovableHandle`. They fire only through `__call__`. `register_full_backward_hook` sees gradients of the module's inputs and outputs as one node, however many ops `forward` runs.

`state_dict()` is also an introspection tool: its keys are the exact set of tensors that will be saved, and comparing it with `named_parameters()` plus `named_buffers()` tells you what is missing (non-persistent buffers) or duplicated (tied weights).

---

## Numbers from the probes

| probe | result |
| --- | --- |
| `self.layers = [Linear, Linear, Linear]` | `parameters()`: 0 |
| same in `nn.ModuleList` | `parameters()`: 6 |
| one `Linear` shared as `a` and `b` | `named_parameters()`: `a.weight, a.bias`; `state_dict()`: `a.weight, a.bias, b.weight, b.bias` |
| shared module in `named_modules()` | 2 entries by default, 3 with `remove_duplicate=False` |
| `apply` order on `M` with child `Linear` | `['Linear', 'M']` (post-order) |
| `nn.Sequential(4→16→2)` | 114 numbers, equal to manual `F.linear` |
| parameter groups on `Net` | 6 tensors with decay, 12 without |
| non-persistent buffer | in `named_buffers()`, not in `state_dict()` |
| `load_state_dict(strict=False)` | `missing_keys=['lin.bias']`, `unexpected_keys=['extra']` |
| `module.to(torch.float64)` | params and float buffers cast; plain tensor attr stays `float32`; `long` buffer stays `int64` |
| `module.to(...) is module` | `True` (in place, returns self) |
| `state_dict()` tensor mutated in place | model weight changes too (shallow references) |
| assigning a tensor over `weight` | `TypeError: cannot assign 'torch.FloatTensor' as parameter 'weight'` |
| assigning before `super().__init__()` | `AttributeError: cannot assign parameters before Module.__init__() call` |
| registering a buffer twice | silently overwrites (the name is already in `_buffers`) |

## The single fact

`nn.Module` is a registration protocol: `__setattr__` routes objects into `_parameters`, `_buffers` and `_modules`, and every other feature — dotted names, `state_dict`, `.to()`, `train()/eval()`, `apply()`, optimizer groups, hooks — is a walk over those three dicts. If a module is not in the dicts, PyTorch does not know it exists.

## Source list

1. `torch/nn/modules/module.py` — installed torch 2.13.0 (primary)
2. https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html
3. https://docs.pytorch.org/docs/2.16/nn.html
4. https://docs.pytorch.org/docs/2.16/notes/modules.html
5. https://docs.pytorch.org/docs/2.16/generated/torch.nn.Sequential.html
6. https://docs.pytorch.org/docs/2.16/generated/torch.nn.ModuleList.html
7. https://docs.pytorch.org/docs/2.16/generated/torch.nn.ModuleDict.html
8. https://docs.pytorch.org/docs/2.16/generated/torch.nn.parameter.Parameter.html
9. https://docs.pytorch.org/docs/2.16/optim.html
10. https://docs.pytorch.org/docs/2.16/generated/torch.optim.Optimizer.add_param_group.html
11. https://docs.pytorch.org/docs/2.16/nn.functional.html
12. https://pytorch.org/tutorials/beginner/nn_tutorial.html
13. https://docs.pytorch.org/tutorials/recipes/recipes/what_is_state_dict.html
14. https://discuss.pytorch.org/t/when-should-i-use-nn-modulelist-and-when-should-i-use-nn-sequential/5463
15. https://discuss.pytorch.org/t/weight-decay-only-for-weights-of-nn-linear-and-nn-conv/114348
16. https://discuss.pytorch.org/t/case-for-calling-forward-manually/222547
17. https://dev-discuss.pytorch.org/t/pytorch-hooks-part-2-nn-module-hooks/250
18. https://mlinterviewnotes.com/courses/pytorch/10-nn-module-internals/
19. https://kernels.rudrite.com/pytorch/modules/what-the-object-holds
20. https://huggingface.co/docs/safetensors/torch_shared_tensors
