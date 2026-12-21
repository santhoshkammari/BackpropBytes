# 02. Modules, Predictions and Examples: the program object model

> Scope: `dspy/primitives/` (`module.py`, `base_module.py`, `prediction.py`, `example.py`), `dspy/predict/parameter.py`, `dspy/utils/saving.py`, `dspy/utils/pickle_by_value.py`. Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    BM["BaseModule: walks the attribute tree"] --> M["Module: user program, has forward()"]
    M --> PM["ProgramMeta: builds every instance"]
    M --> P["Predict: one LM call (section 03)"]
    P --> PARAM["Parameter: marker base class"]
    EX["Example: dict-like data row"] --> PRED["Prediction: Example plus completions"]
    PRED --> COMP["Completions: one list per field"]
    M --> SAVE["save() / load() via BaseModule"]
    SAVE --> JSON["state JSON or pickle"]
    SAVE --> PKL["whole program.pkl (cloudpickle)"]
```

Every DSPy program is a tree of `Module` objects. `Predict` is the leaf that calls a language model. Data moves through the tree as `Example` objects (input rows) and `Prediction` objects (outputs). `BaseModule` supplies the tree walking and the save/load code that every node shares.

## What this part does

This subsystem is the object model of a DSPy program:

- **`Module`** is the base class you subclass. It gives `__call__`, `forward`, `save`, `load`, `batch`, `set_lm`, and the tools optimizers use to find and replace predictors.
- **`BaseModule`** is the generic container logic: find all parameters (predictors) and all sub-modules by walking attributes, lists, tuples and dicts. It also holds the serialization methods.
- **`Parameter`** is an empty marker class. Anything that is a `Parameter` is something an optimizer can tune. `Predict` and `Module` subclasses that need tuning inherit it.
- **`Example`** is one data row, like a pandas row or a HuggingFace dataset item. It behaves as both a dict and an object.
- **`Prediction`** is an `Example` that also carries all model completions and token usage.

The input is a Python object tree that the user builds. The output is the same tree, callable, inspectable, optimizable, and savable to disk.

## File map

| Path | What it holds |
| - | - |
| `dspy/primitives/module.py` | `ProgramMeta` metaclass, `Module`, `set_attribute_by_name`. |
| `dspy/primitives/base_module.py` | `BaseModule`: `named_parameters`, `named_sub_modules`, `parameters`, `deepcopy`, `reset_copy`, `dump_state`, `load_state`, `save`, `load`. |
| `dspy/primitives/prediction.py` | `Prediction` and `Completions`. |
| `dspy/primitives/example.py` | `Example`. |
| `dspy/predict/parameter.py` | `Parameter`, two lines. |
| `dspy/utils/saving.py` | `load(path)`: load a whole saved program, and `get_dependency_versions`. |
| `dspy/utils/pickle_by_value.py` | `serialize_by_value(modules)`: context manager used when saving a program. |

## How it works, step by step

### 1. `ProgramMeta` makes every Module instance safe

`Module` uses a metaclass, `ProgramMeta`. Its `__call__` does not call `cls(...)` normally:

1. It calls `cls.__new__(cls, ...)` to create the object without running `__init__`.
2. It calls `Module._base_init(obj)`, which sets `_compiled = False`, `callbacks = []`, `history = []`.
3. It then calls `cls.__init__(obj, ...)`, so the user's `__init__` runs after the base attributes exist.
4. Finally it checks `callbacks` and `history` again, in case the user's `__init__` replaced them.

The result: a subclass that forgets `super().__init__()` still works. This matters because users write many small module classes.

### 2. `Module.__call__` is the entry point, not `forward`

`__call__` is decorated with `@with_callbacks` (section 06). It does three things:

1. Reads `settings.caller_modules`, copies the list, appends `self`. The copy is stored back with `settings.context(caller_modules=...)`. This is how a predictor knows which modules called it.
2. If `settings.track_usage` is on and no usage tracker is already active, it wraps the call in `track_usage()`.
3. Calls `self.forward(*args, **kwargs)` (or `aforward` in `acall`).

`Module.__getattribute__` warns when code calls `.forward()` directly instead of the module. It checks the immediate caller frame name to avoid walking the whole stack.

`__getstate__` and `__setstate__` drop `history` and `callbacks` when pickling, and restore empty lists on load.

### 3. Walking the tree: `named_parameters` and `named_sub_modules`

`BaseModule.named_parameters()` returns `(name, value)` pairs for every `Parameter` reachable from `self`. The walk is over `self.__dict__`:

- A `Parameter` value is added under its attribute name.
- A `dspy.Module` value is descended into, unless it is compiled (`_compiled` true), in which case it is frozen.
- Lists and tuples are walked by index (`name[0]`).
- Dicts are walked by key (`name['key']`).
- A `visited` set of object ids stops the same predictor from being returned twice.

`Module.named_predictors()` filters that list to `Predict` instances. `predictors()`, `map_named_predictors(func)`, `set_lm(lm)` and `get_lm()` are built on top.

`named_sub_modules(type_=None, skip_compiled=False)` is a breadth-first search with a `deque`, yielding every sub-module by its full dotted path. It is used for traversal where you want modules, not only predictors.

```mermaid
flowchart LR
    ROOT["program"] --> A["self.qa: Predict"]
    ROOT --> L["self.steps: list"]
    ROOT --> D["self.by_name: dict"]
    L --> L0["steps[0]: Predict"]
    L --> L1["steps[1]: Module"]
    D --> DK["by_name['x']: Predict"]
    L1 --> L1A["sub: Predict"]
    A --> OUT["named_parameters yields full paths"]
    L0 --> OUT
    DK --> OUT
    L1A --> OUT
```

### 4. `Example`: a dict that also has attributes

`Example` is a plain Python class (it imports `BaseModel` but does not subclass it). Its state is:

- `_store`: the field dict.
- `_demos`: few-shot demos attached to this example.
- `_input_keys`: the set of field names marked as inputs, or `None`.

`__getattr__` and `__setattr__` route non-underscore, non-class names to `_store`. So `ex.question` and `ex["question"]` are the same. Keys starting with `dspy_` are treated as internal and hidden from `keys()`, `values()`, `items()` and `len()`.

`with_inputs(*keys)` returns a copy with `_input_keys` set. `inputs()` returns a new `Example` with only those fields and raises `ValueError` if `with_inputs` was never called. `labels()` is everything else. `copy(**kwargs)`, `without(*keys)` and `toDict()` complete the container API.

### 5. `Prediction` and `Completions`

`Prediction` subclasses `Example`, deletes `_demos` and `_input_keys` (it is never a training row), and adds:

- `_completions`: a `Completions` object holding every sampled completion.
- `_lm_usage`: token usage for the call.

`Prediction.from_completions(list_or_dict, signature=None)` builds one. `Completions` stores a dict of field name to list of values. `completions[0]` returns a `Prediction` for the first sample. `Prediction._store` is the first sample of each field.

`Prediction` defines `__float__`, arithmetic (`+`, `/`) and comparisons (`<`, `>`, ...) on the `score` field. That lets `BestOfN` and `Ensemble` compare predictions like numbers.

### 6. Saving and loading

`BaseModule.save(path, save_program=False, modules_to_serialize=None)`:

- **State mode** (`save_program=False`): `dump_state()` returns `{name: param.dump_state()}` for every parameter. It is written as JSON if the suffix is `.json`, or cloudpickled if `.pkl`. A `metadata` key records the Python, DSPy and cloudpickle versions.
- **Program mode** (`save_program=True`): the whole object is cloudpickled to `<dir>/program.pkl`, plus `metadata.json`. `serialize_by_value(modules_to_serialize)` makes cloudpickle store named user modules by value, not by reference.

`load(path)`:

1. Reads the file (JSON or pickle).
2. Compares saved dependency versions with the current ones and logs a warning on mismatch.
3. Calls `load_state(state)`.

`load_state` first applies the state to a deep copy as a trial run. If that raises, the real object is untouched.

`dspy.load(path)` (`dspy/utils/saving.py`) is the program-level loader for `save_program=True` output. It refuses pickles unless `allow_pickle=True`.

## Key data structures

| Class | File | Main state / meaning |
| - | - | - |
| `BaseModule` | `base_module.py` | No fields. Methods to walk the tree and to save/load. |
| `Module` | `module.py` | `callbacks: list`, `history: list`, `_compiled: bool`. |
| `ProgramMeta` | `module.py` | Metaclass. Builds instances with `_base_init` first. |
| `Parameter` | `predict/parameter.py` | Empty marker class. |
| `Example` | `example.py` | `_store: dict`, `_demos: list`, `_input_keys: set or None`. |
| `Prediction` | `prediction.py` | Inherits `Example`, adds `_completions`, `_lm_usage`. |
| `Completions` | `prediction.py` | `_completions: dict[str, list]`, `signature`. |

## Pseudocode

```python
# simplified from ProgramMeta, Module.__call__ and BaseModule.named_parameters
class ProgramMeta(type):
    def __call__(cls, *args, **kwargs):
        obj = cls.__new__(cls)
        Module._base_init(obj)          # _compiled, callbacks, history
        cls.__init__(obj, *args, **kwargs)
        return obj

class Module(BaseModule, metaclass=ProgramMeta):
    def _base_init(self):
        self._compiled, self.callbacks, self.history = False, [], []

    @with_callbacks
    def __call__(self, *args, **kwargs):
        callers = list(settings.caller_modules or []) + [self]
        with settings.context(caller_modules=callers):
            with track_usage() if settings.track_usage else nullcontext():
                return self.forward(*args, **kwargs)

def named_parameters(self):
    out, visited = [], set()
    def walk(name, value):
        if isinstance(value, Parameter) and id(value) not in visited:
            visited.add(id(value)); out.append((name, value))
        elif isinstance(value, Module) and not value._compiled:
            for n, v in value.__dict__.items(): walk(name + "." + n, v)
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value): walk(f"{name}[{i}]", v)
        elif isinstance(value, dict):
            for k, v in value.items(): walk(f"{name}[{k!r}]", v)
    for n, v in self.__dict__.items(): walk(n, v)
    return out
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `callbacks=` | `Module.__init__` | List of callback handlers for this module tree. |
| `_compiled = True` | any module | Freezes it: optimizers and `named_parameters` skip it. Set by `Teleprompter.compile` on the returned student. |
| `save_program=` | `save()` | Save the architecture (pickle) or only the state (JSON/pickle). |
| `modules_to_serialize=` | `save()` | User modules to serialize by value. |
| `allow_pickle=` / `allow_unsafe_lm_state=` | `load()` / `dspy.load()` | Trust gates for untrusted files. |
| `num_threads`, `max_errors`, `timeout`, `straggler_limit` | `Module.batch` | Forwarded to `Parallel` (section 13). |

## How it connects

- **Down to `Predict`** (section 03): `Predict` is a `Module` and a `Parameter`. Its `forward` calls the adapter and returns a `Prediction.from_completions`.
- **To signatures** (section 01): `Predict.dump_state` stores the signature's `dump_state`; optimizers replace signatures on predictors found with `named_predictors`.
- **To settings and callbacks** (section 06): `__call__` pushes `caller_modules` into settings context and is wrapped by callbacks; `track_usage` comes from `dspy/utils/usage_tracker.py`.
- **To optimizers** (sections 08 and 09): every optimizer uses `named_predictors`, `map_named_predictors`, `deepcopy` and `reset_copy` to find, clone and rewrite the student program.
- **To evaluation** (section 11): `Evaluate` passes `Example.inputs()` to the program and compares the returned `Prediction` with `Example.labels()`.

## Not confirmed

- None.
