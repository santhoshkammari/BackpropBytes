# 01. Signatures: the typed contract of a task

> Scope: `dspy/signatures/` (`signature.py`, `field.py`, `utils.py`, `__init__.py`). Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    U["User writes class QA(dspy.Signature)"] --> M["SignatureMeta.__new__"]
    S["User writes dspy.Signature('question -> answer')"] --> MC["SignatureMeta.__call__"]
    MC --> MS["make_signature()"]
    MS --> PS["_parse_signature()"]
    PS --> PF["_parse_field_string() via ast"]
    PF --> PT["_parse_type_node()"]
    PT --> FD["InputField / OutputField"]
    FD --> CM["pydantic create_model()"]
    M --> PFIELDS["_partition_fields()"]
    CM --> PFIELDS
    PFIELDS --> GROUPS["input_fields / output_fields"]
    GROUPS --> AD["Adapter.format() reads them"]
    GROUPS --> JSON["JSONAdapter builds a schema from them"]
```

A signature is a small class that says what a task takes in and what it gives back, with
types and descriptions. DSPy makes it a pydantic model, so it gets validation and JSON
schemas for free. Two ways exist to make one: a class body with `InputField` and
`OutputField`, or a short string like `"question -> answer"`. Both end in the same
place: a `Signature` subclass whose fields are split into inputs and outputs.

## What this part does

A `Signature` is the contract between a program and a language model call. It answers
three questions:

1. **What goes in?** Field names, Python types, descriptions, defaults.
2. **What comes out?** The same, for output fields.
3. **What is the task?** The instructions string, which defaults to a generated sentence.

The adapter (section 04) reads the signature to build the prompt. `Predict` (section 03)
reads it to validate inputs. Optimizers (sections 07 to 09) read and rewrite it to change
instructions or add fields.

`Signature` is a subclass of `pydantic.BaseModel`. It is never instantiated for a model
call in the normal path: the *class* is the signature. Field metadata lives in
`FieldInfo.json_schema_extra`, not in instance values.

## File map

| Path | What it holds |
| - | - |
| `dspy/signatures/signature.py` | `SignatureMeta` (class creation and string parsing), `Signature` (helpers such as `prepend`, `with_instructions`, `dump_state`), `ensure_signature`, `make_signature`, `_parse_signature`, `_parse_field_string`, `_parse_type_node`, `infer_prefix`. |
| `dspy/signatures/field.py` | `InputField`, `OutputField`, `move_kwargs`, deprecated old field classes. |
| `dspy/signatures/utils.py` | `get_dspy_field_type(field)` returns `"input"` or `"output"`. |
| `dspy/adapters/types/base_type.py` | `Type`, the base of DSPy custom field types (`Image`, `Tool`, `History`, ...). |

## How it works, step by step

### 1. Class syntax: `SignatureMeta.__new__`

When you write:

```python
class QA(dspy.Signature):
    """Answer briefly."""
    question: str = dspy.InputField(desc="the question")
    answer: str = dspy.OutputField()
```

Python calls the metaclass `SignatureMeta.__new__` (`signature.py`). It does five things:

1. It collects field order from the class namespace (`field_order`).
2. It reads `__annotations__`. On Python 3.14+ it uses `annotationlib` (PEP 649); earlier
   versions read the namespace directly.
3. Any field without an annotation gets `str`, and is marked
   `IS_TYPE_UNDEFINED` in its `json_schema_extra`.
4. It calls pydantic's metaclass to build the model class.
5. It calls `cls._partition_fields()` to split fields into inputs and outputs.

Then it sets the instructions. If the class has no docstring, it inherits the base
class docstring; if there is still none, `_default_instructions` builds
`"Given the fields `question`, produce the fields `answer`."`.

`_partition_fields` reads `__pydantic_fields__` and raises `TypeError` if a field was
declared without `InputField` or `OutputField`. It also fills in a default `prefix`
(from `infer_prefix(name)`) and a default `desc` of `"${name}"`. The result is stored in
`__dspy_field_groups__ = (fields, (inputs, outputs))`.

### 2. String syntax: `SignatureMeta.__call__`

`dspy.Signature("question -> answer")` does not build an instance. `SignatureMeta.__call__`
sees `cls is Signature` and calls `make_signature("question -> answer")` instead.

`make_signature` does this:

- `_parse_signature` splits the string at the single top-level `->`.
  `_split_signature` uses Python's `tokenize` so an arrow inside a quoted `Literal` value
  does not split the string.
- `_parse_field_string` parses each side by wrapping it in a fake function:
  `ast.parse(f"def f({field_string}): pass")`. The argument names become field names and
  the annotations become types.
- `_parse_type_node` walks the annotation AST. It understands names (`int`), attributes
  (`dspy.Image`), subscripts (`list[str]`, `Optional[int]`), `X | None`, tuples,
  constants, and `Field(...)` calls. Unknown names are looked up in `typing`, in the
  builtins list, then by importing a module of that name.
- Each parsed input becomes `InputField(...)`, each output `OutputField()`.
- Finally `pydantic.create_model(signature_name, __base__=Signature, __doc__=instructions, **fields)`
  builds the class.

So both syntaxes converge on one pydantic model class.

### 3. Instruction editing without mutation

`Signature` has classmethods that return **new** signature classes:

| Method | Effect |
| - | - |
| `with_instructions(text)` | Same fields, new instructions. |
| `append_instructions(text)` | Existing instructions plus a blank line plus `text`. |
| `with_updated_fields(name, type_=..., **kwargs)` | Copy fields, merge kwargs into that field's `json_schema_extra`, optionally change the annotation. |
| `prepend(name, field, type_)` / `append(...)` | Insert a field at the start or end of its input/output group. |
| `delete(name)` | Drop a field. |
| `equals(other)` | Compare fields and instructions. |
| `dump_state()` / `load_state(state)` | Save and restore a signature as JSON-friendly data. |

```mermaid
flowchart LR
    OLD["QA (original class)"] --> WI["with_instructions('Be brief.')"]
    OLD --> WU["with_updated_fields('answer', desc='short')"]
    WI --> NEW1["new class: same fields, new instructions"]
    WU --> NEW2["new class: copied fields, merged metadata"]
    OLD -.-> UNCHANGED["stays unchanged"]
    NEW1 --> P1["Predict.signature replaced"]
    NEW2 --> P1
```

This is why optimizers can "change a prompt" safely: they replace a predictor's
signature with a new class, and the original stays untouched.

### 4. Field metadata

`InputField(**kwargs)` and `OutputField(**kwargs)` are thin wrappers over `pydantic.Field`.
`move_kwargs` splits the arguments:

- DSPy names (`desc`, `prefix`, `format`, `parser`, `__dspy_field_type`, `IS_TYPE_UNDEFINED`)
  go into `json_schema_extra`.
- Everything else (`default`, `gt`, `min_length`, ...) stays a normal pydantic argument.
- Pydantic constraints are also copied as a human-readable `constraints` string
  (`"greater than: 0"`), which adapters can show to the model.

`prefix` and `format` are deprecated and only warn.

## Key data structures

| Name | Where | Main fields / meaning |
| - | - | - |
| `Signature` | `signature.py` | pydantic model subclass. Class attributes: `__doc__` (instructions), `__dspy_field_groups__`. Properties: `instructions`, `input_fields`, `output_fields`, `fields`, `signature` (the `"a, b -> c"` string). |
| `SignatureMeta` | `signature.py` | Metaclass of `Signature`. Builds classes from class bodies and from strings. |
| `FieldInfo.json_schema_extra` | pydantic | Holds `__dspy_field_type`, `desc`, `prefix`, and optional `constraints`. |

## Pseudocode

```python
# simplified from SignatureMeta and make_signature
class SignatureMeta(type(BaseModel)):
    def __call__(cls, *args, **kwargs):
        if cls is Signature:              # string form
            return make_signature(*args, **kwargs)
        return super().__call__(*args, **kwargs)   # normal class form

    def __new__(mcs, name, bases, namespace):
        annotations = namespace.get("__annotations__", {})
        for field_name, value in namespace.items():
            if isinstance(value, FieldInfo) and field_name not in annotations:
                annotations[field_name] = str        # untyped field defaults to str
        cls = super().__new__(mcs, name, bases, namespace)
        cls._partition_fields()                     # inputs vs outputs
        cls.__doc__ = cls.__doc__ or _default_instructions(cls)
        return cls

def make_signature(signature_str, instructions=""):
    fields = _parse_signature(signature_str)    # "q: str -> a: int" -> dict
    return create_model("Signature", __base__=Signature, __doc__=instructions, **fields)
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `desc=` | `InputField` / `OutputField` | Description shown to the model. Defaults to `${field_name}`. |
| Field annotation | class body or string | Python type; also feeds the JSON schema in `JSONAdapter` and value parsing in every adapter. |
| Class docstring | signature class | Instructions. Replaced by `with_instructions` during optimization. |
| `Type` subclasses | `dspy/adapters/types/` | Custom field types (`Image`, `Audio`, `Tool`, `History`, `Reasoning`, `Code`, `Citations`, ...). |
| `__dspy_reasoning_fallback` | `json_schema_extra` | Set by `ChainOfThought`: says which field name to use when native reasoning is not available. |

## How it connects

- **Down to `Predict`** (section 03): `ensure_signature(signature)` accepts a class, an
  instance, or a string, and returns a class. `Predict` stores it and checks inputs.
- **To adapters** (section 04): `format()` iterates `signature.input_fields` and
  `output_fields`, reading `desc`, `prefix`, and annotations. `JSONAdapter` turns output
  fields into a pydantic model for structured outputs.
- **To optimizers** (sections 07 to 09): `BootstrapFewShot` adds demos to predictors;
  `COPRO`, `MIPROv2`, `GEPA` and `SIMBA` replace instructions with
  `with_instructions` or `with_updated_fields`.
- **To saved programs** (section 02): `Predict.dump_state` stores `signature.dump_state()`.

## Not confirmed

- None.
