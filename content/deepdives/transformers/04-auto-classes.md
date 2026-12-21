# 04. Auto classes and the model registry

> Scope: `src/transformers/models/auto/` (`auto_factory.py`, `auto_mappings.py`, `configuration_auto.py`, `modeling_auto.py`, `tokenization_auto.py`, `processing_auto.py`, `image_processing_auto.py`, `video_processing_auto.py`, `feature_extraction_auto.py`, `__init__.py`). Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart LR
    A["User code: AutoModelForCausalLM.from_pretrained"] --> B["AutoConfig.from_pretrained"]
    B --> C["CONFIG_MAPPING: model_type to config class name"]
    C --> D["Qwen3Config instance"]
    D --> E["_LazyAutoMapping: config class to model class"]
    E --> F["import transformers.models.qwen3"]
    F --> G["Qwen3ForCausalLM"]
    G --> H["model_class.from_pretrained"]
```

- A checkpoint is a folder of files, not a Python class. The Auto classes turn a folder or a repo id into the right class.
- One string, `model_type`, is the join key between every component.
- Each mapping stores class **names**, not classes. The class is imported only when it is needed.
- `AutoModelForCausalLM.from_pretrained(path)` is really two lookups: a config lookup, then a model lookup.
- The same idea repeats for tokenizers, processors, image processors, video processors and feature extractors.

## What this part does

`src/transformers/models/auto/` is the registry of the library. It answers one question many times: "given this checkpoint, which class should I build?". The checkpoint carries JSON files that describe itself. The registry reads those files, finds a key, and looks the key up in a table.

The input is usually a string: a Hub repo id such as `"Qwen/Qwen3-8B"`, or a local directory, or a path to one JSON file. The input can also be an already-built config object, as in `AutoModel.from_config(config)`. The output is an instance of a concrete class, such as `Qwen3Config`, `Qwen3ForCausalLM` or `Qwen2Tokenizer`.

The public entry points are the auto classes themselves:

- `AutoConfig.from_pretrained` and `AutoConfig.for_model` (`configuration_auto.py`).
- `AutoModel.from_pretrained` and the task-specific classes such as `AutoModelForCausalLM`, `AutoModelForSequenceClassification`, `AutoModelForImageTextToText` (`modeling_auto.py`).
- `AutoTokenizer.from_pretrained` (`tokenization_auto.py`).
- `AutoProcessor.from_pretrained` (`processing_auto.py`).
- `AutoImageProcessor.from_pretrained` (`image_processing_auto.py`).
- `AutoVideoProcessor.from_pretrained` (`video_processing_auto.py`).
- `AutoFeatureExtractor.from_pretrained` (`feature_extraction_auto.py`).

At this commit there are 56 auto classes in the package. `modeling_auto.py` holds 50 of them: 49 subclass `_BaseAutoModelClass`, and `AutoBackbone` subclasses `_BaseAutoBackboneClass`. The other six are `AutoConfig`, `AutoTokenizer`, `AutoProcessor`, `AutoImageProcessor`, `AutoVideoProcessor`, `AutoFeatureExtractor`.

Why so many? Because a checkpoint is not one object. It is a config, a model, a tokenizer, and often an image processor, a video processor, a feature extractor and a processor. Each component has its own file and its own table. Then, inside the model component, the class also depends on the task: the base model, the causal-LM head, the classification head and the detection head are different classes with different outputs. One auto class per component and task keeps each name honest about what it returns.

## File map

| path | what it does |
| --- | --- |
| `src/transformers/models/auto/auto_factory.py` | Defines `_BaseAutoModelClass`, `_BaseAutoBackboneClass` and `_LazyAutoMapping`, the lazy config-to-class mapping used by every component. |
| `src/transformers/models/auto/auto_mappings.py` | Generated tables of plain strings: `CONFIG_MAPPING_NAMES`, `SPECIAL_MODEL_TYPE_TO_MODULE_NAME` and the processor/extractor mapping names. No imports of model code. |
| `src/transformers/models/auto/configuration_auto.py` | Defines `CONFIG_MAPPING`, `_LazyConfigMapping`, `AutoConfig`, `model_type_to_module_name` and `config_class_to_model_type`. |
| `src/transformers/models/auto/modeling_auto.py` | Defines the `MODEL_*_MAPPING_NAMES` tables, the 55 `_LazyAutoMapping` objects and the 50 `AutoModel*` classes. |
| `src/transformers/models/auto/tokenization_auto.py` | Defines `TOKENIZER_MAPPING_NAMES`, `TOKENIZER_MAPPING`, `AutoTokenizer`, `get_tokenizer_config` and `tokenizer_class_from_name`. |
| `src/transformers/models/auto/processing_auto.py` | Defines `PROCESSOR_MAPPING`, `AutoProcessor` and `processor_class_from_name`; composes the other auto classes as fallbacks. |
| `src/transformers/models/auto/image_processing_auto.py` | Defines `AutoImageProcessor`, backend selection (`torchvision` or `pil`), and config readers for `preprocessor_config.json`. |
| `src/transformers/models/auto/video_processing_auto.py` | Defines `AutoVideoProcessor` and `get_video_processor_config` for `video_preprocessor_config.json`. |
| `src/transformers/models/auto/feature_extraction_auto.py` | Defines `AutoFeatureExtractor` and `get_feature_extractor_config` for audio-style `preprocessor_config.json`. |
| `src/transformers/models/auto/__init__.py` | Generated `_LazyModule` shim. It lists the sibling modules and defers their import. |

Two files outside this folder matter for this section. `src/transformers/models/__init__.py` is the lazy module that holds one entry per model family. `utils/check_auto.py` is the generator that writes `auto_mappings.py`.

## How it works, step by step

### The join key is `model_type`

Every config class declares a class attribute `model_type`. For example, `BertConfig` in `src/transformers/models/bert/configuration_bert.py` has `model_type = "bert"`. `CONFIG_MAPPING_NAMES` is a table from that string to the config class name: `("bert", "BertConfig")`.

The same string keys the other tables. `MODEL_MAPPING_NAMES["bert"]` is `"BertModel"`. `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["llama"]` is `"LlamaForCausalLM"`. `TOKENIZER_MAPPING_NAMES["bert"]` is `"BertTokenizer" if is_tokenizers_available() else None`.

So the registry is a set of parallel dictionaries that share one key space. A model type that is missing from one table is simply not supported for that component.

`model_type_to_module_name` in `configuration_auto.py` converts the key to a folder name. It first checks `SPECIAL_MODEL_TYPE_TO_MODULE_NAME`, then replaces `-` with `_`, then adds a `deprecated.` prefix for names in `DEPRECATED_MODELS`. This is how `"audio-spectrogram-transformer"` reaches the folder `audio_spectrogram_transformer`, and how `"clip_text_model"` reaches `clip`.

### `AutoConfig.from_pretrained`: from `config.json` to a config class

`config.json` is the first file read. `CONFIG_NAME` is `"config.json"` in `src/transformers/utils/__init__.py`.

The call path inside `AutoConfig.from_pretrained` (`configuration_auto.py`) is:

1. Set `kwargs["_from_auto"] = True` and `kwargs["name_or_path"] = pretrained_model_name_or_path`. Later code uses `_from_auto` to build the Hub user agent.
2. Pop `trust_remote_code` and `code_revision`.
3. Resolve `revision` to one commit with `resolve_revision`. The comment in the code says this keeps the config and the remote code from the same repository state.
4. Call `PreTrainedConfig.get_config_dict(...)`. It returns `config_dict` and `unused_kwargs`.
5. Compute three flags: `has_remote_code` (an `auto_map` key with `"AutoConfig"`), `has_local_code` (`model_type` is in `CONFIG_MAPPING`), and `explicit_local_code` (local code whose class does not live in `transformers.`).
6. If remote code exists, resolve `trust_remote_code` with `resolve_trust_remote_code` and, if it is trusted, load the class with `get_class_from_dynamic_module`, call `config_class.register_for_auto_class()`, then `config_class.from_pretrained(...)`.
7. Else if `"model_type"` is in `config_dict`, pick the class from `CONFIG_MAPPING` and return `config_class.from_dict(config_dict, **unused_kwargs)`.
8. Else raise `ValueError("Unrecognized model in ... Should have a model_type key in its config.json")`.

Step 7 has two details worth knowing. First, there is a heuristic: if `model_type` is `"mistral"` and `layer_types` is in the dict, the code logs an info line and treats the model as `"ministral"`. Second, a `KeyError` from the mapping is turned into a long `ValueError` that tells the user to upgrade `transformers` or install from source.

Note what the fallback is at this commit. There is no pattern matching on the checkpoint name. If `model_type` is absent, the load fails. The docstrings still say "falling back to using pattern matching on `pretrained_model_name_or_path`", but the code has no such branch. The mapping's `_LazyConfigMapping.__getitem__` also raises `KeyError(key)` for an unknown key.

`CONFIG_MAPPING` is a `_LazyConfigMapping`, an `OrderedDict` subclass over `CONFIG_MAPPING_NAMES`. Its `__getitem__` does the real import:

```python
value = self._mapping[key]                 # "BertConfig"
module_name = model_type_to_module_name(key)  # "bert"
self._modules[module_name] = importlib.import_module(f".{module_name}", "transformers.models")
return getattr(self._modules[module_name], value)
```

If the attribute is not in the model module, it falls back to the top-level `transformers` module. That covers entries that point at another family's class.

`AutoConfig.register(model_type, config, exist_ok=False)` is the write path. It first checks that `config.model_type == model_type`, then calls `CONFIG_MAPPING.register`. `_LazyConfigMapping.register` refuses a key that already exists unless `exist_ok` is true, and stores the class in `_extra_content`. Extra content wins over the generated table.

### `_LazyAutoMapping`: from config class to model class

`_LazyAutoMapping` in `auto_factory.py` is the heart of the registry. It is an `OrderedDict` subclass keyed by config **class**, with class objects as values. It is built from two tables of names:

```python
MODEL_MAPPING = _LazyAutoMapping(CONFIG_MAPPING_NAMES, MODEL_MAPPING_NAMES)
```

The constructor stores `_config_mapping` and `_model_mapping` and builds `_reverse_config_mapping = {v: k for k, v in config_mapping.items()}`. That reverse table goes from a config class **name** to a model type. It also sets `self._model_mapping._model_mapping = self`, a back-reference that `auto_class_update` later uses to generate docstrings from the name table.

`__getitem__(key)` is called with a config class, for example `Qwen3Config`. It works in three steps:

1. If `key` is in `_extra_content`, return that. This is what `register()` writes.
2. Look up `model_type = self._reverse_config_mapping[key.__name__]`. If that model type is in `_model_mapping`, load the named class from the model module.
3. Otherwise, scan every model type whose config name equals `key.__name__` and return the first one that has an entry. This handles the case where two model types share one config class.

If nothing matches, it raises `KeyError`.

`_load_attr_from_module(model_type, attr)` does the import. It converts the model type to a folder name with `model_type_to_module_name`, imports `transformers.models.<folder>` once, caches it in `self._modules`, and calls `getattribute_from_module(module, attr)`. That helper handles `None`, tuples and dicts. If the name is not in the model module, it retries on the top-level `transformers` module.

`keys()`, `values()`, `items()` and `__len__` all resolve names through the same loader. `__len__` returns the size of the intersection of config keys and model keys, plus the registered extras. `__contains__` is cheap: it checks the reverse table and the model table without importing anything.

`register(key, value, exist_ok=False)` has a subtle guard. If the key is a native `transformers.` config class and `exist_ok` is false, it returns without registering. The comment explains why: a remote custom class that reuses a native config must not permanently remap that config in the same session, or a later `trust_remote_code=False` call would get the wrong class.

### `_BaseAutoModelClass.from_pretrained` and `from_config`

Every `AutoModel*` class is a small shell:

```python
class AutoModelForCausalLM(_BaseAutoModelClass):
    _model_mapping = MODEL_FOR_CAUSAL_LM_MAPPING
```

`__init__` raises `OSError`, so these classes can only be used through the class methods. `from_pretrained` is inherited from `_BaseAutoModelClass` in `auto_factory.py`.

`from_pretrained` does the following, in order:

1. Build `hub_kwargs` with `cache_dir`, `force_download`, `local_files_only`, `proxies`, `subfolder` and `_from_auto=True`.
2. Pop `code_revision` and `adapter_kwargs`, and drop the obsolete `_commit_hash`.
3. Resolve the revision once with `resolve_revision`.
4. If PEFT is available, look for an adapter config with `find_adapter_config_file`. When an adapter is found and the path is not a complete model, replace the path with `adapter_config["base_model_name_or_path"]` and resolve the revision again.
5. If `config` is not already a `PreTrainedConfig`, pop `torch_dtype="auto"`, `dtype="auto"` and a `quantization_config` that is not `None`, then call `AutoConfig.from_pretrained(..., return_unused_kwargs=True)`. The popped values are re-injected into `kwargs` afterwards so the model's own `from_pretrained` sees them.
6. Compute `has_remote_code`, `has_local_code` and `explicit_local_code`, then resolve `trust_remote_code`. Store it back in `kwargs`.
7. Branch.

The remote branch loads the class from the Hub module, registers it if the config was not already mapped, calls `model_class.register_for_auto_class(auto_class=cls)`, adds the generation mixin, and returns `model_class.from_pretrained(...)`. The local branch picks the class with `_get_model_class`, does a text-config swap, and returns `model_class.from_pretrained(pretrained_model_name_or_path, *model_args, config=config, **hub_kwargs, **kwargs)`.

That last line is the answer to "how does `AutoModel.from_pretrained` delegate". The auto class does no weight loading at all. It builds the config, picks the class, and hands everything to `PreTrainedModel.from_pretrained` in `modeling_utils.py`. That is the subject of section 03 (§03).

`_get_model_class(config, model_mapping)` is small and important:

```python
supported_models = model_mapping[type(config)]
if not isinstance(supported_models, (list, tuple)):
    return supported_models
name_to_model = {model.__name__: model for model in supported_models}
for arch in getattr(config, "architectures", []):
    if arch in name_to_model:
        return name_to_model[arch]
return supported_models[0]
```

Most entries are single class names. A few are tuples. At this commit `MODEL_MAPPING_NAMES["funnel"]` is `("FunnelModel", "FunnelBaseModel")`, and three image-classification entries have several variants, such as `("deit", ("DeiTForImageClassification", "DeiTForImageClassificationWithTeacher"))`. `config.architectures` chooses between them. If it does not match, the first entry is the default.

The text-config swap handles composite configs. If the chosen model class declares `config_class` equal to `config.sub_configs["text_config"]`, the auto class replaces `config` with `config.get_text_config()`. It also copies `quantization_config` from the parent config when it is not `None`. There is a TODO in the code about module prefixes in this copy.

`from_config(config)` follows the same shape but skips the Hub: no path, no revision, no weights. It ends in `model_class._from_config(config, **kwargs)`.

Two more pieces live in `auto_factory.py`. `_BaseAutoBackboneClass.from_pretrained` pops `use_timm_backbone` and checks `hf_api().repo_exists(...)`. If the repo does not exist, it builds a `TimmBackboneConfig` and loads a timm backbone. Otherwise it falls back to the normal path. `auto_class_update(cls, checkpoint_for_example, head_doc)` rewrites the docstrings of each auto class. It copies `from_config` and `from_pretrained` with `copy_func`, fills in the model list with `replace_list_option_in_docstrings`, and rebinds them as class methods. That is why `help(AutoModelForCausalLM)` lists the model types of its mapping, 207 of them at this commit.

```mermaid
sequenceDiagram
    participant U as User code
    participant A as AutoModelForCausalLM
    participant C as AutoConfig
    participant M as _LazyAutoMapping
    participant P as PreTrainedModel
    U->>A: from_pretrained path
    A->>A: resolve_revision and adapter probe
    A->>C: from_pretrained with return_unused_kwargs
    C-->>A: config instance
    A->>M: mapping of type config
    M->>M: import the qwen3 folder
    M-->>A: Qwen3ForCausalLM
    A->>P: model_class.from_pretrained config
    P-->>U: model
```

### `trust_remote_code` and dynamic modules

Remote code is code shipped inside the model repo, usually in `modeling_<name>.py` and `configuration_<name>.py`. The checkpoint declares it in `config.json`:

```json
"auto_map": {"AutoConfig": "configuration_x.XConfig",
             "AutoModelForCausalLM": "modeling_x.XForCausalLM"}
```

The auto class checks `cls.__name__ in config.auto_map`. Note that this is keyed by the exact auto class name, so `AutoModelForCausalLM` and `AutoModel` can map to different files.

Then `resolve_trust_remote_code` in `dynamic_module_utils.py` decides. Its rules, read from the code:

- If `trust_remote_code` is `None` and local code exists, it becomes `False`. Local code wins by default.
- If it is `None`, remote code exists and `TIME_OUT_REMOTE_CODE > 0`, the user is asked interactively, with a 15-second `SIGALRM` timeout.
- If it is `None` and the timeout is zero, the code raises.
- At the end, if remote code exists, local code does not, and trust is false, it raises `ValueError` with a message that tells the user to pass `trust_remote_code=True`.

When trust is given, `get_class_from_dynamic_module` copies the module files into the Hub modules cache (`HF_MODULES_CACHE`, default `$HF_HOME/modules`), checks the relative imports, and imports the class. The security checks and the cache layout are covered in §01.

The `explicit_local_code` flag is the guard against remote code taking over a native class. If the config already maps to a class that is registered but not defined in `transformers.`, the local registered class wins even with trust enabled.

### `AutoTokenizer`

`tokenization_auto.py` holds `TOKENIZER_MAPPING_NAMES` with 286 entries and `TOKENIZER_MAPPING = _LazyAutoMapping(CONFIG_MAPPING_NAMES, TOKENIZER_MAPPING_NAMES)`.

A value can be `None`. That means the tokenizer needs a backend that is not installed, usually `sentencepiece`. For example, `("marian", "MarianTokenizer" if is_sentencepiece_available() else None)`.

`AutoTokenizer.from_pretrained` is much longer than the model version because tokenizer metadata is messy in the wild. The order of decisions:

1. Pop `config`, set `_from_auto=True`.
2. Pop and **ignore** `use_fast`. The comment says "V5: Always use fast tokenizers, ignore use_fast parameter". In this version there is no slow-versus-fast choice at load time.
3. Pop `tokenizer_type`, `trust_remote_code`, `code_revision`, `mistral_format`, and read `gguf_file`.
4. If `mistral_format=True`, return `MistralCommonBackend.from_pretrained`.
5. Resolve the revision.
6. If `tokenizer_type` is given, look it up in `TOKENIZER_MAPPING_NAMES` and return that class.
7. If a GGUF file is given, build the config from GGUF metadata.
8. Else get the config: `AutoConfig.from_pretrained`, and on `(ValueError, OSError)` fall back to `PreTrainedConfig.from_pretrained`.
9. Read `tokenizer_config.json` with `get_tokenizer_config`, and take `tokenizer_class` and `auto_map["AutoTokenizer"]`.
10. Apply heuristics. A few model ids in `MODEL_IDS_TO_TOKENIZERS_BACKEND` are forced to `TokenizersBackend`. A declared `LlamaTokenizer` with a ByteLevel `tokenizer.json` is loaded as `TokenizersBackend`. A hub class that disagrees with the registered class is checked, with `MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS` as the override list.
11. If remote code is declared and trusted, load it.
12. Else if `tokenizer_config.json` named a class, use it. Else if `config.tokenizer_class` exists, use it. Else unwrap `EncoderDecoderConfig` to its encoder and, when a model type is known, use `TOKENIZER_MAPPING.get(type(config), TokenizersBackend)`.

`tokenizer_class_from_name(class_name)` turns a string into a class. It checks the registered dictionaries (`REGISTERED_TOKENIZER_CLASSES`, `REGISTERED_FAST_ALIASES`), scans `TOKENIZER_MAPPING_NAMES`, checks `TOKENIZER_MAPPING._extra_content`, then the top-level `transformers` module. As a v5 compatibility step it also retries a `...Fast` name without the suffix.

`AutoTokenizer.register(config_class, tokenizer_class=None, slow_tokenizer_class=None, fast_tokenizer_class=None)` accepts the old slow/fast arguments. It records the classes in the registered dictionaries and calls `TOKENIZER_MAPPING.register`. The tokenizer internals are covered in §07.

### The multimodal auto classes

`AutoImageProcessor`, `AutoVideoProcessor`, `AutoFeatureExtractor` and `AutoProcessor` follow the same recipe with different files and a richer value type.

The mapping values for image and video processors are dictionaries from **backend** to class name, for example `("qwen2_vl", {"pil": "Qwen2VLImageProcessorPil", "torchvision": "Qwen2VLImageProcessor"})`. `getattribute_from_module` walks the dict and resolves each name, so `IMAGE_PROCESSOR_MAPPING[Qwen2VLConfig]` returns a dict of classes.

The config files:

- `preprocessor_config.json` holds `image_processor_type` and/or `feature_extractor_type`. `IMAGE_PROCESSOR_NAME` and `FEATURE_EXTRACTOR_NAME` are both that file name.
- `video_preprocessor_config.json` holds `video_processor_type`.
- `processor_config.json` holds `processor_class`, and can hold a nested `"image_processor"` dict.
- `tokenizer_config.json` can also hold `processor_class`.

`AutoImageProcessor.from_pretrained` first reads `preprocessor_config.json` through `ImageProcessingMixin.get_image_processor_dict`. If that class is missing, it tries `feature_extractor_type` and rewrites the name, for example `XFeatureExtractor` becomes `XImageProcessor`. If it still has no class, it reads `config.json` and checks `config.image_processor_type`. Then `_resolve_backend(backend, use_fast, base_class_name)` picks `"torchvision"` or `"pil"`. `use_fast` is deprecated and only warns. The default is `torchvision` when it is installed, else `pil`. One exception: a processor listed in `DEFAULT_TO_PIL_BACKEND_IMAGE_PROCESSORS` defaults to `pil`. That list is the four Lanczos processors when torchvision is older than 0.27, and empty otherwise. Finally it tries the remote class, then the explicit class, then `IMAGE_PROCESSOR_MAPPING`.

`AutoProcessor.from_pretrained` is the composite case. It looks for `processor_class` in `processor_config.json`, then `preprocessor_config.json` read as an image processor, then `video_preprocessor_config.json`, then `preprocessor_config.json` again read as a feature extractor, then `tokenizer_config.json`, then `config.json`. It resolves the name with `processor_class_from_name`, handles remote code, and then falls back to `PROCESSOR_MAPPING[type(config)]`. If none of those work, it tries `AutoTokenizer`, `AutoImageProcessor`, `AutoVideoProcessor` and `AutoFeatureExtractor` in turn, each with its own `*_kwargs` split out by `_pop_sub_processor_kwargs`. The processor classes themselves are covered in §08.

### The lazy import chain

```mermaid
flowchart TD
    I["import transformers"] --> L["_LazyModule in __init__"]
    L --> S["define_import_structure scans the package files"]
    S --> N["AutoModelForCausalLM is a known name"]
    N --> G["first attribute access: __getattr__"]
    G --> M["import transformers.models.auto.modeling_auto"]
    M --> T["mapping tables hold plain strings"]
    T --> R["from_pretrained: _LazyAutoMapping.__getitem__"]
    R --> F["import transformers.models.qwen3 only"]
```

`src/transformers/models/__init__.py` is not a normal module. Under `TYPE_CHECKING` it lists 581 model packages with `from .<name> import *`. At runtime it replaces itself in `sys.modules` with a `_LazyModule` built from `define_import_structure(__file__)`.

`_LazyModule.__getattr__` in `utils/import_utils.py` does the work. The first time a name is requested, it finds the module that owns it (`_class_to_module`), imports that module, caches the value on itself with `setattr`, and returns it. Later accesses are plain attribute reads.

This keeps import time low for one reason: nothing is imported until it is named. `modeling_auto.py` imports only `auto_factory` and `configuration_auto`, and those import only `configuration_utils`, `dynamic_module_utils`, `utils` and `auto_mappings`. The mapping tables are strings. A folder such as `qwen3` is imported only when a Qwen3 config is looked up in a mapping. Loading a checkpoint touches one or a few families, not 581.

There is one small exception to the "no model imports" rule. `tokenization_auto.py` imports `EncoderDecoderConfig` from `..encoder_decoder` at module level, because it needs `isinstance(config, EncoderDecoderConfig)`.

### Registering a new model, as a contributor

The registry is generated, so the contributor edits the source of truth and regenerates.

1. Create `src/transformers/models/<name>/` with `configuration_<name>.py`, `modeling_<name>.py` and `__init__.py`. The config class sets `model_type = "<name>"`. The package `__init__.py` exports the names through `__all__`.
2. Add the family to `src/transformers/models/__init__.py`. This file is generated by `utils/check_inits.py --fix_and_overwrite`.
3. Add the model entries in `modeling_auto.py`: at least `MODEL_MAPPING_NAMES`, plus one entry per task head the model supports, such as `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES`. Add the tokenizer to `TOKENIZER_MAPPING_NAMES` if it has one, and the processor, image processor, video processor or feature extractor to their tables.
4. Regenerate `auto_mappings.py` with `python utils/check_auto.py --fix_and_overwrite`. The header of `auto_mappings.py` says this explicitly: do not edit it by hand.

`utils/check_auto.py` walks every model package, reads the config class with `ast`, finds `model_type`, and rebuilds `CONFIG_MAPPING_NAMES`. Then it derives the other tables. It also fails when `CONFIG_MAPPING_NAMES` has duplicate keys or duplicate values, because the auto classes assume close to a one-to-one mapping between model type and config class.

## Key data structures

| structure | fields | meaning |
| --- | --- | --- |
| `_LazyConfigMapping` (`configuration_auto.py`) | `_mapping`, `_extra_content`, `_modules` | `OrderedDict` model type to config class. `_mapping` holds names, `_extra_content` holds registered classes, `_modules` caches imported model modules. |
| `CONFIG_MAPPING` | instance of the above | 867 live keys at this commit: 856 generated, 10 non-standard added in `configuration_auto.py`, plus `gpt-sw3`. |
| `_LazyAutoMapping` (`auto_factory.py`) | `_config_mapping`, `_reverse_config_mapping`, `_model_mapping`, `_extra_content`, `_modules` | `OrderedDict` config class to model class. `_reverse_config_mapping` maps config class name to model type. |
| `_BaseAutoModelClass` | `_model_mapping` | Class attribute. Each `AutoModel*` sets it to one `_LazyAutoMapping`. |
| `_LazyAutoMappingValue` | type alias | `tuple[type[Any] | None, type[Any] | None]`. History of the slow/fast tokenizer pair. |

The tables in `auto_mappings.py` and their sizes at this commit:

| table | entries | example |
| --- | --- | --- |
| `CONFIG_MAPPING_NAMES` | 856 | `("bert", "BertConfig")` |
| `SPECIAL_MODEL_TYPE_TO_MODULE_NAME` | 331 | `("clip_text_model", "clip")` |
| `IMAGE_PROCESSOR_MAPPING_NAMES` | 133 | `("qwen2_vl", {"pil": "Qwen2VLImageProcessorPil", "torchvision": "Qwen2VLImageProcessor"})` |
| `PROCESSOR_MAPPING_NAMES` | 172 | `("clip", "CLIPProcessor")` |
| `FEATURE_EXTRACTOR_MAPPING_NAMES` | 38 | `("whisper", "WhisperFeatureExtractor")` |
| `VIDEO_PROCESSOR_MAPPING_NAMES` | 37 | `("qwen2_vl", {"torchvision": "Qwen2VLVideoProcessor"})` |

The tables that live in the auto modules:

| table | entries | example |
| --- | --- | --- |
| `TOKENIZER_MAPPING_NAMES` | 286 | `("gpt2", "GPT2Tokenizer" if is_tokenizers_available() else None)` |
| `MODEL_MAPPING_NAMES` | 665 | `("bert", "BertModel")` |
| `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES` | 207 | `("qwen3", "Qwen3ForCausalLM")` |
| `MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES` | 129 | `("qwen3", "Qwen3ForSequenceClassification")` |
| `MODEL_FOR_TOKEN_CLASSIFICATION_MAPPING_NAMES` | 102 | `("qwen3", "Qwen3ForTokenClassification")` |
| `MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES` | 109 | one entry per model type with an image-text-to-text head |

`modeling_auto.py` defines 55 mapping-name tables and 55 `_LazyAutoMapping` objects. The JSON side of the contract:

| file | keys the auto classes read |
| --- | --- |
| `config.json` | `model_type`, `architectures`, `auto_map`, `tokenizer_class`, `processor_class`, `image_processor_type`, `video_processor_type`, `quantization_config`, sub-configs |
| `tokenizer_config.json` | `tokenizer_class`, `auto_map`, `processor_class`, `_commit_hash` |
| `preprocessor_config.json` | `image_processor_type`, `feature_extractor_type`, `processor_class`, `auto_map` |
| `video_preprocessor_config.json` | `video_processor_type`, `auto_map` |
| `processor_config.json` | `processor_class`, `auto_map`, nested `image_processor` dict |

## Pseudocode

Simplified from `auto_factory.py`. Comments mark what the real code adds.

```python
# simplified: _LazyAutoMapping.__getitem__ and register
class _LazyAutoMapping(OrderedDict):
    def __init__(self, config_mapping, model_mapping):
        self._config_mapping = config_mapping            # model_type -> config class name
        self._reverse_config_mapping = {v: k for k, v in config_mapping.items()}
        self._model_mapping = model_mapping              # model_type -> model class name
        self._model_mapping._model_mapping = self        # back-reference for docstrings
        self._extra_content = {}
        self._modules = {}

    def __getitem__(self, key):                          # key is a config class
        if key in self._extra_content:
            return self._extra_content[key]
        model_type = self._reverse_config_mapping[key.__name__]
        if model_type in self._model_mapping:
            return self._load_attr_from_module(model_type, self._model_mapping[model_type])
        for mtype, cfg_name in self._config_mapping.items():   # several types, one config
            if cfg_name == key.__name__ and mtype in self._model_mapping:
                return self._load_attr_from_module(mtype, self._model_mapping[mtype])
        raise KeyError(key)

    def _load_attr_from_module(self, model_type, attr):
        module_name = model_type_to_module_name(model_type)
        if module_name not in self._modules:
            self._modules[module_name] = importlib.import_module(
                f".{module_name}", "transformers.models")
        return getattribute_from_module(self._modules[module_name], attr)

    def register(self, key, value, exist_ok=False):
        if hasattr(key, "__name__") and key.__name__ in self._reverse_config_mapping:
            model_type = self._reverse_config_mapping[key.__name__]
            if model_type in self._model_mapping and not exist_ok:
                raise ValueError(f"'{key}' is already used by a Transformers model.")
        if not exist_ok and getattr(key, "__module__", "").startswith("transformers."):
            return                                      # do not shadow native classes
        self._extra_content[key] = value
```

```python
# simplified: _BaseAutoModelClass.from_pretrained
@classmethod
def from_pretrained(cls, pretrained_model_name_or_path, *model_args, config=None, **kwargs):
    trust_remote_code = kwargs.get("trust_remote_code")
    hub_kwargs = {"cache_dir": ..., "local_files_only": ..., "_from_auto": True}
    hub_kwargs["revision"] = resolve_revision(pretrained_model_name_or_path, kwargs.get("revision"))

    if adapter_found(pretrained_model_name_or_path):      # peft, simplified
        pretrained_model_name_or_path = adapter_config["base_model_name_or_path"]
        hub_kwargs["revision"] = resolve_revision(pretrained_model_name_or_path, ...)

    if not isinstance(config, PreTrainedConfig):
        config, kwargs = AutoConfig.from_pretrained(
            pretrained_model_name_or_path, return_unused_kwargs=True, **hub_kwargs, **kwargs)

    has_remote_code = hasattr(config, "auto_map") and cls.__name__ in config.auto_map
    has_local_code = type(config) in cls._model_mapping
    trust_remote_code = resolve_trust_remote_code(
        trust_remote_code, pretrained_model_name_or_path, has_local_code, has_remote_code)

    if has_remote_code and trust_remote_code and not explicit_local_code:
        model_class = get_class_from_dynamic_module(
            config.auto_map[cls.__name__], pretrained_model_name_or_path)
        cls.register(config.__class__, model_class, exist_ok=True)
        return model_class.from_pretrained(
            pretrained_model_name_or_path, *model_args, config=config, **hub_kwargs, **kwargs)

    elif has_local_code:
        model_class = _get_model_class(config, cls._model_mapping)
        if getattr(model_class, "config_class", None) == config.sub_configs.get("text_config"):
            config = config.get_text_config()             # composite config swap
        return model_class.from_pretrained(
            pretrained_model_name_or_path, *model_args, config=config, **hub_kwargs, **kwargs)

    raise ValueError(f"Unrecognized configuration class {config.__class__} ...")
```

## Knobs

| knob | where it is read | effect |
| --- | --- | --- |
| `trust_remote_code` | every `from_pretrained`; `resolve_trust_remote_code` in `dynamic_module_utils.py` | Allows loading Python from the repo. Default `False` when local code exists. Prompts when unset and only remote code exists. |
| `config` | `_BaseAutoModelClass.from_pretrained`, `AutoTokenizer`, `AutoProcessor`, `AutoImageProcessor`, `AutoVideoProcessor` | Skips config discovery. A config class decides which model class is used. |
| `use_fast` | `AutoTokenizer.from_pretrained`; `AutoImageProcessor` through `_resolve_backend` | Ignored for tokenizers in v5: the value is popped and dropped. Deprecated for image processors, where it maps to `backend`. |
| `backend` | `AutoImageProcessor`, `AutoVideoProcessor` | `"torchvision"`, `"pil"`, or a custom registered backend. Default depends on what is installed. |
| `tokenizer_type` | `AutoTokenizer.from_pretrained` | Forces a tokenizer table entry by model type. |
| `mistral_format`, `fix_mistral_regex` | `AutoTokenizer`, `_use_mistral_format` | Chooses `MistralCommonBackend` for Mistral-style checkpoints. |
| `gguf_file` | `AutoTokenizer.from_pretrained` | Builds the config from GGUF metadata instead of `config.json`. |
| `image_processor_filename` | `AutoImageProcessor.from_pretrained` | Overrides the JSON file that holds the image processor config. |
| `code_revision` | all `from_pretrained` methods | Revision for the remote code files, separate from the weights revision. |
| `revision`, `subfolder`, `cache_dir`, `token`, `local_files_only`, `force_download`, `proxies` | all `from_pretrained` methods, forwarded to the file fetches | Where and how files are fetched. `revision` is resolved once per call. |
| `torch_dtype="auto"`, `dtype="auto"` | `_BaseAutoModelClass.from_pretrained` | Removed before the config update and re-injected into the model kwargs. |
| `quantization_config` | `_BaseAutoModelClass.from_pretrained`, `from_config` | Kept for the model and copied onto a text sub-config. |
| `adapter_kwargs` | `_BaseAutoModelClass.from_pretrained` | Forwarded to the PEFT adapter lookup. |
| `attn_implementation` | passed through `from_config` and `from_pretrained` to the model | Chooses eager, SDPA, or a flash-attention backend. Details in §05. |
| `HF_MODULES_CACHE` | Defined in `utils/hub.py`, used by `dynamic_module_utils.py` | Location of the downloaded remote code modules. Defaults to `$HF_HOME/modules`. |

## How it connects

- **§01 Entrypoints and configuration.** That section owns `_LazyModule`, `define_import_structure`, `PreTrainedConfig` and `dynamic_module_utils.py`. This section uses them: `AutoConfig` calls `PreTrainedConfig.get_config_dict` and `from_dict`, and every auto class calls `resolve_trust_remote_code` and `get_class_from_dynamic_module`.
- **§02 PreTrainedModel.** `_BaseAutoModelClass` returns `model_class._from_config(...)` or `model_class.from_pretrained(...)`. The `register` method also compares `model_class.config_class` with the config class it is given.
- **§03 Loading a checkpoint.** Once the auto class picks `Qwen3ForCausalLM`, all weight loading, sharding, conversion and tying happens in `PreTrainedModel.from_pretrained`. This section stops at that call.
- **§05 Attention.** `attn_implementation` travels through the auto classes untouched into the model.
- **§06 Qwen3.** The concrete example: `CONFIG_MAPPING_NAMES["qwen3"]` is `"Qwen3Config"`, `MODEL_MAPPING_NAMES["qwen3"]` is `"Qwen3Model"`, and `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["qwen3"]` is `"Qwen3ForCausalLM"`.
- **§07 Tokenizers.** `AutoTokenizer` is the front door. The backend classes and `tokenizer_config.json` handling inside the tokenizer belong there.
- **§08 Processors and multimodal inputs.** `AutoProcessor`, `AutoImageProcessor`, `AutoVideoProcessor` and `AutoFeatureExtractor` live here, and the processor classes they return live there.
- **§09 Generation.** `add_generation_mixin_to_remote_model` in `auto_factory.py` exists so old Hub models keep `generate` after the mixin was removed from `PreTrainedModel`'s inheritance.
- **§13 Quantization.** The `quantization_config` copy in `from_config` and the re-injection in `from_pretrained` sit here. The quantizers are there.
- **§14 Pipelines.** `pipelines/base.py` imports `_BaseAutoModelClass`, and pipelines use the auto classes to build their models. `utils/attention_visualizer.py` imports `_get_model_class` directly.

What this subsystem gets: config classes from every model package, class names from the mapping tables, and the JSON files from a checkpoint. What it gives: the one correct class for each component, so that no user code has to name an architecture.

## Not confirmed

- I did not import or run `transformers` in this environment. All counts (56 auto classes, 867 config keys, 55 model mappings, 286 tokenizer entries and so on) come from static parsing of the source at commit 810061e, not from running the objects.
- The real import-time savings of the lazy chain are not measured here. The argument for them is read from the code structure, not timed. (not confirmed)
- I did not check that every one of the 867 config mapping entries resolves to an importable class. Resolution is lazy and depends on the installed optional backends.
- Tuple values in the model mappings: `_get_model_class` supports them, and I found them with an AST scan (`funnel`, `deit`, `levit`, `perceiver`), but I did not load any of them.
- `MODEL_FOR_IMAGE_MAPPING` is defined and exported in `modeling_auto.py`, but no `AutoModel*` class in this repo uses it at this commit (checked with grep). It may be used by external code.
- `_LazyLoadAllMappings` in `configuration_auto.py` is defined but not referenced anywhere else in `src/transformers` at this commit.
