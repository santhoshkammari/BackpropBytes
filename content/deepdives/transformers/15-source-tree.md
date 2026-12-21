# 15. The full Transformers source tree

> Source: the `transformers` repository at commit `810061e` (`v5.28.0.dev0`). Counts are Python files and Python lines, measured with `find` and `wc` in a clone of the repository.

## How to read this tree

- Every concrete path below exists at commit `810061e`. I checked them in the clone. A `*` groups files with the same prefix, such as `dummy_*_objects.py`.
- `[N py, L lines]` means N Python files (`.py`) and L lines of Python, counting every level below that folder: `find <folder> -name '*.py'` plus `wc -l`.
- Counts include comments, blank lines and docstrings. Docstrings are part of the line count; they are not counted as a separate category.
- Non-Python files (`.md`, `.json`, `.yaml`, `.sh`, images, dockerfiles) do not add to the counts. A folder shown as `[0 py]` can still hold real content.
- `→ §NN` points to the guide section that explains that file or folder in depth. For example `→ §05` means `05-attention-and-masks.md`. Section 00 is the overview.
- Folders come first, then files, in alphabetical order. `...` means the listing is shortened. For a model family only a few file names are shown, never every file.
- Model folders follow a naming convention: `configuration_<name>.py`, `modeling_<name>.py`, `modular_<name>.py`, `tokenization_<name>.py`, `processing_<name>.py`, and so on.
- "(not confirmed)" marks a claim I could not check in the clone.

A direct `find` over the whole clone counts **5,386 Python files and 1,948,406 Python lines**. The library under `src/` is the largest part of that.

## The shape of the repository at a glance

```mermaid
flowchart TD
  repo["transformers repository"]
  repo --> src["src/transformers"]
  repo --> tests["tests"]
  repo --> docs["docs"]
  repo --> utils["utils"]
  repo --> examples["examples"]
  src --> core["core files: modeling, configuration, tokenizers"]
  src --> models["models: 579 family folders"]
  src --> gen["generation"]
  src --> integ["integrations and quantizers"]
  src --> dist["distributed and exporters"]
  src --> cli["pipelines and cli"]
  src --> shared["utils: imports, hub, logging"]
  core --> g1["sections 01 to 08"]
  models --> g2["sections 04 and 06"]
  gen --> g3["sections 09 to 11"]
  integ --> g4["section 13"]
  dist --> g5["section 14"]
  cli --> g5
  shared --> g6["sections 01, 02 and 08"]
```

The repo is one Python package (`src/transformers`) plus a ring of support trees: tests, docs, repo maintenance scripts, examples, docker recipes and translations. Almost everything a user imports comes from `src/transformers`.

## Repository top level

Transformers is a single-package repository. `src/` holds the code that ships. `tests/`, `docs/`, `utils/` and `examples/` support it. `docker/`, `notebooks/` and `i18n/` hold no Python at all.

| tree | py files | lines |
| --- | ---: | ---: |
| `src/` | 3,387 | 1,398,243 |
| `tests/` | 1,859 | 511,342 |
| `utils/` | 86 | 29,706 |
| `examples/` | 44 | 7,222 |
| `scripts/` | 3 | 347 |
| `docs/` | 2 | 28 |

The source is about 72% of all Python lines in the repo. Tests are about 26%. Everything else is small.

```
transformers/
├── src/
│   └── transformers/                  [3387 py, 1,398,243 lines]  the shipped library → §01-§14
├── tests/                             [1859 py, 511,342 lines]   tests, mirroring src → see Tests below
├── utils/                             [86 py, 29,706 lines]      repo checks, CI reports, release tools
│   ├── modular_model_converter.py      generates modeling code from modular files → §06
│   ├── check_copies.py                 checks that copied code stays in sync
│   ├── check_inits.py                 regenerates the lazy __init__.py files → §01
│   ├── check_repo.py                  repo-wide consistency checks
│   └── ...                             CI dashboards, doc checks, model creation tools
├── examples/                          [44 py, 7,222 lines]
│   ├── generate/                      text generation scripts
│   ├── modular-transformers/          example modular model → §06
│   ├── quantization/                  quantization examples → §13
│   └── scheduler/                     learning rate scheduler examples → §12
├── scripts/                           [3 py, 347 lines]
│   ├── check_tokenizers.py            tokenizer sanity check → §07
│   ├── distributed/torch-distributed-gpu-test.py   multi-GPU smoke test → §14
│   └── stale.py                       stale issue bot
├── docs/                              [2 py, 28 lines]  build config only
│   ├── source/en/                     820 markdown files: guides, tasks, API reference
│   ├── source/ro/                     Romanian translation
│   ├── README.md
│   └── TRANSLATING.md
├── docker/                            [0 py]  one dockerfile per backend and CI job
├── notebooks/                         [0 py]  README only
├── i18n/                              [0 py]  20 translated README files
├── .github/                           CI workflows, issue templates, actions
├── .circleci/                         [2 py]  CircleCI config generator and test parser
├── README.md
├── LICENSE                            Apache 2.0
├── setup.py                           [353 lines] packaging entry point
├── pyproject.toml                     build system and tool config
├── Makefile                           [110 lines] dev shortcuts
├── conftest.py                        [510 lines] pytest fixtures for the whole repo
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CITATION.cff
├── MIGRATION_GUIDE_V5.md               [827 lines] how the v5 API differs from v4
├── AGENTS.md                          [48 lines] instructions for coding agents
├── CLAUDE.md                          [1 line] pointer to AGENTS.md
├── GEMINI.md                          [1 line] pointer to AGENTS.md
├── awesome-transformers.md            [614 lines] community projects list
└── doctest_list.txt                   empty at this commit; normally lists doctest files
```

`MIGRATION_GUIDE_V5.md` matters for readers of this guide: the v5 code drops many v4 shims, so file names here are not the same as in older blog posts.

## The `src/transformers` package

`src/transformers/` holds 62 top-level `.py` files, the `py.typed` marker and 12 folders. Together: **3,387 Python files and 1,398,243 lines**.

The `__init__.py` is a lazy import map. It lists object names in `_import_structure` but imports nothing heavy at `import transformers` time. A model module loads only when its class is first used. The same pattern repeats in every subpackage and every model folder. Section 01 walks through it.

The heaviest top-level files are `testing_utils.py` (5,552 lines, tests only), `modeling_utils.py` (5,397), `trainer.py` (4,826), `tokenization_utils_base.py` (3,826), `conversion_mapping.py` (3,263) and `processing_utils.py` (3,069).

```
src/transformers/
│
├── models/                            [3066 py, 1,217,644 lines]  every model family → §04, §06
├── integrations/                      [60 py, 21,421 lines]      third-party backends → §13
├── utils/                             [42 py, 22,620 lines]      shared helpers → §01, §02, §08
├── quantizers/                        [30 py, 4,359 lines]       quantization backends → §13
├── pipelines/                         [29 py, 11,250 lines]      task pipelines → §14
├── generation/                        [26 py, 20,980 lines]      generate() and decoding → §09, §10
│   ├── utils.py                       the generate() loop and stopping → §09
│   ├── configuration_utils.py         GenerationConfig → §09
│   ├── logits_process.py              sampling, repetition, constraints → §10
│   ├── stopping_criteria.py          when to stop → §10
│   ├── candidate_generator.py       assisted and speculative decoding → §10
│   ├── streamers.py                  stream tokens to the user → §10
│   ├── watermarking.py               watermark generated text → §10
│   └── continuous_batching/          serving many requests at once → §10
├── exporters/                         [23 py, 11,307 lines]      ONNX, ExecuTorch, OpenVINO → §14
├── cli/                               [16 py, 6,340 lines]       the transformers command → §14
├── loss/                              [16 py, 3,956 lines]       loss functions for heads → §12
├── distributed/                       [11 py, 3,778 lines]       TP, PP, FSDP, expert parallel → §14
├── decision/                          [4 py, 642 lines]         decision-model mixin → §14
├── data/                              [2 py, 1,411 lines]        data collators → §12
│
├── __init__.py                        [808]   lazy import structure, version 5.28.0.dev0 → §01
├── _typing.py                         [184]   small typing aliases, no single section
├── activations.py                     [398]   ACT2FN: gelu, silu, relu and friends → §02
├── audio_utils.py                     [1559]  audio load, resample, mel features → §08
├── backbone_utils.py                  [384]   build a backbone with task heads → §02
├── cache_utils.py                     [2701]  Cache, DynamicCache, StaticCache, paged → §11
├── configuration_utils.py             [1759]  PretrainedConfig and the Hub mixin → §01
├── conversion_mapping.py              [3263]  checkpoint weight names to model names → §03
├── convert_slow_tokenizer.py          [2135]  slow tokenizer to fast tokenizer → §07
├── convert_slow_tokenizers_checkpoints_to_fast.py  [149]  fix old tokenizer files → §07
├── core_model_loading.py              [2148]  shard and load weights into a model → §03
├── debug_utils.py                     [348]   DebugUnderflowOverflow and friends → §14
├── dependency_versions_check.py       [62]    minimum version check at import → §01
├── dependency_versions_table.py       [88]    the pinned version table → §01
├── dynamic_module_utils.py            [871]   load custom code from the Hub → §01
├── feature_extraction_sequence_utils.py  [389] base for sequence feature extractors → §08
├── feature_extraction_utils.py        [688]   FeatureExtractionMixin → §08
├── file_utils.py                      [105]   legacy shim that re-exports utils/hub → §01
├── fusion_mapping.py                  [235]   fused operator mapping → §03
├── hf_argparser.py                    [428]   dataclass to argparse → §01
├── hyperparameter_search.py           [123]   HPO backends for Trainer → §12
├── image_processing_backends.py       [705]   PIL and torchvision backends → §08
├── image_processing_base.py            [511]   base image processor → §08
├── image_processing_outputs.py        [39]    dataclasses for processor outputs → §08
├── image_processing_utils.py          [703]   ImageProcessingMixin, save and load → §08
├── image_transforms.py                [1143]  resize, crop, normalize, color ops → §08
├── image_utils.py                     [1097]  image loading and validation → §08
├── initialization.py                  [340]   initializer ranges and _init_weights → §02
├── masking_utils.py                   [1952]  masks for every attention implementation → §05
├── model_debugging_utils.py           [449]   capture model internals → §14
├── modelcard.py                       [598]   generate a model card → §14
├── modeling_attn_mask_utils.py        [496]   older 4D attention masks → §05
├── modeling_flash_attention_utils.py  [902]   flash-attention kernel plumbing → §05
├── modeling_gguf_pytorch_utils.py     [816]   dequantize GGUF tensors → §03
├── modeling_layers.py                 [831]   reusable layers: rotary, MLP, norms → §02
├── modeling_outputs.py                [1872]  ModelOutput dataclasses → §02
├── modeling_rope_utils.py             [1191]  RoPE variants and their config → §05
├── modeling_utils.py                  [5397]  PreTrainedModel: load, save, devices → §02, §03
├── monkey_patching.py                 [376]   runtime patches for attention backends → §01
├── optimization.py                    [1342]  learning rate schedulers, optimizers → §12
├── processing_utils.py                [3069]  ProcessorMixin, chat templates, multimodal input → §08
├── pytorch_utils.py                   [266]   torch helpers and device checks → §02
├── safetensors_conversion.py          [116]   .bin checkpoint to safetensors → §03
├── testing_utils.py                   [5552]  test decorators and helpers, tests only
├── time_series_utils.py               [225]   distributions for time-series heads → §14
├── tokenization_mistral_common.py     [1740]  Mistral tokenizer backend → §07
├── tokenization_python.py             [1431]  pure-Python slow tokenizer base → §07
├── tokenization_utils_base.py         [3826]  PreTrainedTokenizerBase, special tokens → §07
├── tokenization_utils_sentencepiece.py  [315] SentencePiece backend → §07
├── tokenization_utils_tokenizers.py   [1620]  fast tokenizer backend on tokenizers → §07
├── trainer.py                         [4826]  the Trainer loop → §12
├── trainer_callback.py                [784]   callbacks, progress, early stopping → §12
├── trainer_jit_checkpoint.py           [125]   TorchScript checkpoint helpers → §12
├── trainer_optimizer.py                [622]   optimizer and scheduler creation → §12
├── trainer_pt_utils.py               [1655]  batching, samplers, metrics → §12
├── trainer_seq2seq.py                [392]   Seq2SeqTrainer → §12
├── trainer_utils.py                  [1262]  seeds, speed metrics, argument checks → §12
├── training_args.py                  [2962]  TrainingArguments → §12
├── training_args_seq2seq.py          [94]    Seq2SeqTrainingArguments → §12
├── video_processing_utils.py          [752]   video processor base → §08
├── video_utils.py                    [937]   video decode and frame sampling → §08
├── vision_utils.py                   [379]   vision helpers → §08
└── py.typed                           PEP 561 marker: the package ships type information
```

Two things stand out. First, tokenization, image, audio and video code is spread over top-level files, not hidden in subpackages. Second, training code (`trainer*`, `training_args*`, `optimization.py`) is also top-level, while generation and pipelines get their own folders.

The 62 top-level files hold 72,535 lines in total. That is about 5% of the package. They are the shared machinery: base classes, mixins and utilities. The other 95% lives in the 12 folders, and almost all of it is in `models/`. This split is the main design idea of the package: one generic core, a thin folder per feature, and one folder per model family.

## The model zoo: `src/transformers/models/`

This folder dominates the repo: **3,066 Python files and 1,217,644 lines**, about 90% of the files and 87% of the lines in `src/transformers`.

`models/` holds **582 entries**: 581 folders plus the package `__init__.py`. Of the 581 folders, 579 are model families, one is `auto/` (the shared Auto classes) and one is `deprecated/` (at this commit it holds only an `__init__.py`). So `auto/` is not a family, and a family folder is the unit you look for. Each family folder is named after the architecture in lowercase (`qwen3`, `llama`, `gemma4`, `whisper`).

The convention inside a family folder:

- `configuration_<name>.py` defines the config class.
- `modeling_<name>.py` defines the model classes.
- `modular_<name>.py` is the hand-written source that `utils/modular_model_converter.py` expands into the configuration and modeling files → §06.
- `tokenization_<name>.py`, `processing_<name>.py`, `image_processing_<name>.py`, `feature_extraction_<name>.py` add the input side → §07, §08.
- `convert_*.py` scripts convert original checkpoints to the HF format.
- `generation_<name>.py` is a custom generation mixin, when the model needs one → §09.
- `__init__.py` is generated and lazy → §01.

At this commit the zoo contains 559 `modeling_*.py` files, 102 `tokenization_*.py`, 183 `processing_*.py`, 364 `modular_*.py` and 352 `convert_*.py` scripts.

`auto/` is 10 files and 9,119 lines: `auto_factory.py`, `auto_mappings.py`, `configuration_auto.py`, `modeling_auto.py`, `tokenization_auto.py`, `image_processing_auto.py`, `feature_extraction_auto.py`, `video_processing_auto.py`, `processing_auto.py` and `__init__.py` → §04.

```mermaid
flowchart LR
  mod["modular_qwen3.py"] --> conv["utils/modular_model_converter.py"]
  conv --> cfg["configuration_qwen3.py"]
  conv --> mdl["modeling_qwen3.py"]
  cfg --> auto["models/auto mappings"]
  mdl --> auto
  auto --> user["AutoModelForCausalLM.from_pretrained"]
  mdl --> tests["tests/models/qwen3"]
  mdl --> docs["docs/source/en/model_doc/qwen3.md"]
```

A representative sample, with the big families marked:

```
src/transformers/models/         [3066 py, 1,217,644 lines]   581 folders + __init__.py
├── __init__.py                  lazy model package → §01
├── auto/                        [10 py, 9,119 lines]   AutoConfig, AutoModel, mappings → §04
│
├── qwen3/                       [4 py, 809 lines]      config, modeling, modular, init → §06
├── qwen3_moe/                   [4 py, 1,028 lines]    Mixture of Experts version → §06
├── llama/                       [5 py, 1,391 lines]
├── bert/                        [8 py, 2,590 lines]
├── gpt2/                        [5 py, 1,531 lines]
├── mistral/                     [5 py, 1,079 lines]
├── mixtral/                     [5 py, 1,459 lines]
├── deepseek_v3/                 [4 py, 1,138 lines]
├── phi3/                        [4 py, 996 lines]
├── gemma3/                      [8 py, 3,638 lines]
├── llava/                       [7 py, 1,083 lines]
├── clip/                        [8 py, 1,707 lines]
├── vit/                         [7 py, 1,201 lines]
├── whisper/                     [9 py, 6,493 lines]   speech, big
├── wav2vec2/                    [8 py, 3,798 lines]
├── t5/                          [6 py, 2,210 lines]
├── bart/                        [5 py, 1,618 lines]
├── zamba2/                      [4 py, 2,354 lines]
├── sam2/                        [7 py, 4,892 lines]
├── sam2_video/                  [7 py, 6,915 lines]   big
├── maskformer/                  [11 py, 7,902 lines]  big
├── rt_detr/                     [9 py, 6,605 lines]   big
├── qwen2_5_omni/                [5 py, 9,135 lines]   big
├── gemma3n/                     [7 py, 6,571 lines]   big
├── esm/                         [15 py, 7,744 lines]  big, many files
├── molmo3/                      [8 py, 6,689 lines]   big
└── gemma4/                      [10 py, 9,815 lines]  biggest family
```

The biggest folders are not always the most complex models. `esm` has 15 files, the most in the sample. `gemma4` is biggest in lines. Many families are only a few hundred lines, because they reuse layers from `modeling_layers.py` and attention from `masking_utils.py`.

The average family folder is about 2,100 lines. `qwen3` is a good minimal example: `configuration_qwen3.py`, `modeling_qwen3.py`, `modular_qwen3.py` and `__init__.py`, four files and 809 lines → §06. A multimodal family such as `gemma3` adds `processing_gemma3.py` and two image processors, so it is 8 files and 3,638 lines → §08. To find a family, list the folder or search the auto mappings; the folder name is the lowercase architecture name.

## Shared infrastructure: `utils/` and the internal helpers

`src/transformers/utils/` is the drawer every other part of the library reaches into: **42 Python files, 22,620 lines**. Some of it is import machinery (§01), some is modeling glue (§02), some is multimodal helpers (§08), and some is quantization plumbing (§13).

```
src/transformers/utils/      [42 py, 22,620 lines]
├── __init__.py                  [363]   re-exports the helpers used everywhere → §01
├── import_utils.py              [3588]  is_*_available checks, lazy module → §01
├── hub.py                       [1062]  Hub download and cache → §01
├── versions.py                  [116]   package version lookup → §01
├── constants.py                 [6]     image normalization constants, §01 and §08
├── deprecation.py               [248]   the deprecate decorator → §01
├── logging.py                   [441]   one logger per module → §01
├── network_logging.py           logs Hub HTTP calls → §01
├── generic.py                   [1369]  small shared helpers → §02
├── auto_docstring.py            [4924]  docstring templates for model classes → §02
├── doc.py                       [1091]  documentation build helpers → §14
├── chat_template_utils.py       [914]   Jinja chat templates → §08
├── attention_visualizer.py      [255]   draw attention maps → §05
├── quantization_config.py       [2103]  QuantizationConfig base → §13
├── kernel_config.py             [353]   kernel selection → §13
├── peft_utils.py                [113]   PEFT adapter helpers → §13
├── loading_report.py            [318]   loaded and missing weight report → §03
├── output_capturing.py          [403]   capture forward outputs → §02
├── hp_naming.py                 short names for HPO trials → §12
├── notebook.py                  [408]   progress bars in notebooks, no single section
├── type_validators.py           [270]   argument type checks, no single section
├── pytest_helpers.py            [111]   test helpers, tests only
├── sentencepiece_model_pb2*.py  protobuf classes for SentencePiece models → §07
├── dummy_*_objects.py           stand-ins when a backend is missing → §01
└── chat_parsing/                [5 py, 1309 lines] parse model chat output → §14
```

The `dummy_*_objects.py` files are worth knowing about. When a backend such as torchvision or librosa is not installed, these files define placeholder objects so the import still succeeds and only the real use fails → §01.

`_typing.py` (184 lines) is small on purpose: shared type aliases such as `Union` shorthands, with no runtime behavior.

## Tests, docs and examples

**Tests** are the second-largest tree: `tests/` has **1,859 Python files and 511,342 lines**. They mirror `src/`: `tests/models/` alone has 571 folders and 561 `test_modeling_*.py` files. The shared testers are `test_modeling_common.py`, `causal_lm_tester.py`, `vlm_tester.py` and `test_tokenization_common.py`. Other big test groups: `tests/quantization/` (52 py), `tests/trainer/` (30), `tests/pipelines/` (28), `tests/utils/` (50), `tests/repo_utils/` (16). `testing_utils.py` and these tests are not part of the public API.

**Docs** are markdown, so the Python count is tiny: `docs/` is `[2 py, 28 lines]` but holds 823 markdown files, 820 of them under `docs/source/en/`. The API reference is generated from docstrings in the code. Guides live next to it: `attention_interface.md`, `cache_explanation.md`, `continuous_batching.md`, `modular_transformers.md`, `add_new_model.md` and many more.

**Examples** are `[44 py, 7,222 lines]` in four folders: `generate/`, `modular-transformers/`, `quantization/` and `scheduler/`. They show the intended use of generation, modular model authoring, quantization and LR schedulers.

**Repo `utils/`** is `[86 py, 29,706 lines]` of maintenance code, not shipped. It checks the repo (`check_copies.py`, `check_inits.py`, `check_repo.py`), builds CI reports, updates tiny models and releases packages. `utils/modular_model_converter.py` is the important one for this guide → §06.

`docker/` (container recipes), `i18n/` (translated READMEs) and `notebooks/` (README only) contain no Python.

## What repeats across the tree

The same few patterns appear at every level:

- **Lazy `__init__.py`.** The top package, every subpackage and every model folder defers imports. The pseudocode is always the same:

```
load package __init__.py
  build _import_structure: public name -> module path     # no torch, no model import yet
  install _LazyModule as the package object
on first access of a name:
  find its module path in _import_structure
  import only that module
  return the class or function
```

- **A base class plus backends.** Tokenizers have a base plus Python, tokenizers, SentencePiece and Mistral backends (§07). Image processors have a base plus PIL and torchvision backends (§08). Attention has one interface plus eager, SDPA, flash and flex backends (§05).
- **Modular source, generated output.** `modular_<family>.py` is edited by hand; the converter writes `configuration_<family>.py` and `modeling_<family>.py` and updates `__init__.py` and the auto mappings → §06:

```
for each models/<family>/modular_<family>.py:
    read the modular classes
    resolve imports from other families
    write configuration_<family>.py and modeling_<family>.py
    update __init__.py and the auto mappings
```

- **Tests and docs mirror source paths.** `models/qwen3/` has `tests/models/qwen3/` and `docs/source/en/model_doc/qwen3.md`.
- **Old format shims stay next to new code.** `file_utils.py` re-exports `utils/hub.py`; `modeling_attn_mask_utils.py` sits beside `masking_utils.py`; conversion scripts stay in the family folder.

## Where to go for what

| I want to... | go to |
| --- | --- |
| understand what `import transformers` does | §01 |
| add or change a config attribute | §01 |
| understand `PreTrainedModel` and model outputs | §02 |
| load a checkpoint or debug a weight that was not loaded | §02, §03 |
| find which class a model name maps to | §04 |
| write a correct attention mask or pick a backend | §05 |
| understand one model family end to end | §06 |
| add a tokenizer or debug slow vs fast | §07 |
| handle image, audio, video, processor or chat-template input | §08 |
| call `generate()` or write a custom loop | §09 |
| change sampling, logits processors, stopping criteria, batching | §10 |
| use or write a KV cache | §11 |
| train or fine-tune with `Trainer` | §12 |
| quantize, or integrate bitsandbytes, PEFT, DeepSpeed | §13 |
| use a pipeline, the CLI, distributed training or an exporter | §14 |
| check a number in this tree | `find` and `wc` in the clone |
