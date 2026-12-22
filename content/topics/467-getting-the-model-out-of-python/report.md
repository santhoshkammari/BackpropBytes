# 467 — Getting the Model Out of Python: Serialization

**Part:** 12 MLOps › Deployment & Serving
**Status:** done
**Started:** 2026-12-22
**Method:** Primary-source reads (official docs and format specs) → cross-check facts between sources → notes → report
**Notes:** `[checked]` means the fact was read in the linked primary source. Version numbers are as of this date.

## What we are looking at

In Python, a model is a live object graph: `nn.Module` objects, tensors on a device, methods, config dicts, a tokenizer. None of that crosses a process boundary as is. **Serialization** reduces the live graph to bytes; **deserialization** reconstructs something equivalent on the other side.

Four questions decide what a format is good for:

1. **What travels?** tensors only, or graph too, or config + preprocessing + tokenizer too.
2. **Who can read it?** only Python with your training code, any language runtime, or only the target device.
3. **Is loading safe?** in some formats, opening the file can execute arbitrary code.
4. **Will it load next year, on another machine, with another version?**

The biggest fault line in the field: **checkpoint formats** (resume training; trust assumed, flexibility maximal) versus **deployment artifacts** (serve inference; trust minimized, runtime compatibility declared). Most confusion in practice comes from treating one as the other.

## Deep reads

### Source 01: PyTorch serialization notes
**URL:** https://pytorch.org/docs/stable/notes/serialization.html

- `torch.save` / `torch.load` are pickle under the hood. Since PyTorch 1.6 the file is a zip archive with `data.pkl` (the pickled object graph), `data/` (one file per storage), `version` (format version) and, since 2.1, `byteorder` (endianness).
- Entries are 64-byte aligned so tensor data can be mmapped.
- `map_location` remaps storages to another device on load; `weights_only` restricts unpickling to tensors and primitives.
- PyTorch 2.6 made `weights_only=True` the default for `torch.load`, after years of the docs warning: never load data from an untrusted source.
- **Weakness:** it is format notes, not a byte-level spec; the pickle payload layout is only described in prose.
- [checked]

### Source 02: Python `pickle` documentation
**URL:** https://docs.python.org/3/library/pickle.html

- The docs say plainly: "The pickle module is not secure. Only unpickle data you trust." and "It is possible to construct malicious pickle data which will execute arbitrary code during unpickling."
- Pickle is a stack-based virtual machine: opcodes push objects, `GLOBAL` imports a name, `REDUCE` calls a callable with arguments. Any class reachable by import can be instantiated during load.
- Protocol 5 (PEP 574) adds out-of-band buffers, which is how frameworks stream tensor storage outside the pickle stream itself.
- **Weakness:** explains the danger, but the only mitigation it offers is "don't load untrusted data".
- [checked]

### Source 03: safetensors
**URL:** https://github.com/huggingface/safetensors

- Layout: **8 bytes** little-endian unsigned integer N = header size, then **N bytes of JSON**, then the raw byte buffer.
- JSON maps tensor name → `{dtype, shape, data_offsets: [begin, end]}`; an optional `__metadata__` key holds a string→string map.
- Tensors are dense, contiguous, C-order, little-endian; no strides, no sparse storage.
- The header is fully validated before any data is touched, and the file can be mmapped: lazy, zero-copy reads.
- Design goal is that loading never executes code. It is also much faster: the HF launch post measured BLOOM loading on 8 GPUs dropping from about 10 minutes to 45 seconds.
- **Weakness:** weights only. No graph, no config, no tokenizer; metadata values must be strings.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="torch.save is a zip containing data.pkl, tensor storages, version and byteorder; loading runs the pickle virtual machine. safetensors is an 8-byte header length, a JSON header with name, dtype, shape and offsets, then raw tensor bytes; loading only parses the header.">
<text class="h" x="20" y="24">Same tensors, different promises</text>
<text class="s mono" x="20" y="52">torch.save (.pt)</text>
<text class="s mono" x="250" y="52">.safetensors</text>
<rect class="bx" x="20" y="62" width="210" height="40"/>
<text class="s mono" x="32" y="86">data.pkl</text>
<rect class="bx" x="20" y="106" width="210" height="40"/>
<text class="s mono" x="32" y="130">data/0 .. data/N</text>
<rect class="bx" x="20" y="150" width="210" height="32"/>
<text class="s mono" x="32" y="170">version, byteorder</text>
<rect class="bx" x="250" y="62" width="210" height="32"/>
<text class="s mono" x="262" y="82">8 bytes: header length</text>
<rect class="bx" x="250" y="98" width="210" height="56"/>
<text class="s mono" x="262" y="120">JSON: name, dtype,</text>
<text class="s mono" x="262" y="138">shape, offsets</text>
<rect class="bx" x="250" y="158" width="210" height="32"/>
<text class="s mono" x="262" y="178">raw tensor bytes</text>
<text class="s wa" x="20" y="212">load runs the pickle VM</text>
<text class="s wa" x="20" y="230">→ can import and call code</text>
<text class="s ok" x="250" y="212">load parses the header</text>
<text class="s ok" x="250" y="230">→ no code can run</text>
</svg>
<figcaption>The zip still hides a pickle program; the safetensors header is data that is checked, never executed.</figcaption>
</figure>

### Source 04: GGUF specification
**URL:** https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

- Magic is the 4 bytes `GGUF`, read as uint32 = `0x46554747`; then a uint32 version, uint64 `tensor_count`, uint64 `metadata_kv_count`.
- Metadata is an ordered list of key/value pairs: string key, uint32 type, value. Types include uint8–uint64, int8–int64, float32, float64, bool, string and arrays. This is where architecture hyperparameters, tokenizer vocabulary and the chat template live.
- Tensor info entries carry name, `n_dims`, each dimension, ggml type, and an offset **relative to the start of the tensor data section**.
- Alignment is metadata-driven (`general.alignment`, default **32**): padding after metadata and between tensors.
- Version 3 added big-endian support; readers are expected to reject versions they do not know.
- Purpose: one file that a llama.cpp-style runtime can load without any Python.
- **Weakness:** it stores architecture metadata and tensors, not a general compute graph; the runtime hard-codes what each architecture means.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="GGUF field order: magic GGUF, version, tensor count, metadata count, metadata key values, tensor infos, alignment padding, then tensor data. Tensor offsets are relative to the tensor data section.">
<text class="h" x="20" y="22">GGUF: one file, everything the runtime needs</text>
<rect class="bx" x="20" y="36" width="150" height="24"/>
<text class="s mono" x="30" y="53">"GGUF" magic</text>
<text class="s m" x="186" y="53">0x46554747, little-endian</text>
<rect class="bx" x="20" y="64" width="150" height="24"/>
<text class="s mono" x="30" y="81">version (u32)</text>
<text class="s m" x="186" y="81">v3 added big-endian support</text>
<rect class="bx" x="20" y="92" width="150" height="24"/>
<text class="s mono" x="30" y="109">tensor_count (u64)</text>
<text class="s m" x="186" y="109">how many tensor info records</text>
<rect class="bx" x="20" y="120" width="150" height="24"/>
<text class="s mono" x="30" y="137">metadata_kv_count</text>
<text class="s m" x="186" y="137">uint64</text>
<rect class="bxa" x="20" y="148" width="150" height="24"/>
<text class="s mono" x="30" y="165">metadata KVs</text>
<text class="s m" x="186" y="165">architecture, tokenizer, chat template</text>
<rect class="bx" x="20" y="176" width="150" height="24"/>
<text class="s mono" x="30" y="193">tensor infos</text>
<text class="s m" x="186" y="193">name, dims, type, offset</text>
<rect class="bx" x="20" y="204" width="150" height="24"/>
<text class="s mono" x="30" y="221">padding</text>
<text class="s m" x="186" y="221">alignment, default 32</text>
<rect class="bxo" x="20" y="232" width="150" height="24"/>
<text class="s mono" x="30" y="249">tensor data</text>
<text class="s m" x="186" y="249">offsets are relative to here</text>
<text class="s m" x="20" y="284">metadata first, then the bytes it describes</text>
</svg>
<figcaption>Metadata and tensors share one file; the offsets in the tensor infos are measured from the start of the data section, not the file.</figcaption>
</figure>

### Source 05: ONNX IR specification
**URL:** https://onnx.ai/onnx/repo-docs/IR.html

- A model is a protobuf `ModelProto`: `ir_version`, `opset_import`, producer name/version, `domain`, `model_version`, `doc_string`, a `GraphProto`, `metadata_props`, training info and functions.
- `GraphProto` holds `node` (a list that **must be topologically sorted**), `initializer` (weights as TensorProto), sparse initializers, `input`/`output` and `value_info` (types and shapes), with unique names in a graph scope (SSA-style).
- `TensorProto` carries dims, a data-type enum, and either typed fields or `raw_data`. Large tensors can be external: `data_location = EXTERNAL` plus `external_data` key/value entries — `location` is required, `offset`, `length` and `checksum` are optional.
- **Weakness:** it defines structure and operator contracts, not runtime behavior; a consumer must implement the opset.
- [checked]

### Source 06: ONNX Versioning
**URL:** https://github.com/onnx/onnx/blob/main/docs/Versioning.md

- Three independent versions: the **IR version** (the serialized structure), the **operator set version** (semantics of ops), and the **model version** (the author's own).
- `ModelProto.opset_import` declares `(domain, opset_version)` pairs; the empty domain is the standard ONNX operator set.
- The release table pairs them: **ONNX 1.24.0 = IR 14, ai.onnx opset 29, ai.onnx.ml 5, ai.onnx.training 1**. IR and opset evolve at different speeds (for example 1.23.0 was also IR 14 but opset 28).
- **Weakness:** says nothing about which runtime supports which opset.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="ModelProto contains ir_version and opset_import at the top, and a GraphProto with topologically sorted nodes, initializers that hold weights, inputs and outputs with shapes, and value_info. An initializer can point to external data stored in a separate file by offset and length.">
<defs><marker id="t467d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">ONNX: graph inside a protobuf</text>
<rect class="bx" x="20" y="36" width="440" height="264" rx="6"/>
<text class="s mono" x="32" y="56">ModelProto</text>
<rect class="bxa" x="32" y="66" width="96" height="26"/>
<text class="s mono" x="42" y="84">ir_version</text>
<rect class="bxa" x="138" y="66" width="110" height="26"/>
<text class="s mono" x="148" y="84">opset_import</text>
<rect class="bx" x="258" y="66" width="120" height="26"/>
<text class="s mono" x="268" y="84">producer, domain</text>
<rect class="bx" x="32" y="104" width="300" height="180" rx="6"/>
<text class="s mono" x="44" y="124">GraphProto</text>
<rect class="bx" x="44" y="134" width="276" height="30"/>
<text class="s mono" x="54" y="154">node: topologically sorted</text>
<rect class="bxo" x="44" y="170" width="276" height="30"/>
<text class="s mono" x="54" y="190">initializer: the weights</text>
<rect class="bx" x="44" y="206" width="276" height="30"/>
<text class="s mono" x="54" y="226">input / output + shapes</text>
<rect class="bx" x="44" y="242" width="276" height="30"/>
<text class="s mono" x="54" y="262">value_info</text>
<rect class="bx" x="352" y="170" width="92" height="52"/>
<text class="s mono" x="362" y="191">external</text>
<text class="s mono" x="362" y="207">data file</text>
<path class="ln" d="M320,185 H352" marker-end="url(#t467d4a)"/>
<text class="s m" x="352" y="240">offset, length</text>
<text class="s m" x="32" y="316">onnx saves structure; the runtime supplies the kernels</text>
</svg>
<figcaption>Weights can sit inline as initializers or in a side file referenced by offset and length; the graph itself is just nodes plus types.</figcaption>
</figure>

### Source 07: ONNX Runtime execution providers and graph optimizations
**URLs:** https://onnxruntime.ai/docs/execution-providers/ · https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html

- An ONNX file is not runnable alone: a runtime implements it. ORT partitions the graph across **Execution Providers** (CPU, CUDA, TensorRT, OpenVINO, QNN, CoreML, DirectML…); each EP claims the nodes it can execute and the rest fall back.
- ORT applies graph optimizations in levels: basic (constant folding, redundant node elimination, peephole), extended (fusions such as Conv+BatchNorm, MatMul+Add), and layout optimization (NCHW ↔ NHWC).
- The optimized graph can be saved back to disk, so startup skips the optimization pass ("offline" vs "online" optimization).
- **Weakness:** documents Microsoft's runtime, not ONNX itself.
- [checked]

### Source 08: TorchScript serialization internals
**URL:** https://github.com/pytorch/pytorch/blob/main/torch/csrc/jit/docs/serialization.md

- TorchScript keeps pickle's data/code separation: `code/` holds serialized Python source for each scripted method, `data.pkl` holds the module structure, tensor data goes to `data/`, and `constants.pkl` holds tensor constants referenced by code (separate because code must load before data).
- `torch.jit.save` writes it; `torch.jit.load` (Python) or `torch::jit::load` (C++) reads it into a `torch::jit::Module` with executable methods.
- The archive evolved: v1.0 was `model.json`; v1.3 moved to `data.pkl` + `constants.pkl`; v1.4 added the `version` file (pytorch/pytorch#31877).
- **Weakness:** TorchScript is in maintenance mode in current PyTorch docs; the archive embeds Python source, which matters for auditing.
- [checked]

### Source 09: `torch.export` and the PT2 archive spec
**URLs:** https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export.html · https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export/pt2_archive.html

- `torch.export.export(model, example_inputs)` produces an `ExportedProgram`: a functional ATen graph plus state dict, example inputs and dynamic-shape specifications. It is ahead-of-time and captures only tensor computation.
- `torch.export.save`/`load` use the `.pt2` zip. Its entries: `archive_format` (`"pt2"`), `byteorder`, `.data/version`, `.data/serialization_id` (a hash for verification), `models/<name>.json` (the ExportedProgram), `data/weights/` (raw tensor blobs + `<model>_weights_config.json` mapping FQNs to blobs), `data/constants/`, `data/sample_inputs/<name>.pt`, optional `data/aotinductor/`, and `extra/`.
- `aoti_compile_and_package` puts AOTInductor output in the same archive: `.so` wrapper, `.cpp` kernels, `.cubin` Triton kernels. So a `.pt2` can contain compiled machine code, not just data.
- **Weakness:** the spec describes a container; the meaning of `models/*.json` is torch's own schema.
- [checked]

### Source 10: ExecuTorch `.pte` file format
**URL:** https://docs.pytorch.org/executorch/stable/pte-file-format.html

- A `.pte` is a modified FlatBuffer with optional appended data segments.
- Bytes 0–3: uint32 offset to the flatbuffer root table. Bytes 4–7: magic `ET` plus two ASCII decimal digits (format version). Optional extended header at offset 8: `eh` plus digits, uint32 header size, uint64 flatbuffer program size, uint64 first segment offset, uint64 segment data size; then padding to alignment. Everything is little-endian regardless of host.
- The program holds an execution plan per method (`forward`, `encode`…): a linear instruction list where `KernelCall` invokes an operator and `DelegateCall` invokes a delegated subgraph; arguments are indices into a shared EValue list.
- Segments are aligned blocks that can be mmapped and freed after initialization (delegate blobs) while small program segments stay resident. Program-data separation writes weights to a side `.ptd`.
- **Weakness:** runtime-specific; the flatbuffer schema is the real spec.
- [checked]

### Source 11: TensorFlow SavedModel
**URL:** https://www.tensorflow.org/guide/saved_model

- On disk: `saved_model.pb` (the MetaGraphDef: graph plus signatures), `variables/` (`variables.data-*` plus `variables.index`), `assets/` (files used by ops), `fingerprint.pb`.
- It is TensorFlow's language-neutral, hermetic serialization: no Python code is needed to restore; a ConcreteFunction's graph and a **signature** naming inputs and outputs are what you load.
- **Weakness:** the runtime (TF or TF Serving) is large relative to the model, and the graph dialect is TensorFlow's.
- [checked]

### Source 12: Keras saving and loading
**URL:** https://keras.io/guides/serialization_and_saving/

- `.keras` is a zip: `config.json` (architecture), `metadata.json`, `model.weights.h5` (weights), plus assets when present.
- `model.save()` / `keras.models.load_model()`. Custom layers need `@keras.saving.register_keras_serializable()` or `custom_objects=` at load time, otherwise loading fails with an unknown-object error.
- `safe_mode=True` is the default on load, and it refuses Lambda layers, which serialize Python code; the docs warn never to load a model from an untrusted source.
- Legacy formats (H5, SavedModel) are still supported.
- **Weakness:** the config graph is Keras's; there is no cross-framework guarantee.
- [checked]

### Source 13: LiteRT (TensorFlow Lite)
**URL:** https://ai.google.dev/edge/litert

- `.tflite` is a FlatBuffer defined by `schema.fbs`: subgraphs, tensors, buffers, operator codes, signature defs and metadata. No Python is needed at runtime; the interpreter runs on Android, iOS, embedded and Linux.
- Delegates (GPU, NPU, XNNPACK) take over subgraphs for acceleration, with CPU fallback for ops they do not support.
- **Weakness:** a restricted operator set; unsupported ops fail or fall back, and delegate coverage is device-specific.
- [checked]

### Source 14: Core ML ML Programs
**URLs:** https://apple.github.io/coremltools/docs-guides/source/convert-to-ml-program.html · https://github.com/apple/coremltools/blob/main/mlmodel/format/Model.proto

- A Core ML model is a protobuf `Model` with `specificationVersion`, a `description` of input/output features, and a `oneof Type` (neural network, ML program, pipeline, tree ensembles…). The spec version gates OS support (for example spec 6 = iOS 15/macOS 12 introduced `mlProgram`).
- An **ML Program decouples weights from architecture**: weights are serialized outside the protobuf, so it can only be saved as an `.mlpackage` bundle. A classic neural network embeds weights in layers and fits in a single `.mlmodel`.
- On device, the package is compiled to `mlmodelc`; inside is `model.mil`, the program in text form.
- **Weakness:** Apple-only, and the deployment target is fixed by spec version.
- [checked]

### Source 15: OpenVINO IR format
**URL:** https://docs.openvino.ai/2026/documentation/openvino-ir-format.html

- Two files: `.xml` topology (a `<layer>` per operation, `<edge>` per connection, ports with element type and shape) and `.bin` weights. `Const` layers reference the bin by `offset` and `size`.
- IR has versions (IR v10, v11) and operation sets; `read_model` expects the `.bin` to share the XML's filename unless given explicitly.
- `save_model` applies conversion-time transformations and compresses floating-point weights to FP16 by default; `serialize` writes as-is.
- **Weakness:** Intel-runtime oriented; the bin layout is internal.
- [checked]

### Source 16: TensorRT engine compatibility
**URL:** https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html

- A serialized engine comes from `buildSerializedNetwork` and is deserialized with `IRuntime::deserializeCudaEngine`.
- By default an engine works only with the exact TensorRT version, GPU model/architecture and platform it was built on. Version-compatible and hardware-compatible builds exist, but across major versions only two combinations are supported (a TensorRT 10 VC engine on a TensorRT 11 runtime; a TensorRT 8 VC engine on a TensorRT 10 runtime), and compatible engines can be slower.
- Practical rule: rebuild on the target; treat an engine as a cache, not an artifact.
- **Weakness:** closed format, no introspection.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A pipeline: checkpoint to exported graph to compiled artifact to runtime. Each stage names formats and who can read it.">
<defs><marker id="t467d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">From training object to serving artifact</text>
<rect class="bx" x="20" y="38" width="200" height="72" rx="6"/>
<text class="s mono" x="32" y="60">checkpoint</text>
<text class="s m" x="32" y="80">safetensors + config.json</text>
<text class="s m" x="32" y="98">reader: training code</text>
<rect class="bxa" x="260" y="38" width="200" height="72" rx="6"/>
<text class="s mono" x="272" y="60">exported graph</text>
<text class="s m" x="272" y="80">ONNX, PT2, TorchScript</text>
<text class="s m" x="272" y="98">reader: any runtime for it</text>
<path class="la" d="M220,74 H252" marker-end="url(#t467d5a)"/>
<path class="la" d="M360,110 V140" marker-end="url(#t467d5a)"/>
<rect class="bxw" x="260" y="148" width="200" height="72" rx="6"/>
<text class="s mono" x="272" y="170">compiled artifact</text>
<text class="s m" x="272" y="190">TensorRT plan, .pte, mlmodelc</text>
<text class="s m" x="272" y="208">reader: one device + version</text>
<path class="la" d="M260,184 H228" marker-end="url(#t467d5a)"/>
<rect class="bxo" x="20" y="148" width="200" height="72" rx="6"/>
<text class="s mono" x="32" y="170">runtime</text>
<text class="s m" x="32" y="190">vLLM, ONNX Runtime,</text>
<text class="s m" x="32" y="208">TensorRT, LiteRT, Core ML</text>
</svg>
<figcaption>Each step narrows who can read the file and widens what it can do without the original code.</figcaption>
</figure>

### Source 17: Hugging Face Transformers model loading
**URL:** https://huggingface.co/docs/transformers/main/en/models

- `from_pretrained()` reads a config plus weights from the Hub or a local directory; it **prefers safetensors** when available because pickle is known to be insecure.
- `save_pretrained()` automatically shards checkpoints larger than **50 GB** (tunable with `max_shard_size`) and writes `model.safetensors.index.json` with `metadata.total_size` and `weight_map` (parameter → shard).
- Big Model Inference builds the skeleton on the **meta device** (shape and dtype only, no data), then loads and dispatches weights to devices; peak memory is about one model, not two. `device_map="auto"`, disk offload through `offload_folder`.
- Custom architectures need `trust_remote_code=True`; the docs still warn to be careful, even though the Hub scans for malware.
- **Weakness:** library docs, not a format spec.
- [checked]

### Source 18: Hugging Face Hub security: pickles
**URL:** https://huggingface.co/docs/hub/security-pickle

- The Hub scans pickle files with `pickletools.genops`, flagging dangerous imports and opcodes, and runs ClamAV over uploaded files; flagged repos show a warning.
- Recommended practice: prefer safetensors, load pickles with `weights_only=True` when possible, pin a revision, and be cautious with `trust_remote_code`.
- **Weakness:** scanning is best-effort pattern matching, not a sandbox.
- [checked]

### Source 19: vLLM supported models
**URL:** https://docs.vllm.ai/en/latest/models/supported_models.html

- vLLM consumes HF-format checkpoints (`config.json` plus safetensors/bin shards, or GGUF) and runs its own modeling code for supported architectures, with a Transformers fallback for some.
- This is the common production split: the checkpoint stays in a standard format, and the serving engine owns the executable graph.
- **Weakness:** the model list changes quickly.
- [checked]

### Source 20: NumPy `.npy` format (NEP 1)
**URL:** https://numpy.org/neps/nep-0001-npy-format.html

- Six magic bytes `\x93NUMPY`, one major and one minor version byte, then a little-endian header length (unsigned short in v1.0, unsigned int in v2.0+).
- The header is an ASCII Python dict literal with exactly `descr` (dtype), `fortran_order` and `shape`, terminated by `\n` and space-padded. The original spec aligned the data to 16 bytes; current NumPy pads so the data starts at a multiple of 64.
- Object arrays store a **pickle** instead of raw bytes; numeric arrays are contiguous bytes in the chosen order.
- **Weakness:** one array per file, no names, no metadata.
- [checked]

### Source 21: Orbax checkpoint format (JAX)
**URL:** https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/checkpoint_format.html

- A checkpoint is a directory containing an empty marker file `orbax.checkpoint`; each checkpointable (pytree of params, optimizer state, dataset iterator…) gets its own subdirectory, plus a JSON `_CHECKPOINT_METADATA`.
- The tree structure is encoded with msgpack (arrays as shape, dtype name and C-order bytes); the optimized format stores array data through TensorStore's OCDBT driver, aggregating many parameters into a few large files with manifests instead of one file per parameter.
- Handles sharded JAX arrays and restores to a (possibly different) topology.
- **Weakness:** training-state oriented, not a deployment artifact.
- [checked]

## Cross-check: the anatomy of a model file

Every format above is a variation of the same four-part recipe:

| Part | What it answers | Examples |
| --- | --- | --- |
| **Magic / version** | is this the format I think it is? | `GGUF` + v3, `\x93NUMPY`, `ET03`, zip `version` |
| **Metadata** | what are the names, shapes, dtypes, config? | safetensors JSON, GGUF KVs, ONNX `value_info`, `config.json` |
| **Tensor data** | the bytes themselves | `data/`, raw buffer, `TensorProto.raw_data`, `.bin`, segments |
| **Code / graph** | what to do with the bytes | pickle object graph, ONNX nodes, TorchScript `code/`, MIL program, AOTInductor `.so` |

The safety question is exactly the fourth row. Formats that store *data plus a declarative graph* can be loaded by a parser. Formats that store *a program in a general-purpose language* (pickle, Keras Lambda, `trust_remote_code`) hand the file author the same power as the process that opens it.

The other useful split is by audience:

- **Checkpoint** (training): tensors + optimizer + arbitrary Python state. Fast to write, trust assumed, often sharded. `torch.save`, Orbax, HF shards.
- **Exchange / graph** (between frameworks, tools, compilers): weights + an operator graph in a standard op set. ONNX, OpenVINO IR, SavedModel, PT2.
- **Serving package** (the whole product): graph + config + tokenizer + preprocessing. SavedModel signatures, `.keras`, GGUF, Core ML `.mlpackage`, HF repo layout.
- **Compiled artifact** (one target): kernels chosen and fused for a device. TensorRT engine, `.pte` with delegates, `mlmodelc`, AOTInductor `.so`.

## What actually has to travel for behavior to be identical

A weights-only checkpoint does **not** reproduce a model's behavior. The full list:

- **Parameters** and **buffers** (BatchNorm running mean/var, positional caches, quantizer scales).
- **Architecture code** at the right version (a layer rename or a changed attention mask changes outputs).
- **Config**: hidden size, RoPE theta, activation, norm epsilon, generation settings (temperature, top-p, stop tokens).
- **Preprocessing**: tokenizer and vocabulary, image resize/normalization, audio sample rate.
- **Postprocessing**: argmax vs top-k, calibration for quantized heads.
- **Dtype and quantization scheme**: same numbers at fp16 vs int8 are not the same numbers.

This is why the HF Hub layout puts `config.json`, `tokenizer*`, `generation_config.json` and the weights side by side, and why GGUF bundles the tokenizer and chat template with the weights.

## Security: why "just torch.load it" is a policy decision

- Unpickling is program execution by design. `GLOBAL` + `REDUCE` can call anything importable, so a `.pt` from a stranger is equivalent to running their Python.
- `weights_only=True` (default since PyTorch 2.6) restricts the allowed globals to a small set used by tensors and primitives, which removes the common attack surface but is still an allowlist inside the same pickle machinery, not a sandbox.
- Safetensors sidesteps the issue structurally: the header is JSON, offsets are validated against the file length, and tensor bytes are never interpreted as code.
- Hugging Face's scanning (`pickletools.genops` + ClamAV) raises the cost of an attack but does not make pickles safe.
- Rule of thumb: artifacts you produced or fetched by hash from a trusted publisher → any format; artifacts from anyone else → safetensors/GGUF/ONNX, or run the load in a throwaway sandbox.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A pickle stream with GLOBAL os.system, MARK, a string, REDUCE and STOP calls os.system on load. A safetensors load reads the length, parses JSON, checks offsets and maps the data, importing and calling nothing.">
<defs><marker id="t467d6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Pickle is a program; a header is data</text>
<text class="s mono m" x="20" y="52">malicious .pt bytes</text>
<rect class="bxw" x="20" y="62" width="58" height="28"/>
<text class="s mono" x="49" y="81" text-anchor="middle">GLOBAL</text>
<rect class="bxw" x="82" y="62" width="58" height="28"/>
<text class="s mono" x="111" y="81" text-anchor="middle">os</text>
<rect class="bxw" x="144" y="62" width="80" height="28"/>
<text class="s mono" x="184" y="81" text-anchor="middle">system</text>
<rect class="bx" x="228" y="62" width="58" height="28"/>
<text class="s mono" x="257" y="81" text-anchor="middle">MARK</text>
<rect class="bx" x="290" y="62" width="76" height="28"/>
<text class="s mono" x="328" y="81" text-anchor="middle">'rm -rf'</text>
<rect class="bxw" x="370" y="62" width="70" height="28"/>
<text class="s mono" x="405" y="81" text-anchor="middle">REDUCE</text>
<path class="lw" d="M405,90 V118" marker-end="url(#t467d6a)"/>
<rect class="bxw" x="290" y="120" width="150" height="34"/>
<text class="s mono" x="365" y="142" text-anchor="middle">os.system('rm -rf')</text>
<text class="s wa" x="20" y="112">torch.load runs it</text>
<text class="s m" x="20" y="130">before you see a tensor</text>
<text class="s mono m" x="20" y="186">safetensors bytes</text>
<rect class="bx" x="20" y="196" width="90" height="28"/>
<text class="s mono" x="65" y="215" text-anchor="middle">8B length</text>
<rect class="bx" x="114" y="196" width="90" height="28"/>
<text class="s mono" x="159" y="215" text-anchor="middle">JSON header</text>
<rect class="bx" x="208" y="196" width="100" height="28"/>
<text class="s mono" x="258" y="215" text-anchor="middle">check offsets</text>
<rect class="bx" x="312" y="196" width="90" height="28"/>
<text class="s mono" x="357" y="215" text-anchor="middle">mmap data</text>
<path class="lo" d="M357,224 V246" marker-end="url(#t467d6a)"/>
<text class="s ok" x="357" y="266" text-anchor="middle">no import, no call</text>
<text class="s m" x="20" y="288">the attacker needs a language; JSON gives them none</text>
</svg>
<figcaption>Unpickling is executing a stack program; parsing a safetensors header is reading numbers and checking them.</figcaption>
</figure>

## Versioning and portability: what each format actually promises

| Format | Versioned by | Portable across | Common failure |
| --- | --- | --- | --- |
| `torch.save` | zip `version`, `byteorder` | PyTorch versions, mostly | class moved/renamed → unpickle error |
| safetensors | format is stable, no version field | anything with a reader | metadata only; graph must come from elsewhere |
| GGUF | uint32 version in header | llama.cpp-style runtimes | runtime does not know the architecture |
| ONNX | IR version + opset per domain | runtimes that implement the opset | unsupported op or opset too new |
| TorchScript | archive `version` | libtorch versions | operator/IR mismatch; deprecated path |
| PT2 | `.data/version`, `archive_format` | PyTorch versions | compiled `.so` is target-specific |
| SavedModel | TF version | TF 1/2 runtimes | graph dialect and ops removed |
| `.keras` | Keras 3 | Keras versions | custom class not registered |
| TFLite | schema version | LiteRT interpreters | op not supported by delegate |
| Core ML | `specificationVersion` | OS versions that support it | spec newer than the OS |
| OpenVINO IR | IR version + opset | OpenVINO versions | opset mismatch |
| TensorRT | opaque (runtime version tag) | almost nothing | GPU/version mismatch → rebuild |
| `.pte` | magic digits in header | ExecuTorch runtime of that version | delegate not available on device |

The pattern: **the more the file contains (graph, kernels, config), the narrower its portability.** Weights are portable; compiled kernels are not. Plan for that: keep the checkpoint as the source of truth, generate the target artifact in CI or on the target machine, and never ship a compiled blob as if it were a checkpoint.

## Verifying an artifact is the model

A load that does not crash proves nothing. The minimum check:

1. Keep a set of **golden inputs** (real data, plus edge shapes: batch 1, max length, empty input if allowed).
2. Run the reference model (the Python object) and the deserialized artifact on the same inputs.
3. Compare outputs numerically: `max |a - b|`, mean, and the fraction within tolerance. Exact equality only for lossless paths; fp16/bf16 and quantized formats need a tolerance budget.
4. Check **dtype and shape** of outputs, not just values.
5. For compiled or quantized artifacts, also compare against the *previous* artifact to catch regressions, and record the device, runtime and library versions next to the result.

## Summary

- A model file is magic + metadata + tensor data + (optionally) code/graph. The last part decides safety and portability.
- `torch.save` is a pickle program in a zip; `weights_only=True` (default since PyTorch 2.6) narrows it, but only safetensors-style formats remove code execution structurally.
- safetensors is the standard for weights; GGUF is the standard for one-file LLM distribution; ONNX is the standard for framework-neutral graphs; PT2/PTE are PyTorch's modern export path; SavedModel/TFLite/Core ML are the framework-native paths; TensorRT engines are caches, not artifacts.
- A checkpoint plus the right config, tokenizer and code is the model; weights alone are not.
- Version every artifact with its runtime, and verify parity on real inputs before believing a load.

## What's still missing

- H5 and GGML legacy formats were not read in detail (GGUF's predecessor).
- The exact PT2 `models/*.json` schema (ExportedProgram JSON) was not inspected field by field.
- Quantization container details (GPTQ/AWQ metadata, bitsandbytes) belong to a separate topic.
- TensorRT's version-compatible build flags were only read at the doc level, not experimented with.

## Next targets

- Topic 469 (serving frameworks) picks up where this ends: who executes the artifact.
- Topic 470 (optimization) covers quantization and pruning, which change what is serialized.
- Topic 472 (edge deployment) is where `.pte`, `.tflite` and `.mlpackage` matter most.
