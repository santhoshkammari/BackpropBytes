# 02. PreTrainedModel and the modeling core

> Scope: `src/transformers/modeling_utils.py`, `modeling_outputs.py`, `modeling_layers.py`, `initialization.py`, `activations.py`, `pytorch_utils.py`, `backbone_utils.py` and `utils/generic.py`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    NN["torch.nn.Module"] --> PTM["PreTrainedModel"]
    MUM["ModuleUtilsMixin"] --> PTM
    EAM["EmbeddingAccessMixin"] --> PTM
    PTH["PushToHubMixin"] --> PTM
    PAM["PeftAdapterMixin"] --> PTM
    DM["DistributedMixin"] --> PTM
    PTM --> LPM["LlamaPreTrainedModel"]
    LPM --> LM["LlamaModel"]
    LPM --> LCM["LlamaForCausalLM"]
    GM["GenerationMixin"] --> LCM
    LM --> OUT["ModelOutput classes"]
    LCM --> OUT
    GCL["GradientCheckpointingLayer"] --> DL["LlamaDecoderLayer"]
    DL --> LM
```

`PreTrainedModel` is the base class of every PyTorch model in the library. It is a `torch.nn.Module` plus six mixins. It stores the config, checks the attention backend, initializes weights and ties them. Its subclasses add the real layers. The `ModelOutput` dataclasses are the standard return type of a forward pass. `GradientCheckpointingLayer` is the base of the repeated decoder block. After this section you will know what the base class does for you, and which parts are left to the model file.

## What this part does

This part is the shared machinery of all models. It does not contain a single architecture. It contains the contract that every architecture follows.

The input is a `PreTrainedConfig` object and, during loading, a set of checkpoint files. The output is a ready `nn.Module`. The module has its weights initialized or loaded, its embeddings tied, and its attention backend resolved.

The real entry points are:

- `PreTrainedModel.__init__(config)` - the constructor that every model calls with `super().__init__(config)`.
- `PreTrainedModel.post_init()` - the method that every model calls at the end of its own `__init__`.
- `PreTrainedModel.init_weights()` - initialize and tie.
- `PreTrainedModel.tie_weights()` - share parameters such as the embedding matrix and the LM head.
- `PreTrainedModel.from_pretrained()` - the class method that loads a checkpoint. Section 03 covers it in depth.
- `PreTrainedModel._from_config()` - the class method used by `AutoModel.from_config` (`models/auto/auto_factory.py`).
- `ModelOutput` - the base class of every returned object.
- `ACT2FN` - the activation registry used by model configs.
- `BackboneMixin` - the mixin used by vision backbones.

A model file is usually short because this part does the heavy lifting. `models/llama/modeling_llama.py` is a good example. `LlamaPreTrainedModel` declares flags such as `_no_split_modules` and `_supports_sdpa`. `LlamaModel.__init__` builds the layers and calls `self.post_init()`.

## File map

| path | what it does |
| --- | --- |
| `src/transformers/modeling_utils.py` | The home of `PreTrainedModel`, `ModuleUtilsMixin`, `EmbeddingAccessMixin`, `LoadStateDictConfig`, `AttentionInterface`/`ALL_ATTENTION_FUNCTIONS`, `unwrap_model`, `slice_logits_to_keep` and the loading/saving entry points. |
| `src/transformers/modeling_outputs.py` | About 45 `@dataclass` output classes built on `ModelOutput` (`BaseModelOutputWithPast`, `CausalLMOutputWithPast`, `Seq2SeqLMOutput`, ...). |
| `src/transformers/modeling_layers.py` | Generic layers and heads: `GradientCheckpointingLayer`, `GenericForSequenceClassification`, `GenericForQuestionAnswering`, `GenericForTokenClassification`, `MtpLayer`, `MtpLayerHC`, `MtpModel`. |
| `src/transformers/initialization.py` | Guarded `torch.nn.init` wrappers, `TORCH_INIT_FUNCTIONS`, `guard_torch_init_functions`, `no_init_weights`, `no_tie_weights`, `meta_device_safe_creation_ops`. |
| `src/transformers/activations.py` | Activation `nn.Module` classes and the `ACT2CLS`/`ACT2FN` registry (`get_activation`). |
| `src/transformers/pytorch_utils.py` | Small torch helpers: `ALL_LAYERNORM_LAYERS`, `Conv1D`, `prune_linear_layer`, `apply_chunking_to_forward`, `meshgrid`, `move_to_device`, `id_tensor_storage`, `compile_compatible_method_lru_cache`. |
| `src/transformers/backbone_utils.py` | `BackboneType`, `BackboneConfigMixin`, `BackboneMixin`, `filter_output_hidden_states`, `consolidate_backbone_kwargs_to_config`, `load_backbone`. |
| `src/transformers/utils/generic.py` | Generic utilities used everywhere, including `ModelOutput`, `TransformersKwargs`, `can_return_tuple`, `GeneralInterface`, `ContextManagers`, `merge_with_config_defaults`. |

Supporting files outside my scope that this part depends on: `utils/output_capturing.py` (the `capture_outputs` decorator and `OutputRecorder`), `monkey_patching.py` (`apply_patches`, `patch_output_recorders`), `integrations/peft.py` (`PeftAdapterMixin`), `distributed/mixin.py` (`DistributedMixin`), `generation/utils.py` (`GenerationMixin`) and `configuration_utils.py` (`PreTrainedConfig`). Section 01 covers configuration. Section 03 covers loading. Section 05 covers attention. Section 09 covers generation. Section 14 covers distributed execution.

## How it works, step by step

### The class hierarchy

`PreTrainedModel` is declared at `modeling_utils.py:1071`:

```python
class PreTrainedModel(
    nn.Module, EmbeddingAccessMixin, ModuleUtilsMixin, PushToHubMixin, PeftAdapterMixin, DistributedMixin
):
```

Each base adds one concern.

- `nn.Module` gives parameter registration, `children()`, `state_dict()`, hooks and `train()`/`eval()`.
- `ModuleUtilsMixin` (`modeling_utils.py:897`) adds three things: the `device` property (the device of the first parameter), the `dtype` property (the dtype of the first floating parameter) and `num_parameters(only_trainable, exclude_embeddings)`.
- `EmbeddingAccessMixin` (`modeling_utils.py:962`) adds `get_input_embeddings`, `set_input_embeddings`, `get_output_embeddings` and `set_output_embeddings`. It uses the class attribute `_input_embed_layer = "embed_tokens"` and tries five locations in order: the direct attribute, `self.embeddings.<name>`, `self.model.<name>`, `self.language_model`, then `self.base_model`.
- `PushToHubMixin` (`utils/hub.py:728`) adds `push_to_hub` and the file-upload helpers.
- `PeftAdapterMixin` (`integrations/peft.py:57`) adds adapter methods: `load_adapter`, `add_adapter`, `set_adapter`, `enable_peft_hotswap`, `get_adapter_state_dict`, `delete_adapter`.
- `DistributedMixin` (`distributed/mixin.py:58`) adds the parallel plans (`_tp_plan`, `_ep_plan`, `_pp_plan`, `_fsdp_plan`), `init_parallel_plans()` and the device mesh.

`GenerationMixin` is not a base of `PreTrainedModel` at this commit. The task heads add it themselves: `class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin)` (`models/llama/modeling_llama.py:412`) and `class Qwen3ForCausalLM(Qwen3PreTrainedModel, GenerationMixin)` (`models/qwen3/modeling_qwen3.py:425`). `PreTrainedModel.can_generate()` is a classmethod that detects this by checking the bases, recursively, and by checking for a `prepare_inputs_for_generation` override.

### Construction: `__init__`

`PreTrainedModel.__init__(config, *inputs, **kwargs)` (`modeling_utils.py:1244`) does a short list of things.

1. It calls `super().__init__()`.
2. It raises `TypeError` if `config` is not a `PreTrainedConfig`.
3. It stores `self.config = config` and `self.name_or_path = config.name_or_path`.
4. It sets `self.kernel_config = None`.
5. It resolves the attention implementation by calling `_check_and_adjust_attn_implementation(config._attn_implementation, is_init_check=True, allow_all_kernels=hub_kernels.ALLOW_ALL_KERNELS)`. The result is written to `config._attn_implementation_internal`, not to the public property, to avoid recursion into sub-configs.
6. It resolves the experts implementation in the same way (`_check_and_adjust_experts_implementation`).
7. If `self.can_generate()`, it builds `self.generation_config` from `GenerationConfig.from_model_config(config)`.
8. It computes `self.loss_type` by matching the class name against `LOSS_MAPPING` (from `loss/loss_utils.py`). For example `LlamaForCausalLM` matches `ForCausalLM`.
9. It registers `self._can_record_outputs` in the `_CAN_RECORD_REGISTRY` used by output capturing.

Several things the base class "has" are class attributes, not instance state. `base_model_prefix` is a class attribute (default `""`; Llama sets `"model"`). `base_model` is a property that returns `getattr(self, self.base_model_prefix, self)` (`modeling_utils.py:1469`). `main_input_name` defaults to `"input_ids"`. `input_modalities` defaults to `"text"`.

The class also declares the flags that models and the loader read (all at `modeling_utils.py:1093-1147`): `config_class`, `generation_config_class`, `_auto_class`, `model_tags`, `_no_split_modules` (default `None`), `_skip_keys_device_placement` (default `["cache"]`), `_keep_in_fp32_modules`, `_keep_in_fp32_modules_strict`, `_tied_weights_keys`, `_keys_to_ignore_on_load_missing`, `_keys_to_ignore_on_load_unexpected`, `_keys_to_ignore_on_save`, `_supports_sdpa`, `_supports_flash_attn`, `_supports_flex_attn`, `_compatible_flash_implementations`, `_supports_context_parallel`, `supports_gradient_checkpointing`, `_can_compile_fullgraph`, `_supports_attention_backend` and `_can_record_outputs`.

`__init_subclass__` (`modeling_utils.py:1220`) resolves `config_class`. A child class can set it directly, or annotate the attribute `config: LlamaConfig`. The priority is: child `config_class`, child annotation, inherited `config_class`, inherited annotation.

### `post_init`: gather, initialize, tie

Every model ends its `__init__` with `self.post_init()` (`modeling_utils.py:1291`). The method has two jobs: propagate class-level properties from sub-models to the top model, and initialize weights.

It first calls `self.init_parallel_plans()` from `DistributedMixin`. This copies the class-level TP/EP/PP/FSDP plans onto the instance and merges the plans of the children and of the config (`base_model_tp_plan`, `base_model_pp_plan`, `base_model_ep_plan`, `base_model_fsdp_plan`).

It then computes `self.all_tied_weights_keys = self.get_expanded_tied_weights_keys(all_submodels=False)`. It normalizes the optional attributes to empty sets: `_keep_in_fp32_modules`, `_keep_in_fp32_modules_strict`, `_no_split_modules`, `_skip_keys_device_placement`, `_keys_to_ignore_on_load_unexpected`, `_keys_to_ignore_on_load_missing`, `_keys_to_ignore_on_save`.

Then it walks `self.named_children()` and merges what the children declared. Tied-weight keys get the child's name as a prefix (`f"{name}.{k}"`). The `_keys_to_ignore_on_save` entries also get a prefix, because they are matched exactly. The `_keys_to_ignore_on_load_*` entries do not get a prefix, because they are regular expressions and a prefix could break them. This works because `__init__` and `post_init` run depth-first, so children are ready before the parent.

Finally it calls `self.init_weights()` and `self._backward_compatibility_gradient_checkpointing()`. The latter consumes `config.gradient_checkpointing` if the model supports checkpointing, enables it, and deletes the attribute from the config so it is not saved again.

```mermaid
flowchart TD
    A["LlamaForCausalLM(config)"] --> B["PreTrainedModel.__init__"]
    B --> C["nn.Module.__init__"]
    B --> D["store config, name_or_path, loss_type"]
    B --> E["check attention and experts implementation"]
    B --> F["build submodules"]
    F --> G["LlamaModel.__init__"]
    G --> H["LlamaModel.post_init"]
    H --> I["init_parallel_plans"]
    H --> J["merge child properties"]
    H --> K["init_weights"]
    K --> L{"meta device?"}
    L -- no --> M["initialize_weights"]
    L -- yes --> N["skip initialization"]
    M --> O["smart_apply over modules"]
    O --> P["_init_weights per module"]
    K --> Q["tie_weights(recompute_mapping=False)"]
    H --> R["_backward_compatibility_gradient_checkpointing"]
```

### Weight initialization

`init_weights()` (`modeling_utils.py:3116`) is small. If the model is not on the meta device, it calls `self.initialize_weights()`. Then it calls `self.tie_weights(recompute_mapping=False)`. On the meta device there is no data to initialize, so only tying runs.

`initialize_weights()` (`modeling_utils.py:2406`) is decorated with `@torch.no_grad()` and `@init.guard_torch_init_functions()`. It defines `smart_apply` on `torch.nn.Module` once. `smart_apply` is like `Module.apply`, but it changes the function as it descends: when a child is itself a `PreTrainedModel`, it recurses with that child's own `_initialize_weights`. This is how composite models (a vision tower plus a text model, for example) each use their own initialization rules without a second explicit pass.

`_initialize_weights(module, is_custom_code)` (`modeling_utils.py:2379`) checks the flag `module._is_hf_initialized`. If it is set, the module is skipped. For remote code that writes parameters in place, it also checks every direct parameter and buffer. Otherwise it calls `self._init_weights(module)` and sets the flag.

`_init_weights(module)` (`modeling_utils.py:2313`) is the default rule set. It first finds `std`, in this order: `config.initializer_range`, `config.init_std`, `config.initializer_factor`, then `self.config.get_text_config().initializer_range` with a default of `0.02`. Then it dispatches on the module type:

- `nn.Linear`, `nn.Conv1d`, `nn.Conv2d`, `nn.Conv3d`, `nn.ConvTranspose1d`, `nn.ConvTranspose2d`: normal with mean 0 and the chosen std; bias zeros.
- `nn.LSTM`: `xavier_uniform_` on weights, zeros on biases.
- `nn.Embedding`: normal; the padding row is set to zero when `padding_idx` is set.
- `nn.MultiheadAttention`: torch's own `_reset_parameters()`.
- Normalization layers: matched by `isinstance(nn.GroupNorm, nn.BatchNorm1d/2d/3d)` or by the class name containing `"LayerNorm"` or `"RMSNorm"`. Weight ones, bias zeros, and for batch norms `running_mean` zeros, `running_var` ones, `num_batches_tracked` zeros.
- Rotary embeddings: matched by class name containing `"RotaryEmbedding"` and having `original_inv_freq`. It calls the right rope init function (`axial`, `ntk_alpha`, `default`, or one from `ROPE_INIT_FUNCTIONS`) and copies the result into `inv_freq` and `original_inv_freq`.

Model classes override `_init_weights` when they need special rules, for example for a router gate or a residual scaling.

The helpers in `initialization.py` are what make this safe to run again. `TORCH_INIT_FUNCTIONS` stores the original torch init functions at import time. Each wrapper (`normal_`, `zeros_`, `ones_`, `xavier_uniform_`, `trunc_normal_`, ...) checks `tensor._is_hf_initialized` first, and returns the tensor unchanged if it is set. `guard_torch_init_functions()` temporarily patches `torch.nn.init` and the torch modules that imported those functions by name (`torch.nn.modules.activation`, `torch.nn.modules.linear`, and others in `TORCH_MODULES_TO_PATCH`). The patch is reverted on exit.

`initialization.py` also has `no_init_weights()`, which replaces all torch init functions and `PreTrainedModel.init_weights` with a no-op. It is used for DeepSpeed ZeRO-3, where the weights are partitioned instead of initialized. `no_tie_weights()` disables tying during loading, so the state dict still contains all keys. `meta_device_safe_creation_ops()` patches `torch.linspace` to default to the CPU device, so remote code that calls `.item()` on a tensor during `__init__` does not crash on meta tensors.

### The activation registry

`activations.py` defines small `nn.Module` classes: `GELUActivation`, `NewGELUActivation`, `GELUTanh`, `FastGELUActivation`, `QuickGELUActivation`, `ClippedGELUActivation`, `AccurateGELUActivation`, `MishActivation`, `LinearActivation`, `LaplaceActivation`, `ReLUSquaredActivation`, `SqrtSoftplusActivation`, `SoftcapActivation`, `SiTUActivation`, `XIELUActivation`, and more. Several are decorated with `@use_kernel_forward_from_hub("...")`, which lets the optional `kernels` package replace the forward pass with a fused kernel. When `kernels` is not installed the decorator is a no-op (`integrations/hub_kernels.py`).

`ACT2CLS` maps a string name to a class or to a `(class, kwargs)` tuple. `ACT2FN = ClassInstantier(ACT2CLS)` (`activations.py:379`). `ClassInstantier.__getitem__` returns `cls(**kwargs)` for a tuple, or the class itself otherwise. So `ACT2FN["gelu"]` returns an instance, while `ACT2FN["relu"]` returns the `nn.ReLU` class. `get_activation(name)` raises `KeyError` for unknown names. Model configs use it as `hidden_act="silu"`, and the model file does `self.act_fn = ACT2FN[config.hidden_act]`.

`ALL_LAYERNORM_LAYERS` is not in `activations.py`. It is `ALL_LAYERNORM_LAYERS = [nn.LayerNorm]` in `pytorch_utils.py:33`. Trainer and other tools use it to find normalization layers by `isinstance`.

### Tying weights

Tying means two module attributes point to the same `nn.Parameter`. The common case is `lm_head.weight` and `model.embed_tokens.weight`.

`get_expanded_tied_weights_keys(all_submodels=False)` (`modeling_utils.py:2434`) returns a `{target: source}` dict. It returns `{}` when `config.tie_word_embeddings` is false or when `_tied_weights_keys` is `None`. The mapping can contain regex patterns or module names, not only parameter names. In that case the method collects all parameter and buffer names and expands each pattern with `re.search`. If one source matches many targets, it cycles over the sources. There is a fast path: if every key looks like a plain parameter name (letters, digits, dots, underscores, ending in `weight` or `bias`), it returns a copy of the mapping. With `all_submodels=True` it walks every `PreTrainedModel` submodule and prefixes the keys.

`tie_weights(missing_keys=None, recompute_mapping=True)` (`modeling_utils.py:2548`) uses `self.all_tied_weights_keys` when `recompute_mapping` is false, and recomputes otherwise. For each pair it finds the parent module of the target, then does `setattr(parent, name, source_param)`. `_adjust_bias` pads the target bias to the weight shape and updates `out_features`.

The `missing_keys` argument is used during loading. Tying then becomes symmetric: if the source is missing from the checkpoint but the target exists, the pair is swapped. If both exist but their values differ, it warns and does not tie. If both are missing, it looks for another target tied to the same source. Section 03 explains the full loading path.

### Resizing the embeddings

`resize_token_embeddings(new_num_tokens, pad_to_multiple_of, mean_resizing)` (`modeling_utils.py:2651`) calls `_resize_token_embeddings`, which resizes the input embeddings with `_get_resized_embeddings` and the LM head with `_get_resized_lm_head`. Both keep the old rows and create new ones.

When `mean_resizing=True`, new rows are sampled from a multivariate normal distribution built from the old embedding mean and covariance (`_init_added_embeddings_weights_with_mean`). If the covariance is not positive definite, it repeats the mean instead. When `mean_resizing=False`, new rows use the normal initialization with `config.initializer_range`. After resizing, the method updates `config.get_text_config().vocab_size` and `self.vocab_size`, then calls `self.tie_weights()` again.

### Activation checkpointing and input gradients

The public method is now `activation_checkpointing_enable(activation_checkpointing_kwargs=None, every_n_layers=1, offload=False)` (`modeling_utils.py:3128`). `gradient_checkpointing_enable` still exists but is a deprecated alias that warns and will be removed in v6.

`activation_checkpointing_enable` first checks whether a subclass overrides the deprecated name, for backward compatibility. Then it calls `_activation_checkpointing_enable`. That method:

- raises if `supports_gradient_checkpointing` is false;
- defaults the kwargs to `{"use_reentrant": False}`;
- when `offload=True`, wraps `torch.utils.checkpoint.checkpoint` in `torch.autograd.graph.save_on_cpu`;
- builds `gradient_checkpointing_func = functools.partial(checkpoint_func, **kwargs)`;
- calls `_set_gradient_checkpointing(enable=True, gradient_checkpointing_func=..., every_n_layers=...)`, or falls back to the old `value=True` format if the subclass still uses it;
- calls `enable_input_require_grads()` when `main_input_name == "input_ids"` or a PEFT adapter is loaded.

`_set_gradient_checkpointing` (`modeling_utils.py:3230`) walks every module that has a `gradient_checkpointing` attribute. It stores `_gradient_checkpointing_func` on it. For `GradientCheckpointingLayer` instances it sets the flag to `layer_index % every_n_layers == 0`, so `every_n_layers=2` checkpoints every second block.

`enable_input_require_grads()` (`modeling_utils.py:2152`) finds the input embeddings and registers a forward hook on them. The hook sets `output.requires_grad_(True)` when grad mode is on. This is needed when the embeddings are frozen (adapters, PEFT) but the gradients must still flow back. `disable_input_require_grads()` removes the hooks. The hooks are stored in `self._require_grads_hooks`.

### The forward contract and `ModelOutput`

A model's `forward` takes tensors plus `**kwargs: Unpack[TransformersKwargs]` and returns a `ModelOutput` subclass. `TransformersKwargs` (`utils/generic.py:970`) is a `TypedDict` with optional keys such as `num_items_in_batch`, `output_hidden_states`, `output_attentions`, `output_router_logits`, `position_ids`, `is_causal`, `seq_idx` and the flash-attention variable-length fields.

`ModelOutput` (`utils/generic.py:514`) is an `OrderedDict` subclass with a metaclass, `_BCCacheNameMeta`. It behaves in three ways at once.

- Like a dict: it is an `OrderedDict`, so `.keys()`, `.values()` and `.items()` work.
- Like a tuple: `__getitem__` with an int or a slice calls `self.to_tuple()`.
- Like a dataclass: subclasses must be `@dataclass`, and fields are attributes.

The mechanism is `__post_init__` (`utils/generic.py:552`). `@dataclass` generates an `__init__` that sets attributes. `ModelOutput.__setattr__` writes a field into the dict when the value is not `None`. So only non-`None` fields appear in the dict. `to_tuple()` returns `tuple(self[k] for k in self.keys())`, which is why `return_dict=False` produces a compact tuple.

`__getitem__` with a string looks up the dict. With an int or slice it uses the tuple. `__delitem__`, `pop`, `update` and `setdefault` raise exceptions. `__reduce__` makes pickling work with dataclass fields.

The metaclass adds backward compatibility. Old code uses the names `past_key_values` or `cache_params`. The metaclass wraps the generated `__init__` to rename them to `cache`, and warns. The properties `past_key_values` and `cache_params` do the same on read.

`can_return_tuple` (`utils/generic.py:1066`) is the decorator that turns a `ModelOutput` into a tuple when `return_dict=False` is passed or when `config.return_dict` is false.

`modeling_outputs.py` defines the concrete dataclasses. They are grouped by task:

- Base outputs: `BaseModelOutput`, `BaseModelOutputWithNoAttention`, `BaseModelOutputWithPooling`, `BaseModelOutputWithPoolingAndNoAttention`, `BaseModelOutputWithPast`, `BaseModelOutputWithCrossAttentions`, `BaseModelOutputWithPastAndCrossAttentions`, `BaseModelOutputWithPoolingAndCrossAttentions`.
- Mixture-of-Experts: `MoEModelOutput`, `MoeModelOutputWithPast`, `MoeCausalLMOutputWithPast`, `MoEModelOutputWithPastAndCrossAttentions`.
- Encoder-decoder: `Seq2SeqModelOutput`, `Seq2SeqLMOutput`, `Seq2SeqMoEOutput`, `Seq2SeqSequenceClassifierOutput`, `Seq2SeqQuestionAnsweringModelOutput`, `Seq2SeqSpectrogramOutput`, `Seq2SeqTSModelOutput`, `Seq2SeqTSPredictionOutput`.
- Multimodal: `MultimodalModelOutput`, `MultimodalBaseModelOutputWithPast`, `MultimodalCausalLMOutputWithPast`, `MultimodalMoeBaseModelOutputWithPast`, `MultimodalMoeCausalLMOutputWithPast`.
- Causal LM: `CausalLMOutput`, `CausalLMOutputWithPast`, `CausalLMOutputWithCrossAttentions`.
- Task heads: `MaskedLMOutput`, `SequenceClassifierOutput`, `SequenceClassifierOutputWithPast`, `TokenClassifierOutput`, `QuestionAnsweringModelOutput`, `MultipleChoiceModelOutput`, `NextSentencePredictorOutput`.
- Vision and audio: `SemanticSegmenterOutput`, `ImageClassifierOutput`, `ImageClassifierOutputWithNoAttention`, `DepthEstimatorOutput`, `ImageSuperResolutionOutput`, `MaskedImageModelingOutput`, `Wav2Vec2BaseModelOutput`, `XVectorOutput`, `BackboneOutput`, `BaseModelOutputWithPoolingAndProjection`.

`MultimodalModelOutput` overrides `to_tuple()` to recurse into `image_outputs`, `video_outputs` and `audio_outputs`.

### Capturing optional outputs with hooks

Older versions threaded `output_hidden_states` and `output_attentions` through every layer. At this commit the forward pass returns only its main outputs, and the optional ones are captured with forward hooks.

`capture_outputs` (`utils/output_capturing.py:319`) is a decorator applied to `forward`. Model files declare `_can_record_outputs`, a dict like `{"hidden_states": LlamaDecoderLayer, "attentions": LlamaAttention}` (`models/llama/modeling_llama.py:329`). The base class registers it in `_CAN_RECORD_REGISTRY`. The decorator reads the `output_*` flags from the kwargs or the config, installs hooks lazily with `maybe_install_capturing_hooks`, activates a thread-local collector, runs the forward, and injects the collected tuples into the output object. It then converts to a tuple if `return_dict=False`.

So `LlamaModel.forward` ends with `return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)` (`models/llama/modeling_llama.py:400`). The `hidden_states` and `attentions` fields are filled later by the decorator when the user asks for them.

`merge_with_config_defaults` (`utils/generic.py:1151`) is the decorator below it. It fills arguments such as `use_cache`, `vision_feature_layer` and `is_causal` from the config, and warns when `use_cache=True` meets activation checkpointing. `check_model_inputs` is a deprecated alias.

### Device, dtype and `_from_config`

`ModuleUtilsMixin.device` returns the device of the first parameter. `dtype` returns the dtype of the first floating parameter. There is no `get_parameter_dtype` method at this commit.

`to()` (`modeling_utils.py:3740`), `cuda()`, `half()` and `float()` are overridden to protect quantized models. `to()` raises if you cast a bitsandbytes, GPTQ or Quark model to a new dtype, and gives special handling to HQQ layers, whose parameters can live on the meta device. `cuda()` raises for 8-bit bitsandbytes models. `half()` and `float()` raise when `is_quantized` is true.

`_from_config(config, **kwargs)` (`modeling_utils.py:1395`) is the "build from config only" path used by `AutoModel.from_config` and by composite models that build sub-models. It resolves `dtype` (with backward compatibility for `torch_dtype`), writes it to the config and all sub-configs, applies `attn_implementation` and `experts_implementation` kwargs, then builds a list of init contexts: `apply_patches()`, `local_torch_dtype(dtype)`, and optionally `allow_all_hub_kernels()` and the DeepSpeed ZeRO-3 contexts. It instantiates `cls(config, **kwargs)`, calls `patch_output_recorders(model)`, and finishes ZeRO-3 initialization if needed.

`get_init_context(...)` (`modeling_utils.py:3820`) is the version used by `from_pretrained`. It adds `init.no_tie_weights()` and, when not using ZeRO-3, `torch.device("meta")` and `init.meta_device_safe_creation_ops()`. So loading builds the model on the meta device, with no real memory, and ties nothing. The loader then fills the parameters.

`_get_dtype_plan(dtype)` (`modeling_utils.py:3860`) turns the fp32 flags into a plan. `_keep_in_fp32_modules` maps to `torch.float32` only when the requested dtype is fp16. `_keep_in_fp32_modules_strict` maps to fp32 for both fp16 and bf16. `models/gpt_oss/modeling_gpt_oss.py:388` is a real example (`["post_attention_layernorm", "input_layernorm", "norm"]`). The plan is passed to `LoadStateDictConfig.dtype_plan` and used by the loader.

`hf_device_map` is an optional attribute. Nothing in `modeling_utils.py` assigns it. It is read in `save_pretrained` (`modeling_utils.py:3514`) to detect offloaded modules, and in `generation/utils.py`. It is written by `accelerate`'s `dispatch_model`, which `accelerate_dispatch` calls (`integrations/accelerate.py:430`). `_skip_keys_device_placement` (default `["cache"]`) is forwarded to that call as `skip_keys`, so the cache is not moved with the weights.

### The `AttentionInterface` registry

`AttentionInterface` (`modeling_utils.py:5334`) is a subclass of `GeneralInterface` (`utils/generic.py:1256`). `GeneralInterface` is a `MutableMapping` with two layers: a class-level `_global_mapping` shared by every instance, and a per-instance `_local_mapping`. `__getitem__` checks the local mapping first. `register(key, value)` is a classmethod that edits the global mapping.

The global attention mapping contains `flash_attention_4`, `flash_attention_3`, `flash_attention_2` (all to `flash_attention_forward`), `flex_attention`, `sdpa`, and `paged|eager`. `ALL_ATTENTION_FUNCTIONS: AttentionInterface = AttentionInterface()` is the shared instance (`modeling_utils.py:5374`).

Model attention modules call `ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)` (`models/llama/modeling_llama.py:254`). `get_interface` validates the name and falls back to the given default. `"eager"` is not in the mapping, so eager attention is the default function defined in each model file. A model can create its own `AttentionInterface()` instance and override one entry locally without affecting others (`models/doge/modeling_doge.py:237`). Section 05 covers the backends and the masks.

### `modeling_layers.py`

`GradientCheckpointingLayer` (`modeling_layers.py:55`) is the base class of the repeated decoder block (for example `LlamaDecoderLayer`). It has two class attributes: `gradient_checkpointing = False` and `_can_checkpoint_with_cache = False`. Its `__init_subclass__` wraps `forward` in `forward_with_checkpointing` (`modeling_layers.py:83`).

The wrapper checkpoints only when three conditions hold: the layer flag is on, the model is in training mode, and grad mode is enabled. It also checks that it is the outermost wrapper, because subclasses of a layer get wrapped again. Before checkpointing it forces `use_cache=False`, and unless `_can_checkpoint_with_cache` is true it also sets `cache` and `layer_past` to `None`, with a warning. It saves and restores any `KVSharingDict` kwargs, so the cache is not updated twice on the backward replay. Then it calls `self._gradient_checkpointing_func(lambda *inputs: forward(self, *inputs, **kwargs), *args)`. It checkpoints `forward`, not `__call__`, so module hooks such as FSDP2's stay outside the checkpoint.

The file also defines generic task heads as mixins. `GenericForSequenceClassification`, `GenericForQuestionAnswering` and `GenericForTokenClassification` each build `AutoModel.from_config(config)` under `base_model_prefix`, add a small head, call `post_init`, and implement `forward`. A model uses them by multiple inheritance, for example `class Qwen3ForSequenceClassification(GenericForSequenceClassification, Qwen3PreTrainedModel): pass` (`models/qwen3/modeling_qwen3.py:499`).

Finally, `modeling_layers.py` holds the multi-token-prediction classes. `MtpLayer` and `MtpLayerHC` are extra decoder layers with their own norms and projections. `MtpModel` is a `PreTrainedModel` that shares the embedding, LM head and rotary embedding with the main model (`tie_with_main_model`), loads only the MTP weights from the checkpoint, and drafts several tokens in a loop in `forward`.

### `backbone_utils.py`

`BackboneType` is an enum with `TIMM` and `TRANSFORMERS`. `BackboneConfigMixin` (`backbone_utils.py:37`) manages `out_features` and `out_indices` for backbone configs. It keeps them aligned with `stage_names` through the properties and `set_output_features_output_indices`, validates them in `verify_out_features_out_indices`, and includes them in `to_dict()`.

`BackboneMixin` (`backbone_utils.py:189`) is mixed into a `PreTrainedModel` to make it a backbone. Its `__init__` picks the backend from the `timm_backbone` kwarg and calls `_init_timm_backbone` or `_init_transformers_backbone`. Its `post_init` calls `super().post_init()` and then `maybe_install_capturing_hooks(self)`, because backbones always capture hidden states. It exposes `out_features`, `out_indices`, `out_feature_channels`, `channels` and `forward_with_filtered_kwargs`.

`filter_output_hidden_states` is a decorator for backbone forwards. It forces `output_hidden_states=True` internally, then removes the field if the caller did not ask for it. `consolidate_backbone_kwargs_to_config` builds a backbone config from a repo id, a dict, or a default config type. `load_backbone(config)` returns `AutoBackbone.from_config(...)`.

### `pytorch_utils.py` and the other small helpers

`pytorch_utils.py` keeps only the torch-level helpers that have no better home:

- `ALL_LAYERNORM_LAYERS = [nn.LayerNorm]`.
- `softmax_backward_data(parent, grad_output, output)` - a version-stable wrapper around `torch._softmax_backward_data`.
- `prune_linear_layer(layer, index, dim=0)` - returns a new smaller `nn.Linear` that keeps only the rows (or columns) in `index`.
- `Conv1D(nf, nx)` - the GPT-style layer. The weight is stored transposed as `(nx, nf)`, and the forward is `torch.addmm(bias, x.view(-1, nx), weight)`.
- `apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *inputs)` - splits tensors into chunks, applies the function to each chunk (to save memory), and concatenates the results.
- `meshgrid(*tensors, indexing=None)` - a wrapper that always passes `indexing`.
- `move_to_device(value, device)` - moves tensors nested in dicts, lists and tuples.
- `id_tensor_storage(tensor)` - a unique id for a tensor storage, used to detect shared weights. It handles DTensors and XLA tensors.
- `compile_compatible_method_lru_cache` - an `lru_cache` that is bypassed while `torch.compile` traces.

`find_pruneable_heads_and_indices` is not in the tree at this commit. Only `prune_linear_layer` remains.

`utils/generic.py` also provides helpers used across the library: `is_tensor`, `is_torch_tensor`, `is_numpy_array`, framework-agnostic `transpose`, `reshape`, `squeeze`, `expand_dims`, `tensor_size`, `maybe_autocast`, `find_labels`, `can_return_loss`, `flatten_dict`, `filter_out_non_signature_kwargs`, `ContextManagers` (an `ExitStack` wrapper), `set_attribute_for_modules`, `del_attribute_from_modules`, `accepts_precomputed_kwargs`, `ExplicitEnum`, `PaddingStrategy`, `TensorType`, `retry`.

## Key data structures

`PreTrainedModel` class attributes (all overridable by subclasses):

| name | type | meaning |
| --- | --- | --- |
| `config_class` | `type[PreTrainedConfig]` | Config class used by `from_pretrained` and resolved in `__init_subclass__`. |
| `base_model_prefix` | `str` | Name of the attribute that holds the base model (`"model"` for Llama). |
| `main_input_name` | `str` | Main input argument, `"input_ids"` for text models. |
| `input_modalities` | `str` or `list[str]` | `"text"`, `"image"`, `"video"`, `"audio"`, or a list. |
| `_no_split_modules` | `set[str]` or `list[str]` | Module names that a device map must never split across devices. |
| `_skip_keys_device_placement` | `set[str]` or `list[str]` | Keys (default `["cache"]`) that a device map must not move. |
| `_keep_in_fp32_modules` | `set[str]` or `list[str]` | Modules kept in fp32 when the rest is fp16. |
| `_keep_in_fp32_modules_strict` | `set[str]` or `list[str]` | Modules kept in fp32 for fp16 and bf16. |
| `_tied_weights_keys` | `dict[str, str]` | `{target: source}` mapping, possibly with regexes. |
| `_keys_to_ignore_on_load_missing` | `set[str]` or `list[str]` | Regexes of missing checkpoint keys to ignore. |
| `_keys_to_ignore_on_load_unexpected` | `set[str]` or `list[str]` | Regexes of unexpected checkpoint keys to ignore. |
| `_keys_to_ignore_on_save` | `set[str]` or `list[str]` | Exact keys to leave out when saving. |
| `_supports_sdpa` | `bool` | The model has an SDPA attention path. |
| `_supports_flash_attn` | `bool` | The model has a Flash Attention path. |
| `_supports_flex_attn` | `bool` | The model has a Flex Attention path. |
| `_compatible_flash_implementations` | `list[str]` | Hub kernels the model author vouches for. |
| `_supports_context_parallel` | `bool` | The model can run under context parallelism (also checked against `layer_types` and `sliding_window`). |
| `supports_gradient_checkpointing` | `bool` | Activation checkpointing can be turned on. |
| `_can_compile_fullgraph` | `bool` | The forward can be compiled as one graph. |
| `_supports_attention_backend` | `bool` | The model can be a backend for TGI/vLLM. |
| `_can_record_outputs` | `dict` | Maps output names to `OutputRecorder` targets. |

`ModelOutput` behaviour:

| member | what it does |
| --- | --- |
| `__post_init__` | Copies non-`None` dataclass fields into the underlying `OrderedDict`. |
| `__getitem__(k)` | `k` is a string: dict lookup. `k` is an int or slice: `to_tuple()[k]`. |
| `__setattr__(name, value)` | Sets the attribute and, if it is a field and not `None`, the dict item. |
| `__setitem__(key, value)` | Sets the dict item and the attribute. |
| `to_tuple()` | `tuple(self[k] for k in self.keys())`. |
| `__delitem__`, `pop`, `update`, `setdefault` | Blocked, they raise. |
| `__reduce__` | Enables pickling of dataclass outputs. |
| `past_key_values`, `cache_params` | Backward-compatible properties that return `cache`. |

Main output classes and their fields:

| class | main fields |
| --- | --- |
| `BaseModelOutput` | `last_hidden_state`, `hidden_states`, `attentions` |
| `BaseModelOutputWithPast` | `last_hidden_state`, `cache`, `hidden_states`, `attentions` |
| `BaseModelOutputWithPooling` | `last_hidden_state`, `pooler_output`, `hidden_states`, `attentions` |
| `BaseModelOutputWithPastAndCrossAttentions` | `last_hidden_state`, `cache`, `hidden_states`, `attentions`, `cross_attentions` |
| `MoeModelOutputWithPast` | `last_hidden_state`, `cache`, `hidden_states`, `attentions`, `router_logits` |
| `CausalLMOutputWithPast` | `loss`, `logits`, `cache`, `hidden_states`, `attentions` |
| `MoeCausalLMOutputWithPast` | `loss`, `aux_loss`, `logits`, `cache`, `hidden_states`, `attentions`, `router_logits` |
| `Seq2SeqLMOutput` | `loss`, `logits`, `cache`, `decoder_hidden_states`, `decoder_attentions`, `cross_attentions`, `encoder_last_hidden_state`, `encoder_hidden_states`, `encoder_attentions` |
| `MaskedLMOutput` | `loss`, `logits`, `hidden_states`, `attentions` |
| `SequenceClassifierOutput` | `loss`, `logits`, `hidden_states`, `attentions` |
| `SequenceClassifierOutputWithPast` | `loss`, `logits`, `cache`, `hidden_states`, `attentions` |
| `TokenClassifierOutput` | `loss`, `logits`, `hidden_states`, `attentions` |
| `QuestionAnsweringModelOutput` | `loss`, `start_logits`, `end_logits`, `hidden_states`, `attentions` |
| `BackboneOutput` | `feature_maps`, `hidden_states`, `attentions` |
| `MultimodalCausalLMOutputWithPast` | text fields plus `image_outputs`, `video_outputs`, `audio_outputs` |

`LoadStateDictConfig` (`modeling_utils.py:171`) bundles the loading arguments: `pretrained_model_name_or_path`, `download_kwargs`, `use_safetensors`, `ignore_mismatched_sizes`, `sharded_metadata`, `device_map`, `disk_offload_folder`, `offload_buffers`, `dtype`, `dtype_plan`, `hf_quantizer`, `device_mesh`, `weights_only`, `weight_mapping`, `disable_mmap`. Section 03 explains how it is consumed.

## Pseudocode

Simplified construction and initialization path:

```python
# simplified
def __init__(self, config):
    nn.Module.__init__(self)
    if not isinstance(config, PreTrainedConfig):
        raise TypeError(...)
    self.config = config
    self.name_or_path = config.name_or_path
    # resolve backend early, on the internal attr
    config._attn_implementation_internal = self._check_and_adjust_attn_implementation(
        config._attn_implementation, is_init_check=True
    )
    if self.can_generate():
        self.generation_config = GenerationConfig.from_model_config(config)
    self.loss_type = match_class_name_against(LOSS_MAPPING, type(self).__name__)
    _CAN_RECORD_REGISTRY[self] = self._can_record_outputs
    # ... subclass builds its layers here ...

def post_init(self):
    self.init_parallel_plans()
    self.all_tied_weights_keys = self.get_expanded_tied_weights_keys(all_submodels=False)
    for attr in ("_keep_in_fp32_modules", "_no_split_modules", "_keys_to_ignore_on_save", ...):
        setattr(self, attr, set(getattr(self, attr) or []))
    for name, child in self.named_children():
        merge_tied_keys_with_prefix(name, child)
        merge_no_split_modules(child)
        merge_keys_to_ignore(child)      # no prefix: they are regexes
    self.init_weights()
    self._backward_compatibility_gradient_checkpointing()

def init_weights(self):
    if current_device() != torch.device("meta"):
        self.initialize_weights()
    self.tie_weights(recompute_mapping=False)
```

Simplified weight initialization with the guarded helpers:

```python
# simplified
@torch.no_grad()
@guard_torch_init_functions()      # patch torch.nn.init while this runs
def initialize_weights(self):
    def smart_apply(module, fn, is_custom_code):
        for child in module.children():
            if isinstance(child, PreTrainedModel):
                smart_apply(child, child._initialize_weights, is_custom_code)
            else:
                smart_apply(child, fn, is_custom_code)
        fn(module, is_custom_code)
    smart_apply(self, self._initialize_weights, self.is_custom_code())

def _initialize_weights(self, module, is_custom_code=False):
    if getattr(module, "_is_hf_initialized", False):
        return
    self._init_weights(module)
    module._is_hf_initialized = True

def _init_weights(self, module):
    std = initializer_range_or_default(self.config, 0.02)
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, ...)):
        normal_(module.weight, mean=0.0, std=std)   # guarded: skipped if initialized
        zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        normal_(module.weight, mean=0.0, std=std)
        if module.padding_idx is not None:
            zeros_(module.weight[module.padding_idx])
    elif is_norm(module):
        ones_(module.weight)
        zeros_(module.bias)

def normal_(tensor, mean=0.0, std=1.0):
    if not getattr(tensor, "_is_hf_initialized", False):
        return TORCH_INIT_FUNCTIONS["normal_"](tensor, mean=mean, std=std)
    return tensor
```

Simplified `ModelOutput` behaviour:

```python
# simplified
class ModelOutput(OrderedDict):
    def __post_init__(self):
        for f in dataclass_fields(self):
            value = getattr(self, f.name)
            if value is not None:
                self[f.name] = value          # only non-None fields enter the dict

    def __setattr__(self, name, value):
        if name in field_names(self) and value is not None:
            OrderedDict.__setitem__(self, name, value)
        object.__setattr__(self, name, value)

    def __getitem__(self, key):
        if isinstance(key, str):
            return dict(self.items())[key]   # dict-like
        return self.to_tuple()[key]          # tuple-like

    def to_tuple(self):
        return tuple(self[k] for k in self.keys())

# usage
out = CausalLMOutputWithPast(loss=None, logits=logits, cache=cache)
out.logits            # tensor
out[0]                # logits: first non-None field
out.to_tuple()        # (logits, cache)
```

## Knobs

| knob | where it is read | effect |
| --- | --- | --- |
| `config.dtype` / `torch_dtype` | `_from_config`, `_get_dtype`, `_get_dtype_plan` | Weight dtype at construction. `"auto"` reads the config, then the checkpoint. |
| `dtype` argument | `from_pretrained`, `_from_config` | Overrides the config dtype. |
| `attn_implementation` | `PreTrainedModel.__init__`, `_check_and_adjust_attn_implementation`, `set_attn_implementation` | Chooses `eager`, `sdpa`, `flash_attention_*`, `flex_attention`, `paged|eager` or a hub kernel. |
| `experts_implementation` | `_check_and_adjust_experts_implementation`, `set_experts_implementation` | Chooses `eager`, `batched_mm`, `grouped_mm` or `auto` for MoE layers. |
| `config.tie_word_embeddings` | `get_expanded_tied_weights_keys` | Enables or disables weight tying. |
| `config.initializer_range`, `init_std`, `initializer_factor` | `_init_weights` | Standard deviation of the default initialization. |
| `config.output_hidden_states` | `capture_outputs`, `merge_with_config_defaults` | Default for returning all hidden states. |
| `config.output_attentions` | `capture_outputs` | Default for returning attention weights. It also forces `attn_implementation="eager"` when set (`configuration_utils.py`). |
| `config.return_dict` | `can_return_tuple`, `capture_outputs` | If false, the output is converted to a tuple. |
| `config.use_cache` | `merge_with_config_defaults`, model forwards | Whether the KV cache is used. It is forced to false under activation checkpointing. |
| `config.gradient_checkpointing` | `post_init` via `_backward_compatibility_gradient_checkpointing` | Turns on activation checkpointing and is then deleted from the config. |
| `config.pad_token_id`, `bos_token_id`, `eos_token_id`, `sep_token_id` | `warn_if_padding_and_no_attention_mask` | Decide whether the padding warning is shown. |
| `config.layer_types`, `config.sliding_window` | `supports_context_parallel` | Rule out context parallelism for non-full attention. |
| `config.base_model_tp_plan`, `base_model_pp_plan`, `base_model_ep_plan`, `base_model_fsdp_plan` | `init_parallel_plans` | Parallelism plans merged into the instance. |
| `config.vocab_size` | `resize_token_embeddings` | Updated after an embedding resize. |
| `config.fusion_config` | `_from_config`, `get_init_context` | Selects fusion patches. |
| `config.tie_last_hidden_states` | `capture_outputs` | Whether `hidden_states[-1]` is replaced by `last_hidden_state`. |
| `config.is_causal` | `merge_with_config_defaults` | Temporarily set while building masks. |
| `num_labels`, `problem_type`, `classifier_dropout`, `hidden_dropout`, `token_classification_bias` | `GenericFor*` heads in `modeling_layers.py` | Shape and dropout of the generic heads. |
| `stage_names`, `out_features`, `out_indices` | `BackboneConfigMixin`, `BackboneMixin` | Which backbone stages are returned. |
| `num_mtp_layers`, `mtp_hidden_states_first`, `chain_hidden_post_norm` | `MtpModel` in `modeling_layers.py` | Number and layout of multi-token-prediction layers. |
| `USE_HUB_KERNELS` (env) | `integrations/hub_kernels.py:66` | Enables or disables hub kernels. |
| `XLA_USE_BF16`, `XLA_DOWNCAST_BF16` (env) | `modeling_utils.py:163` | Module-level XLA dtype flags. |
| `max_shard_size`, `variant`, `push_to_hub`, `save_peft_format`, `save_original_format` | `save_pretrained` | How the checkpoint is written. Section 03 covers it. |

## How it connects

- From §01 (Entrypoints, lazy imports and configuration): `PreTrainedModel` receives a `PreTrainedConfig`. The `_attn_implementation` property, `sub_configs`, `get_text_config()`, `dtype`, `return_dict` and `output_attentions` all live in `configuration_utils.py`. The class is also exposed lazily through `utils/dummy_pt_objects.py` when torch is absent.
- To §03 (Loading a checkpoint): `from_pretrained`, `save_pretrained`, `_load_pretrained_model`, `_finalize_model_loading`, `LoadStateDictConfig`, `_get_resolved_checkpoint_files` and `_get_dtype` are all in `modeling_utils.py` but belong to that section. This section only covers what the base class does around them: meta-device construction, `_get_dtype_plan`, and tying after loading.
- To §04 (Auto classes): `AutoModel.from_config` calls `PreTrainedModel._from_config` (`models/auto/auto_factory.py:233`). `register_for_auto_class` sets `_auto_class`, which `is_remote_code()` reads.
- To §05 (Attention): `AttentionInterface`, `ALL_ATTENTION_FUNCTIONS` and `_check_and_adjust_attn_implementation` are defined here. The backends, the masks (`masking_utils.py`) and the kernel details belong to that section.
- To §06 (Qwen3 end to end): Qwen3 is the concrete example of every rule here: `Qwen3PreTrainedModel` flags, `Qwen3Model.post_init()`, `Qwen3ForCausalLM(Qwen3PreTrainedModel, GenerationMixin)`.
- To §09 and §11 (Generation and KV caches): `GenerationMixin` is mixed into the task heads, not the base class. `ModelOutput` fields such as `cache` are the link to the cache classes.
- To §12 (Training): `Trainer` reads `num_parameters()`, calls `activation_checkpointing_enable`, and relies on `ModelOutput` for loss values.
- To §13 (Quantization): `to()`, `cuda()`, `half()`, `float()`, `dequantize()`, `hf_quantizer` and `_get_dtype_plan` are the base-class guards around quantized weights.
- To §14 (Distributed): `DistributedMixin` provides `_tp_plan`, `_fsdp_plan`, `_pp_plan`, `_ep_plan`, `tp_size`, `fsdp_size`, and `unwrap_model` unwraps distributed containers.

## Not confirmed

- `get_extended_attention_mask` does not exist in the tree at this commit. Mask creation now lives in `masking_utils.py` (covered in §05). I could not confirm any remaining forwarding method with that name.
- `find_pruneable_heads_and_indices` does not exist in the tree at this commit. Only `prune_linear_layer` remains in `pytorch_utils.py`.
- `num_parameters_with_tensor_parallel` and `get_parameter_dtype` do not exist in the tree at this commit. `num_parameters` is on `ModuleUtilsMixin`, and `get_parameter_dtype` was replaced by the `dtype` property.
- Nothing inside `transformers` assigns `hf_device_map`. It is read in `modeling_utils.py` and `generation/utils.py`, and `accelerate`'s `dispatch_model` is called at `integrations/accelerate.py:430`. I could not confirm in this repository where accelerate sets the attribute.
- The exact list of attention backends and their kernels is not confirmed here; it is deferred to §05 and `integrations/hub_kernels.py`.
- `PreTrainedModel` no longer inherits `GenerationMixin` at this commit, but `can_generate()` still contains backward-compatibility logic and a warning for models that only override `prepare_inputs_for_generation`. I could not confirm when that fallback is removed.
