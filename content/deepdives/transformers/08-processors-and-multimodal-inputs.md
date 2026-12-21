# 08. Processors and multimodal inputs

> Scope: `src/transformers/processing_utils.py`, `src/transformers/image_utils.py`, `src/transformers/image_processing_utils.py`, `src/transformers/image_processing_base.py`, `src/transformers/image_processing_backends.py`, `src/transformers/image_transforms.py`, `src/transformers/image_processing_outputs.py`, `src/transformers/vision_utils.py`, `src/transformers/video_utils.py`, `src/transformers/video_processing_utils.py`, `src/transformers/feature_extraction_utils.py`, `src/transformers/feature_extraction_sequence_utils.py`, `src/transformers/audio_utils.py`, `src/transformers/utils/chat_template_utils.py`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart LR
    A["AutoProcessor.from_pretrained"] --> B["ProcessorMixin"]
    B --> C["tokenizer"]
    B --> D["image_processor"]
    B --> E["video_processor"]
    B --> F["feature_extractor or audio_processor"]
    D --> G["BaseImageProcessor"]
    G --> H["TorchvisionBackend"]
    G --> I["PilBackend"]
    E --> H
    C --> J["input_ids and attention_mask"]
    H --> K["pixel_values"]
    I --> K
    E --> L["pixel_values_videos"]
    F --> M["input_values and attention_mask"]
    J --> N["model forward"]
    K --> N
    L --> N
    M --> N
```

A processor is a thin coordinator. It owns a tokenizer plus one or more modality preprocessors.
It turns chat messages into text with placeholder tokens, expands those placeholders, and
tokenizes the result.
Images, videos and audio become tensors with their own keys (`pixel_values`,
`pixel_values_videos`, `input_values`).
Everything is returned in one `BatchFeature`, ready for a model.

## What this part does

A multimodal model reads more than text. It reads images, video frames and audio waveforms.
Each of those inputs needs its own preprocessing: decode, resize, crop, rescale, normalize, pad.
Text needs a tokenizer. Something must join the pieces and keep the text and the media aligned.

That "something" is a processor, built on `ProcessorMixin` in `src/transformers/processing_utils.py`.
The class composes sub-processors that are declared as attributes: `tokenizer`,
`image_processor`, `video_processor`, `feature_extractor`, `audio_processor`, and optionally
`audio_tokenizer`.

Input:

- text: a string or a list of strings, or chat messages (`list[dict]`).
- images: `ImageInput` (PIL, NumPy, torch tensor, nested lists, URL or path strings).
- videos: `VideoInput` (frame lists, 4-D arrays, tensors, URLs or paths).
- audio: `AudioInput` (NumPy arrays, torch tensors, lists, URL or path strings).
- kwargs: per-modality options that are typed by `ProcessingKwargs`.

Output: a `BatchFeature` (defined in `src/transformers/feature_extraction_utils.py`) with keys such
as `input_ids`, `attention_mask`, `pixel_values`, `pixel_values_videos`, `input_values`,
`mm_token_type_ids`, `text_replacement_offsets` and optionally `video_metadata`.

Real entry points:

- `ProcessorMixin.__call__` (`processing_utils.py`) and `ProcessorMixin.apply_chat_template`.
- `ProcessorMixin.from_pretrained` / `save_pretrained`.
- `AutoProcessor` in `src/transformers/models/auto/processing_auto.py` (covered in §04 Auto classes).
- `BaseImageProcessor.preprocess` (`image_processing_utils.py`) and `VideoProcessorMixin.preprocess`
  (`video_processing_utils.py`).
- `load_image` / `load_images` (`image_utils.py`), `load_video` (`video_utils.py`),
  `load_audio` (`audio_utils.py`).
- `render_jinja_template` (`utils/chat_template_utils.py`).

## File map

| path | what it does |
| --- | --- |
| `src/transformers/processing_utils.py` | `ProcessorMixin` and `OmniModalProcessorMixin`: kwargs TypedDicts, `__call__`, chat template handling, placeholder replacement, save/load. |
| `src/transformers/image_utils.py` | `ImageInput`, image type checks, `load_image(s)`, `SizeDict`, channel-format inference, size helpers. |
| `src/transformers/image_processing_base.py` | `ImageProcessingMixin`: save/load image processors, `fetch_images`, and the `BatchFeature` subclass. |
| `src/transformers/image_processing_utils.py` | `BaseImageProcessor`: the preprocessing pipeline and size-dict helpers. |
| `src/transformers/image_processing_backends.py` | `TorchvisionBackend` and `PilBackend`: real resize/crop/pad/normalize operations. |
| `src/transformers/image_transforms.py` | Backend-neutral NumPy/torch image operations and shape grouping helpers. |
| `src/transformers/image_processing_outputs.py` | `SemanticSegmentationPostProcessorOutput`, a typed `BatchFeature`. |
| `src/transformers/vision_utils.py` | Trace-friendly helpers that precompute vision tensors from `grid_thw`. |
| `src/transformers/video_utils.py` | `VideoInput`, `VideoMetadata`, video decoders, frame sampling, batching, padding. |
| `src/transformers/video_processing_utils.py` | `VideoProcessorMixin` and `BaseVideoProcessor`: decode, sample, resize, crop, normalize. |
| `src/transformers/feature_extraction_utils.py` | `BatchFeature` and `FeatureExtractionMixin`: tensor conversion and `preprocessor_config.json` save/load. |
| `src/transformers/feature_extraction_sequence_utils.py` | `SequenceFeatureExtractor`: padding, truncation and attention masks for audio sequences. |
| `src/transformers/audio_utils.py` | `load_audio`, format sniffing, mel filter banks, windowing, spectrograms, dB conversion. |
| `src/transformers/utils/chat_template_utils.py` | Jinja sandbox, chat rendering, tool JSON schemas, control-token marking. |

Related files outside the scope of this section:

- `src/transformers/models/auto/image_processing_auto.py` and `processing_auto.py` map model
  types to processor classes and pick the image backend (§04 Auto classes).
- A model's own processor, for example `src/transformers/models/llava/processing_llava.py`,
  supplies the model-specific placeholder logic.

## How it works, step by step

### 1. `ProcessorMixin` composition and `__init__`

`ProcessorMixin` (`processing_utils.py`) declares the possible sub-processor slots as class
annotations: `tokenizer`, `feature_extractor`, `image_processor`, `video_processor`,
`chat_template`.

The class does not hardcode the argument list. `get_attributes()` inspects the subclass
`__init__` signature. It keeps every parameter name that contains one of the modality keys of
`MODALITY_TO_AUTOPROCESSOR_MAPPING` (`image_processor`, `video_processor`, `feature_extractor`,
`audio_processor`, `tokenizer`). So `LlavaProcessor.__init__(image_processor, tokenizer, ...)`
declares two attributes. `audio_tokenizer` is explicitly skipped. For legacy processors that
expose `<attribute>_class` class attributes instead of a real signature, `get_attributes()`
falls back to those hints.

`__init__` then:

1. Pops `chat_template` from kwargs. It can never be positional.
2. Pops an optional `audio_tokenizer`, checks it is a `PreTrainedAudioTokenizerBase` (a model
   class, not a preprocessing class), and stores it.
3. Rejects every leftover kwarg that is not in `get_attributes()` with `TypeError`.
4. Fills kwargs from positional args, in attribute order. A name given twice is a `TypeError`.
5. Requires exactly one value per attribute, else `ValueError`.
6. For each value, calls `check_argument_for_proper_class(attribute_name, arg)` and then
   `setattr`.

`check_argument_for_proper_class` maps the attribute to its canonical modality with
`_get_modality_for_attribute` (so `encoder_image_processor` maps to `image_processor`). It reads
the expected class from `MODALITY_TO_BASE_CLASS_MAPPING`:

| attribute | expected base class |
| --- | --- |
| `tokenizer` | `PreTrainedTokenizerBase` or `MistralCommonBackend` |
| `image_processor` | `ImageProcessingMixin` |
| `video_processor` | `VideoProcessorMixin` |
| `feature_extractor`, `audio_processor` | `FeatureExtractionMixin` |
| `audio_tokenizer` | one of several audio tokenizer model classes |

The class name is resolved by `get_possibly_dynamic_module`, which first looks in the
`transformers` namespace and then in the Auto mappings. This is how remote-code classes are
accepted. A wrong class raises `TypeError`.

### 2. `__call__` and `_merge_kwargs`

`ProcessorMixin.__call__(images=None, text=None, videos=None, audio=None, **kwargs)` runs this path:

1. `prepare_inputs_layout` normalizes the inputs. If the processor has any multimodal special
   token, text is wrapped in a list. Audio is fetched through `_audio_processor.fetch_audio`
   and flattened by `make_list_of_audio`. Images are fetched by
   `self.image_processor.fetch_images`, which turns URL or path strings into real images.
2. `validate_inputs` raises if all four inputs are `None`, and rejects the deprecated `audios`
   kwarg. It also counts placeholder strings in the text: `text.count(self.image_token)` must
   equal the number of images, and the same for `video_token` and `audio_token`. A mismatch, or
   a placeholder with no media, is a `ValueError`.
3. `_merge_kwargs` builds a dict with four keys: `text_kwargs`, `images_kwargs`, `videos_kwargs`,
   `audio_kwargs`.
4. Each modality is processed if it is present and its sub-processor exists.
5. Text is expanded (step 3 below) and tokenized.
6. All outputs are merged into one `BatchFeature` dict and returned as
   `BatchFeature(data, tensor_type=return_tensors, skip_tensor_conversion=...)`.

`_merge_kwargs` has a documented priority order, from highest to lowest:

1. Flat kwargs passed to `__call__`, such as `padding="max_length"` (kept for backward
   compatibility).
2. Modality dicts, such as `text_kwargs={"padding": "max_length"}` (the recommended API).
3. `common_kwargs` passed by the user.
4. `_defaults["common_kwargs"]` on the `ProcessingKwargs` subclass.
5. Tokenizer attributes and tokenizer init kwargs.
6. `_defaults[modality]` on the `ProcessingKwargs` subclass (deprecated).
7. Processor class attributes such as `text_kwargs = {...}`.

The valid keys per modality come from two places: the model's `ModelProcessorKwargs` TypedDict
and the sub-processor's own `valid_kwargs`. A key that no modality accepts produces a
warning and is ignored. Hugging Face Hub's `validate_typed_dict` checks types at the end.

### 3. Chat messages, placeholders, and where the image token goes

`apply_chat_template` is the multimodal entry point for conversations. Its flow:

1. `_resolve_chat_template` picks the template. A dict of templates needs a `"default"` entry,
   or an explicit name.
2. `_prepare_processor_kwargs` separates template variables (found by
   `_get_template_variables`, which uses `jinja2.meta.find_undeclared_variables`) from processor
   kwargs. It also validates `continue_final_message` against `add_generation_prompt` and
   `return_assistant_tokens_mask`.
3. `_resolve_audio_loading_params` picks the sampling rate (audio kwargs, then the audio
   processor's `sampling_rate`, then 16000) and the load backend.
4. `_normalize_conversations` batches a single conversation, converts message objects and
   Pydantic models to dicts, drops `None` values, and rewrites OpenAI `image_url` blocks into
   `{"type": "image", "url": ...}`.
5. When `tokenize=True`, `_multimodal_inputs_from_conversations` walks every message and pulls
   media out of content blocks:
   - image blocks: keys `image`, `url`, `path`, `base64`;
   - video blocks: keys `video`, `url`, `path`;
   - audio blocks: keys `audio`, `url`, `path`, decoded with `load_audio`.
   Images and videos stay nested per conversation. Audio is flattened.
6. `render_jinja_template` renders the conversation. The template writes the placeholder
   strings, for example `<image>`, into the prompt.
7. `self(text=prompt, images=..., videos=..., audio=..., **processor_kwargs)` runs the full
   processor call.

Inside `__call__`, `_process_images` first runs the image processor. Then, for each image, it
calls `replace_image_token(processed_images, image_idx, **kwargs)`, which each model overrides.
For Llava (`processing_llava.py`):

```python
height, width = get_image_size(to_numpy_array(pixel_values))
num_image_tokens = (height // self.patch_size) * (width // self.patch_size) + self.num_additional_image_tokens
if self.vision_feature_select_strategy == "default":
    num_image_tokens -= 1
return self.image_token * num_image_tokens
```

So the answer to "where does the image token go in `input_ids`" is: the template puts one
`image_token` string where the image belongs. `get_text_with_replacements` swaps the i-th
occurrence for the i-th replacement string, which is `image_token` repeated N times. The
tokenizer then turns those N copies into N token ids. The model uses those positions to scatter
the vision embeddings.

`get_text_with_replacements` builds a named regex only for modalities that have replacements:

```python
token_groups.append(f"(?P<image>{_UNMARKED}{re.escape(image_token)})")
```

`_UNMARKED` is a negative lookbehind for the private-use control marker, so text that was
sanitized is not expanded. Each match consumes the next replacement from an iterator. The
method also returns per-sample offsets with `type`, `span`, `new_span`, `text` and `replacement`.
That is how `text_replacement_offsets` is produced, and how assistant masks are later corrected
by `_adjust_assistant_masks_indices`.

After tokenization, `_check_special_mm_tokens` counts modality token ids in `input_ids` and
compares them with the number of placeholder strings in the text. A mismatch usually means
truncation split an expanded placeholder, and it raises a `ValueError`.

`create_mm_token_type_ids` builds a parallel `mm_token_type_ids` array: `0` for text, `1` for
image ids, `2` for video ids, `3` for audio ids. The id lists come from `image_token_ids`,
`video_token_ids` and `audio_token_ids`, which a model can extend with extra ids such as
begin/end-of-image or row/column tokens.

### 4. Saving and loading: `processor_config.json`

`save_pretrained(save_directory)`:

- Tokenizer attributes are saved by the tokenizer itself, with
  `_set_processor_class(self.__class__.__name__)`. The primary tokenizer goes to the root. Extra
  tokenizers such as `decoder_tokenizer` go to their own subfolder.
- `chat_template` is not written into the JSON. A string is written to `chat_template.jinja`.
  A dict writes the `default` entry there and the other entries to
  `additional_chat_templates/<name>.jinja`. Template names are checked against path traversal
  (CWE-22) by comparing resolved parents.
- `to_dict()` writes the rest to `processor_config.json` (`PROCESSOR_NAME`). It deep-copies the
  instance dict but skips tokenizer attributes, keeps only keys from `__init__` plus
  `get_attributes()` plus `auto_map`, drops `chat_template`, converts nested `PushToHubMixin`
  objects with their own `to_dict()`, casts NumPy arrays to lists, and adds
  `processor_class`.

`from_pretrained`:

1. `get_processor_dict` resolves the revision once with `resolve_revision` and reads
   `processor_config.json`. It also reads the legacy `chat_template.json`, the modern
   `chat_template.jinja`, every file in `additional_chat_templates/`, and
   `audio_tokenizer_config.json`. A single chat template is flattened to a string. If an audio
   tokenizer is referenced, its class and path are loaded with `from_pretrained`.
2. `_resolve_subprocessors` instantiates each attribute. Tokenizers go through
   `_load_tokenizer_from_pretrained` (extra tokenizers load from a subfolder with a deprecated
   fallback to the root). Other modalities go through their Auto class. A nested
   `subprocessor_dict` inside `processor_config.json` is used when present, otherwise the Auto
   class downloads the file. `<attribute>_kwargs` can be passed per sub-processor.
3. `from_dict` pops `auto_map` and `processor_class`, applies user kwargs, splits the dict into
   valid and unused keys with `validate_init_kwargs`, and calls `cls(**valid_kwargs)`.

```mermaid
flowchart TD
    A["ProcessorMixin.from_pretrained"] --> B["get_processor_dict"]
    B --> C["processor_config.json"]
    B --> D["chat_template.jinja and additional templates"]
    B --> E["audio_tokenizer_config.json"]
    A --> F["_resolve_subprocessors"]
    F --> G["AutoTokenizer"]
    F --> H["AutoImageProcessor"]
    F --> I["AutoVideoProcessor"]
    F --> J["AutoFeatureExtractor"]
    A --> K["from_dict"]
    K --> L["validate_init_kwargs"]
    L --> M["ProcessorMixin.__init__"]
```

### 5. Images: accepted sources and loading

`ImageInput` in `image_utils.py` is a union of `PIL.Image.Image`, `np.ndarray`, `torch.Tensor`
and lists of these. Two helpers say what is valid: `is_valid_image` and
`is_valid_list_of_images`. `get_image_type` returns an `ImageType` enum (`PIL`, `TORCH`, `NUMPY`).

`load_image(image, timeout=None)` accepts:

- an `http://` or `https://` URL: fetched with `httpx.get(..., follow_redirects=True)` and opened
  from a `BytesIO`;
- a local file path that exists: opened with `PIL.Image.open`;
- a base64 string, optionally prefixed with `data:image/`: the prefix is stripped and
  `base64.decodebytes` runs;
- an existing PIL image.

Anything else raises `TypeError` or `ValueError`. The result is always a PIL image:
`PIL.ImageOps.exif_transpose` fixes orientation, then `convert("RGB")`.

`load_images` recurses over lists and lists of lists, so it returns one image, a list, or a
list of lists. `load_image_as_tensor` is the torchvision-backend variant. It requires
torchvision, decodes with torchcodec (>= 0.16) or `torchvision.io.decode_image` with EXIF
orientation, and returns a `[C, H, W]` uint8 RGB tensor.

Structural helpers normalize nesting:

- `make_list_of_images`: a list of images, a batch array (ndim + 1), or a single image.
- `make_flat_list_of_images`: flattens nested lists.
- `make_nested_list_of_images`: keeps one list per batch item.
- `infer_channel_dimension_format`: returns `ChannelDimension.FIRST` or `LAST`. It warns and
  assumes first when both ends could be the channel axis.
- `get_image_size`, `get_max_height_width`, `get_image_size_for_max_height_width`.

`SizeDict` (a dataclass) is the canonical size object: `height`, `width`, `longest_edge`,
`shortest_edge`, `max_height`, `max_width`, `min_pixels`, `max_pixels`. It is hashable,
iterable (only non-`None` fields), indexable, and comparable to plain dicts.

### 6. The image processor stack and how a backend is picked

There are three layers.

`ImageProcessingMixin` (`image_processing_base.py`) is the save/load layer. It reads
`preprocessor_config.json` (`IMAGE_PROCESSOR_NAME`), preferring a nested `"image_processor"`
entry inside `processor_config.json`. It writes its own config with `to_json_file`, and
`fetch_images` converts URL/path strings to images while passing real images through.

`BaseImageProcessor` (`image_processing_utils.py`) is the pipeline layer. It sets
`valid_kwargs = ImagesKwargs`, `model_input_names = ["pixel_values"]`, `rescale_factor = 1/255`.
Its `preprocess` method:

1. validates types with `validate_typed_dict`;
2. merges passed kwargs with instance defaults and standardizes them
   (`_merge_and_standardize_kwargs`, `_standardize_kwargs`: size dicts to `SizeDict`, lists to tuples);
3. validates combinations (`_validate_preprocess_kwargs` → `validate_preprocess_arguments`:
   rescale needs a factor, normalize needs mean and std, resize needs size and resample);
4. calls `_preprocess_image_like_inputs`, which prepares inputs and dispatches to `_preprocess`.

`_prepare_image_like_inputs` flattens inputs (`_prepare_images_structure`), then applies the
backend's `process_image` to each item.

The backend layer (`image_processing_backends.py`) provides two concrete classes:

- `TorchvisionBackend` (requires torch and torchvision): works on `torch.Tensor`, channel-first,
  can run on GPU, groups same-shape images into batches, and fuses rescale + normalize into one
  operation (`_fuse_mean_std_and_rescale_factor`, `rescale_and_normalize`).
- `PilBackend` (requires vision): works on `np.ndarray`, CPU only, loops image by image.

Both expose a `backend` property (`"torchvision"` or `"pil"`) and implement `process_image`,
`_preprocess`, `resize`, `center_crop`, `rescale`, `normalize` and `pad`. `BaseImageProcessorFast`
is kept as an alias of `TorchvisionBackend` at the end of the file.

Backend selection happens at load time in `AutoImageProcessor` (`image_processing_auto.py`),
not inside the processor:
`_resolve_backend(backend, use_fast, base_class_name)` returns an explicit backend, converts the
deprecated `use_fast` flag, or chooses `"torchvision"` when torchvision is available and
`"pil"` otherwise. A short list, `DEFAULT_TO_PIL_BACKEND_IMAGE_PROCESSORS` (Lanczos-based
processors such as `ChameleonImageProcessor` on torchvision < 0.27), is forced to PIL.
`_load_backend_class` then looks up `{backend: class}` in the Auto mapping and falls back to the
other backend if the requested one is unavailable. Model classes exist in pairs, for example
`LlavaImageProcessor` (TorchvisionBackend) and `LlavaImageProcessorPil` (PilBackend).

### 7. `image_transforms.py`: the operations

These are plain functions on NumPy arrays (some also accept torch tensors), format-aware via
`data_format` / `input_data_format`:

- `to_channel_dimension_format`: move the channel axis to first or last.
- `rescale`: multiply by a scale, upcasting to float64 first and downcasting at the end.
- `to_pil_image`: convert to PIL, rescaling to 0-255 when needed.
- `get_size_with_aspect_ratio`, `get_resize_output_image_size`: compute target size.
- `resize`: resize through PIL, preserving the input channel format.
- `normalize`: `(image - mean) / std`, per channel.
- `center_crop`: crop the center. If the image is smaller, it pads with zeros first.
- `pad`: `np.pad` with constant, reflect, replicate or symmetric modes.
- `convert_to_rgb`: grayscale repeat or alpha blend on white.
- `flip_channel_order`: RGB to BGR or back.
- `divide_to_patches`, `split_to_tiles`: cut an image into patches or tiles.
- `center_to_corners_format`, `corners_to_center_format`: bounding-box formats.
- `rgb_to_id`, `id_to_rgb`: segmentation map encoding.
- `group_images_by_shape`, `reorder_images`: batching helpers.

An `ImageProcessor` composes these by inheriting a backend and setting class attributes
(`do_resize`, `size`, `do_center_crop`, `crop_size`, `do_rescale`, `rescale_factor`,
`do_normalize`, `image_mean`, `image_std`, `do_pad`, `do_convert_rgb`). The backend `_preprocess`
reads them in order: resize, center crop, rescale, normalize, pad. A model can override
`_preprocess` for custom work, as `LlavaImageProcessor` does when it pads to a square.

### 8. Batching and outputs

The batch path for a list of images:

1. `fetch_images` loads strings.
2. `make_flat_list_of_images` flattens nested lists.
3. `process_image` converts each item to the backend format, channel-first.
4. `group_images_by_shape` groups images with the same shape and stacks each group with
   `torch.stack` (a single image is `unsqueeze(0)` instead, to avoid a copy).
5. The backend runs resize, crop, rescale, normalize and pad once per group.
6. `reorder_images` puts results back in the original order.

`group_images_by_shape` chooses `disable_grouping` when it is `None`: true on CPU, false on GPU.
The shape key is everything after the batch dimension (`image.shape[1:]`).

The result is a `BatchFeature` (subclass in `image_processing_base.py`). When `return_tensors`
is set (`"pt"` or `"np"`), `BatchFeature.convert_to_tensors` stacks the per-image values into
one tensor under `pixel_values`: `(batch, channels, height, width)` for images.

`pixel_mask` is not produced by the shared `_preprocess`. The backend `pad(..., return_mask=True)`
can build a mask with ones inside the original image area and zeros in the padding, and
model-specific processors (for example GroundingDino and BridgeTower) add `pixel_mask` to their
output dict. Detection models mainly use it.

`image_processing_outputs.py` is small at this commit. It holds
`SemanticSegmentationPostProcessorOutput(BatchFeature)` with `segmentation` (class id per pixel)
and `segmentation_scores` (per-class scores). OneFormer and Conditional DETR post-processing
return it.

### 9. Video: loading, sampling and the video processor

`video_utils.py` defines `VideoInput`: a list of PIL frames, a 4-D NumPy array or tensor
`(num_frames, C, H, W)`, nested lists, or URL/path strings (also nested).

`VideoMetadata` is a dataclass and a `Mapping` with fields `total_num_frames`, `fps`, `width`,
`height`, `duration`, `video_backend` and `frames_indices`. It adds two properties:
`timestamps` (`frame_idx / fps`) and `sampled_fps`
(`len(frames_indices) / total_num_frames * fps`).

Decoding goes through `load_video(video, num_frames, fps, backend="pyav", sample_indices_fn=None)`.
`VIDEO_DECODERS` maps backend names to functions: `decord`, `opencv`, `pyav`, `torchvision`,
`torchcodec`. Each decoder reads metadata, calls the sampling function to get frame indices,
and returns frames plus metadata. URLs are fetched with `httpx`; YouTube URLs go through
`yt_dlp`; local paths are passed to the decoder.

Frame sampling is `default_sample_indices_fn(metadata, num_frames, fps)`:

- if `fps` is given and `num_frames` is not, `num_frames = max(1, int(total / video_fps * fps))`;
- if `num_frames` is given, it must not exceed the total, and indices are
  `np.arange(num_frames) * total_num_frames // num_frames`;
- with neither, every frame is used.

`make_batched_videos` normalizes any `VideoInput` to a list of videos, stacking PIL frame lists
into arrays. `make_batched_metadata` builds or validates one `VideoMetadata` per video and raises
when the counts differ.

`VideoProcessorMixin` (`video_processing_utils.py`) is the base of video processors. Its
`preprocess`:

1. validates kwargs (`validate_kwargs`, `validate_typed_dict`) and merges defaults;
2. pops `input_data_format`, `do_convert_rgb`, `do_sample_frames`, `device`, `video_metadata`;
3. builds `sample_indices_fn = partial(self.sample_frames, ...)` when sampling is on;
4. `_decode_and_sample_videos`: decode URLs/paths with `fetch_videos`, or sample already-decoded
   arrays with `video[indices]`;
5. `_prepare_input_videos`: convert to tensor, channel-first, optional RGB, optional device;
6. `_preprocess`: group by shape (key includes number of frames), resize, crop, rescale,
   normalize, and return `BatchFeature({"pixel_values_videos": ...})`;
7. if `return_metadata` is set, adds `video_metadata`.

`BaseVideoProcessor(VideoProcessorMixin, TorchvisionBackend)` reuses the image backend methods on
4-D tensors, where the leading axis is frames. `group_videos_by_shape` / `reorder_videos` in
`video_utils.py` do the batching. Each video becomes `(num_frames, C, H, W)`. A batch of
same-shape videos becomes `(batch, num_frames, C, H, W)`.

### 10. Audio and feature extraction

`audio_utils.py` defines `AudioInput` as NumPy arrays, torch tensors, or sequences of them.

`load_audio(audio, sampling_rate=16000, timeout=None, backend="auto")`:

- a NumPy array passes through unchanged;
- a string may be an `http(s)://` URL, a local file, or base64 (optionally a `data:` URI);
- `backend="auto"` uses torchcodec when version >= 0.3 and usable, else soundfile;
  `"torchcodec"`, `"soundfile"` and `"torchaudio"` force one, and `"librosa"` is a deprecated alias
  of `"soundfile"`;
- soundfile decoding downmixes to mono by averaging, then resamples with `soxr` and pads or trims
  to `ceil(num_samples * sampling_rate / src_rate)`, matching `librosa.load`;
- torchaudio decoding uses `torchaudio.functional.resample`;
- torchcodec uses `AudioDecoder(source, sample_rate, num_channels=1)`;
- the output is a float32 mono NumPy array.

`get_audio_filetype(data)` sniffs magic bytes (WAV, MP4, OGG, FLAC, MP3 and many more).
Formats in `TORCHCODEC_ONLY_FILETYPES` (video containers such as MP4, MKV, WebM, plus AAC, AMR)
need torchcodec.

Other helpers: `is_valid_audio`, `make_list_of_audio` (flattens nested lists),
`make_list_of_audio_chat_template`, `make_audio_chat_template_content`, `resolve_language`,
`prepare_language_inputs`, and the signal-processing functions `hertz_to_mel`, `mel_to_hertz`,
`mel_filter_bank`, `chroma_filter_bank`, `window_function`, `spectrogram`, `spectrogram_batch`,
`power_to_db`, `amplitude_to_db`.

`feature_extraction_utils.py` holds `BatchFeature` and `FeatureExtractionMixin`.
`BatchFeature` is a `UserDict` that converts values to tensors with `convert_to_tensors`:
it skips non-array-like values and keys in `skip_tensor_conversion`, handles ragged lists for
NumPy, and raises a helpful error if conversion fails. `.to(device)` moves floating tensors and
recurses into lists and tuples.
`FeatureExtractionMixin` saves and loads `preprocessor_config.json`
(`FEATURE_EXTRACTOR_NAME`), with the same shape as image processors: `from_pretrained`,
`get_feature_extractor_dict`, `from_dict`, `to_dict`, `to_json_string`,
`register_for_auto_class`.

`SequenceFeatureExtractor` (`feature_extraction_sequence_utils.py`) adds `feature_size`,
`sampling_rate`, `padding_value`, `padding_side` and `return_attention_mask`.
Its `pad` method accepts a `BatchFeature`, a list of them, or a dict of lists (so it works as a
DataLoader collate function). It:

1. requires the first `model_input_names` key, usually `input_values`;
2. normalizes values to NumPy;
3. resolves `PaddingStrategy`: `LONGEST` (pad to the batch maximum), `MAX_LENGTH` (pad to
   `max_length`), `DO_NOT_PAD`;
4. optionally truncates each sample to `max_length`, honoring `pad_to_multiple_of`;
5. pads each sample on `padding_side` with `padding_value`, and pads `attention_mask` with zeros;
6. returns a `BatchFeature`, converted to `return_tensors` if asked.

`fetch_audio` is the audio analogue of `fetch_images`: strings are loaded with `load_audio`,
valid arrays pass through.

### 11. `vision_utils.py`: precomputed tensors for vision encoders

Vision encoders need data-dependent tensors: cumulative sequence lengths, rotary position ids, window indices, interpolation taps. Computing them inside the model graph breaks `torch.compile` and `torch.export` tracing, because they use `repeat_interleave`, `.tolist()`, `nonzero()` and loops.

`vision_utils.py` provides standalone helpers, each taking `grid_thw` (`(num_images, 3)` with temporal, height and width):

- `get_vision_cu_seqlens`: attention segment boundaries, per frame or merged over time.
- `get_vision_attention_seqlens`: that plus the maximum sequence length.
- `get_vision_position_ids`: 2-axis (h, w) or 3-axis (t, h, w) position ids over m x m merge blocks.
- `get_vision_window_index`: window-attention reorder index and window boundaries.
- `get_vision_interpolation_indices_and_weights`: bilinear or bicubic gather taps and weights that resample a learned position-embedding table.
- `get_vision_bilinear_indices_and_weights`: deprecated legacy layout.
- `get_vision_nearest_position_ids`: bucketized position ids for NaViT-style packers.
- `get_vision_merged_shape`: post-window-merge height and width as Python ints.

Every helper accepts `kwargs`. If the precomputed value is there under the natural key, it is popped and returned. That pop is the contract: the model passes its kwargs dict and receives the cached tensor.

### 12. `chat_template_utils.py`: Jinja rendering

`_compile_jinja_template` builds an `ImmutableSandboxedEnvironment` with `trim_blocks` and `lstrip_blocks`. It requires jinja2 >= 3.1.6, because older versions have sandbox escapes and Hub templates are untrusted code. It adds:

- an `AssistantTracker` Jinja extension that implements `{% generation %}` blocks, recording character spans of assistant text in `generation_indices`;
- a `tojson` filter that does not escape HTML;
- globals `raise_exception`, `strftime_now`, `dict` (a restricted `TemplateDict`) and `namespace` (a `TemplateNamespace` that rejects underscore names).

`render_jinja_template(conversations, tools, documents, chat_template, ...)`:

1. warns if `return_assistant_tokens_mask` is set but the template has no `{% generation %}`;
2. compiles the template (cached by `lru_cache`);
3. converts tools: dicts pass through, functions become JSON schemas with `get_json_schema`;
4. checks documents are dicts;
5. passes tools, documents and kwargs through `_plain_template_data`, which rebuilds them as plain JSON types and replaces rich objects (images, arrays, tensors) with inert placeholders such as `<ndarray>`. This keeps the sandbox safe, and templates only test whether media keys exist;
6. for each conversation, aliases reasoning fields (`reasoning_content`, `thinking`, `reasoning`), handles `continue_final_message` by appending a marker tag to the final text and cutting it off afterwards;
7. renders, or renders with the assistant tracker to also collect generation indices.

`_normalize_chat_messages` converts dataclass and Pydantic messages to dicts and drops `None` values. `is_valid_message` requires `role` and `content`. The `Chat` class wraps a list of messages for pipelines.

`get_json_schema(func)` turns a Python function into a tool schema. It parses the Google-style docstring (`parse_google_format_docstring` with `description_re`, `args_re`, `returns_re`, `args_split_re`), converts type hints (`_parse_type_hint`: basic types, `Enum` to `enum`, `Literal`, `list`, `tuple` to `prefixItems`, `dict` to `additionalProperties`, `Union` to `anyOf` or a type list), and reads `(choices: [...])` at the end of an argument description into an `enum`.

`mark_control_tokens` and `encode_marked_chat` implement `sanitize_control_tokens`: control tokens that come from user input are wrapped in private-use markers, then encoded as plain text, so a user cannot inject template control tokens or multimodal placeholders.

The chat rendering code is shared with tokenizers. `tokenization_utils_base.py` imports `_normalize_chat_messages` and `render_jinja_template` from the same module (§07 Tokenizers).

## Key data structures

| name | file | main fields | meaning |
| --- | --- | --- | --- |
| `ProcessorMixin` | `processing_utils.py` | `tokenizer`, `image_processor`, `video_processor`, `feature_extractor`, `audio_tokenizer`, `chat_template`, `image_token`, `video_token`, `audio_token`, `image_token_id`, `video_token_id`, `audio_token_id`, `valid_processor_kwargs` | Base class that composes sub-processors. |
| `OmniModalProcessorMixin` | `processing_utils.py` | `load_audio_from_video`, `audio_from_video_indices` | Processor variant that can pull the audio track out of a video. |
| `MultiModalData` | `processing_utils.py` | `num_image_tokens`, `num_video_tokens`, `num_audio_tokens`, `num_image_patches` | Token-count summary used by serving code such as vLLM. |
| `ProcessingKwargs` | `processing_utils.py` | `text_kwargs`, `images_kwargs`, `videos_kwargs`, `audio_kwargs`, `return_mm_token_type_ids`, `return_text_replacement_offsets` | Typed base for per-modality kwargs. |
| `TextKwargs`, `ImagesKwargs`, `VideosKwargs`, `AudioKwargs` | `processing_utils.py` | see Knobs | Typed per-modality options. |
| `ImageInput` | `image_utils.py` | PIL / NumPy / tensor, or list of these | Accepted image types. |
| `SizeDict` | `image_utils.py` | `height`, `width`, `longest_edge`, `shortest_edge`, `max_height`, `max_width`, `min_pixels`, `max_pixels` | Hashable canonical size. |
| `ChannelDimension` | `image_utils.py` | `FIRST`, `LAST` | Where the channel axis is. |
| `ImageProcessingMixin` | `image_processing_base.py` | `_auto_class` | Save/load for image processors. |
| `BaseImageProcessor` | `image_processing_utils.py` | `valid_kwargs`, `model_input_names`, `rescale_factor`, `default_to_square` | Preprocessing pipeline. |
| `TorchvisionBackend`, `PilBackend` | `image_processing_backends.py` | backend-specific methods | Real image operations. |
| `BatchFeature` | `feature_extraction_utils.py` | dict data, `tensor_type`, `skip_tensor_conversion` | Dict-like output that converts to tensors. |
| `VideoMetadata` | `video_utils.py` | `total_num_frames`, `fps`, `width`, `height`, `duration`, `video_backend`, `frames_indices` | Video facts and sampling record. |
| `VideoProcessorMixin` | `video_processing_utils.py` | `valid_kwargs = VideosKwargs`, `model_input_names = ["pixel_values_videos"]` | Video preprocessing base. |
| `SequenceFeatureExtractor` | `feature_extraction_sequence_utils.py` | `feature_size`, `sampling_rate`, `padding_value`, `padding_side`, `return_attention_mask` | Audio sequence padding base. |
| `SemanticSegmentationPostProcessorOutput` | `image_processing_outputs.py` | `segmentation`, `segmentation_scores` | Typed output for segmentation post-processing. |

## Pseudocode

Simplified from `ProcessorMixin.__call__` in `processing_utils.py`:

```python
# Simplified
def __call__(self, images=None, text=None, videos=None, audio=None, **kwargs):
    images, text, videos, audio = self.prepare_inputs_layout(images, text, videos, audio, **kwargs)
    self.validate_inputs(images, text, videos, audio, **kwargs)  # placeholder counts

    merged = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)

    processed_images, image_replacements = {}, []
    processed_videos, video_replacements = {}, []
    processed_audio, audio_replacements = {}, []
    if images is not None and hasattr(self, "image_processor"):
        processed_images = self.image_processor(images, **merged["images_kwargs"])
        image_replacements = [self.replace_image_token(processed_images, i) for i in range(len(images))]
    # same pattern for videos and audio

    text_inputs = {}
    if text is not None and hasattr(self, "tokenizer"):
        text, offsets = self.get_text_with_replacements(
            text, image_replacements, video_replacements, audio_replacements
        )
        text_inputs = self.tokenizer(text, **merged["text_kwargs"])
        self._check_special_mm_tokens(text, text_inputs, ["image", "video", "audio"])
        if merged["return_mm_token_type_ids"]:
            text_inputs["mm_token_type_ids"] = self.create_mm_token_type_ids(text_inputs["input_ids"])

    data = {**text_inputs, **processed_images, **processed_videos, **processed_audio}
    return BatchFeature(data, tensor_type=merged["text_kwargs"].get("return_tensors"))
```

Simplified from `ProcessorMixin.get_text_with_replacements`:

```python
# Simplified
def get_text_with_replacements(self, text, images_replacements, videos_replacements, audio_replacements):
    groups = []
    if images_replacements and self.image_token:
        groups.append(f"(?P<image>{self.image_token})")
    if videos_replacements and self.video_token:
        groups.append(f"(?P<video>{self.video_token})")
    if audio_replacements and self.audio_token:
        groups.append(f"(?P<audio>{self.audio_token})")
    pattern = re.compile("|".join(groups))
    iterators = {"image": iter(images_replacements), "video": iter(videos_replacements),
                 "audio": iter(audio_replacements)}

    all_offsets = []
    for i, sample in enumerate(text):
        out, last, offset, offsets = [], 0, 0, []
        for match in pattern.finditer(sample):
            start, end = match.span()
            out.append(sample[last:start])
            replacement = next(iterators[match.lastgroup])
            offsets.append({"type": match.lastgroup, "span": (start, end),
                            "new_span": (start + offset, start + offset + len(replacement)),
                            "text": match.group(), "replacement": replacement})
            out.append(replacement)
            offset += len(replacement) - (end - start)
            last = end
        out.append(sample[last:])
        text[i] = "".join(out)
        all_offsets.append(offsets)
    return text, all_offsets
```

Simplified from the `TorchvisionBackend._preprocess` in `image_processing_backends.py`:

```python
# Simplified
def _preprocess(self, images, do_resize, size, resample, do_center_crop, crop_size,
                do_rescale, rescale_factor, do_normalize, image_mean, image_std,
                do_pad, pad_size, disable_grouping, return_tensors, **kwargs):
    grouped, index = group_images_by_shape(images, disable_grouping=disable_grouping)
    resized = {}
    for shape, batch in grouped.items():
        if do_resize:
            batch = self.resize(batch, size=size, resample=resample)
        resized[shape] = batch
    images = reorder_images(resized, index)

    grouped, index = group_images_by_shape(images, disable_grouping=disable_grouping)
    processed = {}
    for shape, batch in grouped.items():
        if do_center_crop:
            batch = self.center_crop(batch, crop_size)
        batch = self.rescale_and_normalize(batch, do_rescale, rescale_factor,
                                          do_normalize, image_mean, image_std)
        processed[shape] = batch
    images = reorder_images(processed, index)

    if do_pad:
        images = self.pad(images, pad_size=pad_size, disable_grouping=disable_grouping)
    return BatchFeature({"pixel_values": images}, tensor_type=return_tensors)
```

Simplified from `SequenceFeatureExtractor.pad`:

```python
# Simplified
def pad(self, features, padding=True, max_length=None, truncation=False,
        pad_to_multiple_of=None, return_attention_mask=None, return_tensors=None):
    if isinstance(features, (list, tuple)):           # collate: list of dicts -> dict of lists
        features = {key: [example[key] for example in features] for key in features[0]}
    main = self.model_input_names[0]                  # usually "input_values"
    strategy = self._get_padding_strategies(padding, max_length)

    batch = []
    for i in range(len(features[main])):
        item = {key: value[i] for key, value in features.items()}
        item = self._truncate(item, max_length, pad_to_multiple_of, truncation)
        batch.append(item)

    if strategy == PaddingStrategy.LONGEST:
        max_length = max(len(item[main]) for item in batch)
        strategy = PaddingStrategy.MAX_LENGTH

    outputs = {}
    for item in batch:
        item = self._pad(item, max_length, strategy, pad_to_multiple_of, return_attention_mask)
        for key, value in item.items():
            outputs.setdefault(key, []).append(value)
    return BatchFeature(outputs, tensor_type=return_tensors)
```

## Knobs

| name | where read | effect |
| --- | --- | --- |
| `do_resize`, `size`, `resample`, `default_to_square` | `ImagesKwargs`, backend `_preprocess` | Resize and how (`SizeDict` keys: `height`/`width`, `shortest_edge`, `max_height`/`max_width`, `min_pixels`/`max_pixels`). |
| `do_center_crop`, `crop_size` | `ImagesKwargs`, backend `_preprocess` | Center crop (pads when the image is smaller). |
| `do_rescale`, `rescale_factor` | `ImagesKwargs`, backend `_preprocess` | Multiply pixel values (default 1/255). |
| `do_normalize`, `image_mean`, `image_std` | `ImagesKwargs`, backend `_preprocess` | `(x - mean) / std` per channel. |
| `do_convert_rgb` | `process_image`, `_prepare_input_videos` | Convert to RGB (alpha blended on white). |
| `do_pad`, `pad_size` | `ImagesKwargs`, `_preprocess` | Pad a batch to a fixed or maximum size. |
| `input_data_format`, `data_format` | `ImagesKwargs`, transform calls | Channel layout in and out. |
| `device` | `ImagesKwargs`, `process_image`, video prep | Where torchvision tensors live. |
| `disable_grouping` | `group_images_by_shape` | Force one-image groups instead of shape grouping. Default depends on device. |
| `return_tensors` | `TextKwargs`, `_preprocess` | `"pt"` or `"np"` output conversion in `BatchFeature`. |
| `return_mm_token_type_ids` | `ProcessingKwargs`, `__call__` | Adds `mm_token_type_ids` (0 text, 1 image, 2 video, 3 audio). |
| `return_text_replacement_offsets` | `ProcessingKwargs`, `__call__` | Adds per-placeholder character offsets. |
| `sanitize_control_tokens` | `TextKwargs`, `__call__`, `apply_chat_template` | Treat user control tokens as plain text. |
| `padding`, `truncation`, `max_length`, `stride`, `pad_to_multiple_of`, `padding_side` | `TextKwargs`, `SequenceFeatureExtractor.pad` | Standard sequence padding and truncation. |
| `return_attention_mask`, `return_offsets_mapping`, `return_token_type_ids` | `TextKwargs`, feature extractor | Which masks are returned. |
| `load_audio_backend` | `AudioKwargs`, `_resolve_audio_loading_params`, `load_audio` | `auto`, `torchcodec`, `soundfile`, `torchaudio`. |
| `sampling_rate` | `AudioKwargs`, `load_audio`, feature extractors | Target audio rate (default 16000). |
| `do_sample_frames`, `num_frames`, `fps` | `VideosKwargs`, `VideoProcessorMixin.preprocess` | Frame sampling for video. |
| `video_metadata` | `VideosKwargs`, `make_batched_metadata` | Total frames, fps, size and sampled indices. |
| `return_metadata` | `VideosKwargs`, `preprocess`, `ProcessorMixin.__call__` | Keep `video_metadata` in the output. |
| `load_audio_from_video` | `OmniModalProcessingKwargs`, `OmniModalProcessorMixin.__call__` | Decode the audio track of each video (needs torchcodec >= 0.17). |
| `backend`, `use_fast` | `AutoImageProcessor.from_pretrained` (`image_processing_auto.py`) | Choose `"torchvision"` or `"pil"`. `use_fast` is deprecated. |
| `image_processor_filename` | `ImageProcessingMixin.get_image_processor_dict` | Alternative image processor config name (default `preprocessor_config.json`). |
| `subfolder`, `revision`, `cache_dir`, `local_files_only`, `token` | all `from_pretrained` methods | Hub access. |
| `HF_HUB_OFFLINE` (`is_offline_mode`) | `get_*_dict` methods | Forces `local_files_only=True`. |
| `padding_value`, `feature_size`, `sampling_rate` | `SequenceFeatureExtractor.__init__` | Audio padding defaults. |

## How it connects

What this subsystem gets:

- Tokenizers and their `apply_chat_template` machinery from §07 Tokenizers. `chat_template_utils`
  is literally shared with `tokenization_utils_base.py`.
- `BatchFeature`, `PushToHubMixin`, `cached_file`, `resolve_revision` and the logging utils
  from the core utilities.
- `AutoTokenizer`, `AutoImageProcessor`, `AutoVideoProcessor` and `AutoFeatureExtractor`
  from §04 Auto classes.
- `grid_thw` and vision config scalars from model code, in `vision_utils.py`.

What it gives:

- Models: `pixel_values`, `pixel_values_videos`, `input_values`, `input_ids`, `attention_mask`,
  `mm_token_type_ids` and `text_replacement_offsets` through a single `BatchFeature`.
- Generation and pipelines: `apply_chat_template` with `tokenize=True` produces model-ready
  batches (§09 Generation, §14 Pipelines).
- Auto classes: the processor classes they map to (`AutoProcessor` in `processing_auto.py`).
- Serving code such as vLLM: `MultiModalData` token counts and replacement offsets.

## Not confirmed

- Exact tensor names and shapes of every model processor are model-specific. Only the shared
  contract (`pixel_values`, `pixel_values_videos`, `input_values`) is confirmed in the files in scope.
- `pixel_mask` is not emitted by the shared backend `_preprocess`. It depends on model processors
  that call `pad(..., return_mask=True)` or build the mask themselves. I did not audit every model.
- Numerical equivalence between the PIL and torchvision backends is claimed by their shared tests,
  not proven here. I did not run them.
- `INIT_SERVICE_KWARGS` is defined in `image_processing_utils.py`, but I found no use of it outside
  that file at this commit.
- The `MultiModalData` docstring says its API is aimed at vLLM and may change. Its exact consumers
  are outside this clone's scope.
- I did not read every audio signal-processing function in `audio_utils.py`. Their names and
  signatures are confirmed; their internal math is not described above.
