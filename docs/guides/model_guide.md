# New Model Guide

To evaluate a model with `lmms_eval`, you implement a wrapper class that subclasses `lmms_eval.api.model.lmms`. This guide walks through the full process.

To run an existing agent from Python or score its saved answers, see
[Evaluate an external reasoning workflow](../advanced/external_usage.md#evaluate-an-external-reasoning-workflow).

## Architecture Overview

```
    ╭──────────────╮                              ╭─────────────╮
    │  Model Dev   │                              │  Task Dev   │
    ╰──────┬───────╯                              ╰──────┬──────╯
           │                                             │
           ▼                                             ▼
 ┌─────────────────────┐                    ┌─────────────────────┐
 │                     │                    │                     │
 │  Implement lmms     │                    │  Create task YAML   │
 │  wrapper            │                    │  + utils.py         │
 │                     │                    │                     │
 │  Core methods:      │                    │  Preferred:         │
 │  · generate_until   │                    │  · doc_to_messages  │
 │  · loglikelihood    │                    │                     │
 │                     │                    │  Legacy:            │
 │  Register           │                    │  · doc_to_visual    │
 │  ModelManifest in   │                    │  · doc_to_text      │
 │  ModelRegistryV2    │                    │                     │
 └─────────┬───────────┘                    └──────────┬──────────┘
           │                                           │
           │           ╭ ─ ─ ─ ─ ─ ─ ─ ╮              │
           ╰──────────▶   Evaluator     ◀──────────────╯
                       │   contract     │
                        ╰ ─ ─ ─ ┬ ─ ─ ─╯
                                │
                                ▼
                  ┌───────────────────────┐
                  │                       │
                  │  Unified Instance     │
                  │  requests             │
                  │                       │
                  │  Model inference      │
                  │                       │
                  │  process_results      │
                  │                       │
                  │  metrics aggregation  │
                  │                       │
                  └───────────────────────┘
```

**Model Dev** implements the left side; **Task Dev** implements the right side. The evaluator runtime wires them together - your model never needs to know which task is calling it, and vice versa.

## Model Types

| Type | Location | Input method | Recommendation |
|------|----------|-------------|----------------|
| **Chat** | `models/chat/` | `doc_to_messages` - structured messages with roles and content types | **Use this** |
| **Simple** (legacy) | `models/simple/` | `doc_to_visual` + `doc_to_text` - plain text with `<image>` placeholders | Legacy only |

## Setup

```sh
git clone https://github.com/<YOUR-USERNAME>/lmms-eval.git
cd lmms-eval
git checkout -b <model-type>
pip install -e .

# Create your model file
touch lmms_eval/models/chat/<my_model>.py     # recommended
touch lmms_eval/models/simple/<my_model>.py   # legacy
```

Reference implementations: `lmms_eval/models/chat/qwen2_5_vl.py` (chat) and `lmms_eval/models/simple/instructblip.py` (simple).

## Core Methods

All models must subclass `lmms_eval.api.model.lmms` and implement `generate_until`, `loglikelihood`, and `generate_until_multi_round`. Unsupported request types can raise `NotImplementedError`. Each method receives a list of `Instance` objects (defined in [`lmms_eval.api.instance`](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/api/instance.py)) whose `.args` carry the request payload.

### `generate_until`

Open-ended generation. The model produces text given an input prompt + media.

**`Instance.args` for chat models** (6 elements):

| Element | Type | Description |
|---------|------|-------------|
| `contexts` | `str` | Formatted task context |
| `doc_to_messages` | `Callable` | Function that converts a doc into a list of message dictionaries |
| `gen_kwargs` | `dict` | Generation config: `max_new_tokens`, `temperature`, `until`, etc. |
| `doc_id` | `int` | Index into the dataset split |
| `task` | `str` | Task name (used to look up the dataset via `self.task_dict`) |
| `split` | `str` | Dataset split name |

**`Instance.args` for simple models** (6 elements):

| Element | Type | Description |
|---------|------|-------------|
| `contexts` | `str` | Formatted question text (may contain `<image>` tokens) |
| `gen_kwargs` | `dict` | Generation config |
| `doc_to_visual` | `Callable` | Function that returns a list of media (PIL images, video paths, etc.) |
| `doc_id` | `int` | Index into the dataset split |
| `task` | `str` | Task name |
| `split` | `str` | Dataset split name |

Returns `list[str]` - one generated string per request.

Chat wrappers using `ChatMixin` normally infer one request at a time, even
when `--batch_size` is greater than one. A wrapper can opt into native
text-output batching by implementing
`_infer_batch(self, conversations: list[ChatMessages], gen_kwargs: dict) -> list[str]`.
The mixin passes one chunk of individually constructed conversations with
shared generation settings and requires one string per request, in the same
order. It validates the whole result before writing any cache entries. A
generation exception applies to the entire chunk: the mixin returns empty
strings unless `raise_on_error` is set, in which case it propagates the error.
Malformed result shape or types always raise. The hook is synchronous and
does not retry failed members individually. `qwen2_5_omni_chat` uses this
hook for text output; it does not enable audio generation.

### `loglikelihood`

Scoring for multiple-choice tasks. The model computes the log-probability of a target continuation given a context.

**`Instance.args`** (6 elements):

| Element | Type | Description |
|---------|------|-------------|
| `contexts` | `str` | Formatted question text |
| `doc_to_target` | `str` or `Callable` | Choice continuation, or function that extracts it from the doc |
| `doc_to_visual` | `Callable` | Function that returns media |
| `doc_id` | `int` | Index into the dataset split |
| `task` | `str` | Task name |
| `split` | `str` | Dataset split name |

Returns `list[tuple[float, bool]]` - `(log_prob, is_greedy)` per request, where `is_greedy` is `True` if the target would be produced by greedy decoding.

The Qwen3-VL backend, including its chat adapter, supports text-only likelihood
tasks such as `mmlu`. It returns summed negative log-likelihood for each choice,
matching the current multiple-choice scorer's `argmin` convention. It scores
continuation tokens without adding an assistant end-of-turn token. Chat
likelihood requests reuse the standard six-element layout and the full
few-shot context; generation requests retain the messages layout. Image/video
likelihood and likelihood tasks with custom `doc_to_messages` are not supported.

For example, run a small five-shot MMLU smoke test with:

```bash
uv run python -m lmms_eval eval \
    --model qwen3_vl \
    --model_args pretrained=Qwen/Qwen3-VL-2B-Instruct,attn_implementation=eager,device_map=auto \
    --tasks mmlu_abstract_algebra --num_fewshot 5 --limit 2 \
    --batch_size 1 --log_samples --output_path ./mmlu-smoke
```

Generation settings such as `max_new_tokens` do not affect likelihood scoring.

## Registration

Register your model so `lmms_eval` can find it via `--model <name>`.

```python
from lmms_eval.api.registry import register_model

@register_model("my_model")
class MyModel(lmms):
    is_simple = False  # chat model (recommended)
    # is_simple = True  # simple model (legacy, default)
```

For a built-in model, add one bootstrap declaration in `lmms_eval/models/__init__.py`:

```python
_BUILTIN_CHAT_TEMPLATE_MODELS = {
    # ...
    "my_model": "MyModel",
}
```

Use `_BUILTIN_SIMPLE_MODELS` for a simple model. The registry converts these private declarations into `ModelManifest` objects at startup. `AVAILABLE_SIMPLE_MODELS`, `AVAILABLE_CHAT_TEMPLATE_MODELS`, `MODEL_ALIASES`, and `AVAILABLE_MODELS` are read-only compatibility views. Do not mutate them.

External packages register through the `lmms_eval.models` entry-point group. An entry point can expose one `ModelManifest`, an iterable of manifests, or a function that returns either form:

```toml
[project.entry-points."lmms_eval.models"]
my_model = "my_plugin.models:model_manifest"
```

```python
# my_plugin/models.py
from lmms_eval.models.registry_v2 import ModelManifest


def model_manifest():
    return ModelManifest(
        model_id="my_model",
        chat_class_path="my_plugin.models.MyModel",
    )
```

Install the plugin before starting `lmms-eval`. Registration is a startup-only operation. Restart the process after changing installed plugins. `LMMS_EVAL_PLUGINS` remains available for older packages, but new packages should use entry points.

## Complete Example (Chat Model)

This example assumes a decoder-only model whose `generate()` output starts with the input tokens. For encoder-decoder models that return only the generated sequence, decode `outputs[0]` without slicing.

```python
from lmms_eval.api.registry import register_model
from lmms_eval.api.model import lmms
from lmms_eval.api.instance import Instance
from lmms_eval.protocol import ChatMessages
import torch


@register_model("my_image_model")
class MyImageModel(lmms):
    is_simple = False

    def __init__(self, pretrained: str, device: str = "cuda", **kwargs):
        super().__init__()
        self.device = device
        self.model = load_your_model(pretrained)
        self.processor = load_your_processor(pretrained)

    def generate_until(self, requests: list[Instance]) -> list[str]:
        results = []
        for request in requests:
            _, doc_to_messages, gen_kwargs, doc_id, task, split = request.args

            # Build structured messages from the doc
            doc = self.task_dict[task][split][doc_id]
            raw_messages = doc_to_messages(doc)
            messages = ChatMessages(messages=raw_messages)

            # Extract media and format prompt
            images, videos, audios = messages.extract_media()
            hf_messages = messages.to_hf_messages()
            text = self.processor.apply_chat_template(
                hf_messages, tokenize=False, add_generation_prompt=True
            )

            # Run inference
            inputs = self.processor(
                text=text, images=images, return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=gen_kwargs.get("max_new_tokens", 128),
                    temperature=gen_kwargs.get("temperature", 0.0),
                    do_sample=gen_kwargs.get("do_sample", False),
                )

            response = self.processor.decode(
                outputs[0][len(inputs.input_ids[0]) :], skip_special_tokens=True
            )
            results.append(response)
        return results

    def loglikelihood(
        self, requests: list[Instance]
    ) -> list[tuple[float, bool]]:
        results = []
        for request in requests:
            contexts, doc_to_target, doc_to_visual, doc_id, task, split = (
                request.args
            )
            # Compute log-probability of the target continuation
            # given the context + visual inputs.
            # ...
        return results

    def generate_until_multi_round(self, requests: list[Instance]) -> list[str]:
        raise NotImplementedError
```

For video and audio models the pattern is identical - the only difference is which media you extract from `messages.extract_media()`. See `lmms_eval/models/chat/qwen2_5_vl.py` for a production-quality reference.

## Key Notes

- Implement both `generate_until` and `loglikelihood` if your model supports generation and multiple-choice tasks
- Handle different modalities (image, video, audio) via the `ChatMessages` protocol
- Follow existing implementations in `lmms_eval/models/chat/` for patterns around batching, device management, and error handling

## LensVLM

Use `--model lensvlm` for document QA with [apple/LensVLM-9B](https://huggingface.co/apple/LensVLM-9B).
The adapter takes one user question and one or more PIL page images in reading
order. It shows the model thumbnails first. Each valid `read_page` request adds
the selected original image to the conversation. Only the final answer goes
to the task scorer. This implements the [native document image expansion
setting](https://arxiv.org/html/2605.07019v4#A10.SS1) with Transformers.

From the lmms-eval checkout, make the official LensVLM prompt module available
on `PYTHONPATH`. The pinned checkout supplies the image zoom system prompt and
question formatting. The adapter uses the Transformers and PyTorch versions in
the lmms-eval lockfile and does not require vLLM.

```bash
uv sync --frozen
git clone https://github.com/apple-aiml-research/ml-lensvlm ../ml-lensvlm
git -C ../ml-lensvlm checkout --detach 10709a7e2a80bdf971628359d47e4bd35fce3d95
PYTHONPATH="$PWD/../ml-lensvlm" uv run --frozen python -m lmms_eval eval \
    --model lensvlm --model_args pretrained=apple/LensVLM-9B,compression=10,max_turns=6 \
    --tasks multidocvqa_val --batch_size 1 --limit 1 \
    --gen_kwargs max_new_tokens=2048 --log_samples --output_path ./lensvlm-eval
```

- `compression=10` divides each page's pixel count by about ten while keeping
  its aspect ratio. The image processor caps each image at `max_pixels=4194304`.
- `max_turns` counts model calls including the final answer. Set
  `max_new_tokens` **per turn** because the task's 32-token default can cut
  off reasoning or a tool call. Invalid page calls and exhausted turn budgets
  yield an empty prediction. Inference errors propagate.
- Use `--verbosity DEBUG` to inspect page selections. Logged token counts sum
  the input and output lengths over all calls, including repeated context.
- This adapter supports `generate_until` with batch size one. Text rendering,
  OCR expansion and task-level multi-round conversations are outside its scope.

Review the separate [source code license](https://github.com/apple-aiml-research/ml-lensvlm/blob/10709a7e2a80bdf971628359d47e4bd35fce3d95/LICENSE)
and [model license](https://huggingface.co/apple/LensVLM-9B/blob/main/LICENSE) before use.
