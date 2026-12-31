# User Guide
This document details the interface exposed by `lmms_eval` and provides details on what flags are available to users.

## Command-line Interface

Running the library can be done via the `lmms_eval` entrypoint at the command line.

This mode supports a number of command-line arguments, the details of which can also be seen via running with `-h` or `--help`:

- `--model` : Selects which model type or provider is evaluated. Must be a string corresponding to the name of the model type/provider being used. See [the main README](https://github.com/EvolvingLMMs-Lab/lmms-eval#supported-models) for a full list of enabled model names and supported libraries or APIs.

* `--model_args` : Controls parameters passed to the model constructor. Accepts a string containing comma-separated keyword arguments to the model class of the format `"arg1=val1,arg2=val2,..."`, such as, for example `--model_args pretrained=liuhaotian/llava-v1.5-7b,batch_size=1`. For a full list of what keyword arguments, see the initialization of the corresponding model class in `lmms_eval/models/`.

* `--tasks` : Determines which tasks or task groups are evaluated. Accepts a comma-separated list of task names or task group names. Must be solely comprised of valid tasks/groups. You can use `--tasks list` to see all the available tasks. If you add your own tasks but not shown on the list, you can try to set `--verbosity=DEBUG` to view the error message. You can also use `--tasks list_with_num` to check every tasks and the number of question each task contains. However, `list_with_num` will download all the available datasets and may require lots of memory and time.

- `--num_fewshot` : Sets the number of few-shot examples to place in context. Must be an integer.

- `--gen_kwargs` : takes an arg string in same format as `--model_args` and creates a dictionary of keyword arguments. These will be passed to the models for all called `generate_until` (free-form or greedy generation task) tasks, to set options such as the sampling temperature or `top_p` / `top_k`. For a list of what args are supported for each model type, reference the respective library's documentation (for example, the documentation for `transformers.AutoModelForCausalLM.generate()`.) These kwargs will be applied to all `generate_until` tasks called. A task's YAML can set its own defaults with a `generation_kwargs` key; `--gen_kwargs` overrides the same keys for every task. `batch_size` has no task-level equivalent and stays global to the run.

- `--batch_size` : Sets the batch size used for evaluation. Must be a positive integer (e.g., `--batch_size 8`). Start with a smaller value and increase until you hit OOM, then back off. **Note:** The `"auto"` option (automatic batch size detection) is not currently implemented for most models in lmms-eval and will result in an error.

- `--max_batch_size` : Reserved for future use with automatic batch size detection.

- `--device` : Sets which device to place the model onto. Must be a string, for example, `"cuda", "cuda:0", "cpu", "mps"`. Defaults to "cuda", and can be ignored if running multi-GPU or running a non-local model type.

- `--output_path` : A string of the form `dir/file.jsonl` or `dir/`. Provides a path where high-level results will be saved, either into the file named or into the directory named. If `--log_samples` is passed as well, then per-document outputs and metrics will be saved into the directory as well.

- `--log_samples` : If this flag is passed, then the model's outputs, and the text fed into the model, will be saved at per-document granularity. Must be used with `--output_path`.

- `--limit` : Cap the number of documents per task for debugging. A fraction strictly between 0 and 1 is multiplied by the task's document count and rounded up. For example, `--limit 0.1` selects up to 11 documents from a task with 101 documents. Use `--limit 1` for one document and omit the flag for the full task.
- `--offset` : Skip this many documents per task before splitting the work across ranks. For example, `--offset 20 --limit 5` evaluates documents at zero-based positions 20 through 24. The offset defaults to 0.

- `--process-docs-parallel` : Number of worker threads used for per-document `process_results` scoring. Defaults to `4`; set it to `1` to restore serial postprocessing. Results and sample logs are committed in original document order even when scoring finishes out of order.

- `--use_cache` : Accepts either a cache root directory or a SQLite `.db` file path. When you pass a directory, or an explicit root `<dir>/cache.db`, lmms-eval stores the shared cache at `<dir>/cache.db` and writes each evaluation run into `<dir>/runs/<run_id>/...` before merging back into the root DB. This isolates concurrent writers automatically while keeping a single shared cache for reuse across runs. Other `.db` filenames keep the legacy single-target behavior.

- `--cache_requests` : Can be "true", "refresh", or "delete". "true" means that the cache should be used. "refresh" means that you wish to regenerate the cache, which you should run if you change your dataset configuration for a given task. "delete" will delete the cache. Cached files are stored under lmms_eval/cache/.cache unless you specify a different path via the environment variable: `LM_HARNESS_CACHE_PATH`. e.g. `LM_HARNESS_CACHE_PATH=~/Documents/cache_for_lm_harness`.

- `--check_integrity` : If this flag is used, the library tests for each task selected are run to confirm task integrity.

- `--write_out` : Used for diagnostic purposes to observe the format of task documents passed to a model. If this flag is used, then prints the prompt and gold target string for the first document of each task.

- `--show_config` : If used, prints the full `lmms_eval.api.task.TaskConfig` contents (non-default settings the task YAML file) for each task which was run, at the completion of an evaluation. Useful for when one is modifying a task's configuration YAML locally to transmit the exact configurations used for debugging or for reproducibility purposes.

- `--include_path` : Accepts a path to a folder. If passed, then all YAML files containing `lm-eval` compatible task configurations will be added to the task registry as available tasks. Used for when one is writing config files for their own task in a folder other than `lmms_eval/tasks/`.

- `--system_instruction`: Specifies a system instruction string to prepend to the prompt.

- `--apply_chat_template` and `--fewshot_as_multiturn`: Not supported. These flags come from lm-evaluation-harness, but lmms-eval models format their own prompts: chat models build messages from the task's `doc_to_messages` and apply their processor's chat template, and simple models use their own conversation templates. Setting either flag stops the run with an error before the model loads.

- `--predict_only`: Generates the model outputs without computing metrics. Use with `--log_samples` to retrieve decoded results.

* `--seed`: Set the seeds for Python's `random`, NumPy, PyTorch, and few-shot sampling, in that order. The default is `0,1234,1234,1234`.
  * Use `--seed 42` to set all four seeds to 42.
  * Use `--seed 0,1234,1234,52` to change only the few-shot sampling seed. The older three-value form leaves this seed at 1234 and logs a warning.
  * Use `None` to skip setting a seed. For example, `--seed 0,None,8,52` leaves the NumPy seed unset.

* `--fail_on_error`, `--no-fail_on_error`: A failed evaluation makes the command exit with status 1, after the other evaluations of a `--config` file have run. This is the default. `--no-fail_on_error` exits with status 0 instead, except when model requests failed on every retry, when the files for `--output_path` could not be written, or when the run has several processes.

* `--wandb_args`:  Tracks logging to Weights and Biases for evaluation runs and includes args passed to `wandb.init`, such as `project` and `job_type`. Full list [here](https://docs.wandb.ai/ref/python/init). e.g., ```--wandb_args project=test-project,name=test-run```

* `--swanlab_args`:  Tracks logging to [SwanLab](https://swanlab.cn) for evaluation runs (a Weights and Biases alternative) and includes args passed to `swanlab.init`, such as `project`, `exp_name`, and `mode`. Requires `pip install swanlab`; authenticate via the `SWANLAB_API_KEY` env var (and optional `SWANLAB_HOST` for a self-hosted instance). e.g., ```--swanlab_args project=lmms-eval,exp_name=test-run```

## Command Examples

### Basic Evaluation
```bash
# Evaluate LLaVA on MME benchmark
python -m lmms_eval --model llava --model_args pretrained=liuhaotian/llava-v1.5-7b --tasks mme --batch_size 1 --output_path ./results

# Evaluate on multiple tasks
python -m lmms_eval --model llava --model_args pretrained=liuhaotian/llava-v1.5-7b --tasks mme,mmbench_en --batch_size 1 --output_path ./results
```

### Using API Models
```bash
# GPT-4V evaluation
python -m lmms_eval --model gpt4v --model_args model_version=gpt-4-vision-preview --tasks mathvista --output_path ./results

# Claude evaluation
python -m lmms_eval --model claude --model_args model_version=claude-3-opus-20240229 --tasks llava_in_the_wild --output_path ./results
```

### Advanced Options
```bash
# Enable logging and caching
python -m lmms_eval --model llava --model_args pretrained=liuhaotian/llava-v1.5-7b --tasks mme --log_samples --use_cache ./cache/sqlite_cache.db --output_path ./results

# Few-shot evaluation
python -m lmms_eval --model qwen_vl --model_args pretrained=Qwen/Qwen-VL-Chat --tasks vqav2 --num_fewshot 5 --output_path ./results
```

* `--hf_hub_log_args` : Logs evaluation results to Hugging Face Hub. Accepts a string with the arguments separated by commas. Available arguments:
    * `hub_results_org` - organization name on Hugging Face Hub, e.g., `EleutherAI`. If not provided, the results will be pushed to the owner of the Hugging Face token,
    * `hub_repo_name` - repository name on Hugging Face Hub (deprecated, `details_repo_name` and `results_repo_name` should be used instead), e.g., `lm-eval-results`,
    * `details_repo_name` - repository name on Hugging Face Hub to store details, e.g., `lm-eval-results`,
    * `results_repo_name` - repository name on Hugging Face Hub to store results, e.g., `lm-eval-results`,
    * `push_results_to_hub` - whether to push results to Hugging Face Hub, can be `True` or `False`,
    * `push_samples_to_hub` - whether to push samples results to Hugging Face Hub, can be `True` or `False`. Requires `--log_samples` to be set,
    * `public_repo` - whether the repository is public, can be `True` or `False`,
    * `leaderboard_url` - URL to the leaderboard, e.g., `https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard`.
    * `point_of_contact` - Point of contact for the results dataset, e.g., `yourname@example.com`.
    * `gated` - whether to gate the details dataset, can be `True` or `False`.

## External Library Usage

Import the evaluation functions from `lmms_eval.evaluator`. For most scripts,
use `simple_evaluate()`: it loads a registered model, resolves task names, and
makes the datasets available to the model. Here is the Python equivalent of
the [quickstart](quickstart.md) smoke test:

```python
from lmms_eval.evaluator import simple_evaluate

results = simple_evaluate(
    model="qwen2_5_vl",
    model_args="pretrained=Qwen/Qwen2.5-VL-3B-Instruct",
    tasks=["mme"],
    batch_size=1,
    limit=8,
)
```

In a training loop, you can pass an existing [model wrapper](../guides/model_guide.md)
(an instance of `lmms_eval.api.model.lmms`) as `model` instead of a registered
name. Omit `model_args` in that case: the evaluator uses your instance directly.
To load additional task YAML files, import `TaskManager` from `lmms_eval.tasks`
and pass `task_manager=TaskManager(include_path="/path/to/tasks")`.

Use the lower-level `evaluate()` if you need to prepare the tasks yourself.
For a single task like MME, select the task type that matches the wrapper and
register its dataset so the model can look up examples by document ID:

```python
from lmms_eval.api.model import lmms
from lmms_eval.evaluator import evaluate
from lmms_eval.tasks import get_task_dict


def evaluate_mme(model: lmms):
    task_type = "simple" if model.is_simple else "chat"
    tasks = get_task_dict(["mme"], task_type=task_type)
    model.task_dict["mme"] = tasks["mme"].dataset
    return evaluate(lm=model, task_dict=tasks, limit=8)
```

For task groups, prefer `simple_evaluate()`, which sets up the dataset for each
subtask. See [evaluator.py](../../lmms_eval/evaluator.py) for the full argument lists.

## Usage with SRT API

> install sglang

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang;
pip install -e "python[srt]"
python3 -m pip install flashinfer -i https://flashinfer.ai/whl/cu121/torch2.3/
```

> run sglang backend service with the following command

```bash

CKPT_PATH=$1
TASK=$2
MODALITY=$3
TP_SIZE=$4
echo $TASK
TASK_SUFFIX="${TASK//,/_}"
echo $TASK_SUFFIX

python3 -m lmms_eval \
    --model srt_api \
    --model_args modality=$MODALITY,model_version=$CKPT_PATH,tp=$TP_SIZE,host=127.0.0.1,port=30000,timeout=600 \
    --tasks $TASK \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix $TASK_SUFFIX \
    --output_path ./logs/

```

You may need to install some dependencies for the above command to work (if you encounter some errors).

```bash
pip install httpx==0.23.3
pip install protobuf==3.20
pip install flashinfer -i https://flashinfer.ai/whl/cu121/torch2.3/
```



## Log Samples Output Format (`--log_samples`)

When you pass `--log_samples`, the evaluator writes one JSONL file per task to the output directory. The filename follows the pattern:

```
{datetime}_samples_{task_name}.jsonl
```

Each line is a JSON object representing one evaluated sample. Below is the full field reference.

### Field Reference

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | `int` | Index of the document within the dataset split. |
| `input` | `str` | The prompt / context string that was fed to the model (extracted from the first element of the request arguments). |
| `target` | `str` | The ground-truth answer produced by `doc_to_target()`. |
| `resps` | `list` (optional) | Raw generations before filtering or reasoning tag stripping. For a single request, this is the list of generations for that request (including repeats). Omitted when it duplicates the filtered output. |
| `filtered_resps` | `str` or `list` | Logged result after filtering and reasoning tag stripping. A single text answer is a string; multiple requests give a list of results in request order. |
| `doc_hash` | `str` | A SHA-256 hash of the full document JSON, useful for deduplication and cross-run alignment. |
| `<metric>` | `float\|int` | Per-sample metric scores returned by `process_results()`. The exact keys depend on the task (e.g., `exact_match`, `acc`, `f1`, task-specific metrics). |

### Example JSONL Record

```json
{
  "doc_id": 0,
  "input": "What is shown in this image?\nAnswer with a single word.",
  "target": "cat",
  "resps": ["<think>\nThe image shows a small furry animal...\n</think>\ncat"],
  "filtered_resps": "cat",
  "doc_hash": "a1b2c3d4e5...",
  "exact_match": 1.0
}
```

For this record, `row["filtered_resps"]` gives the full answer `"cat"`; `row["filtered_resps"][0]` would give only `"c"`. The scorer received `["cat"]`.

### How `resps` vs `filtered_resps` Work

The evaluation pipeline produces these two fields through the following stages:

```
Model.generate_until()
    |
    v
raw output (e.g., "<think>...reasoning...</think>\ncat")  ->  resps
    |
    v
Filter pipeline (regex, first-line, etc.)
    |
    v
Reasoning tag stripping (if --reasoning_tags enabled)
    |
    v
process_results(doc, list_of_per_request_results)  ->  metric scores
```

- **`resps`** is useful for debugging and analyzing model reasoning behavior.
- **`filtered_resps`** is not a drop-in argument to `process_results()`. The JSONL writer removes the outer request list for a single request and writes values such as numbers and booleans as strings. For example, `[(10.0, True), (2.0, False)]` is logged as `[["10.0", "True"], ["2.0", "False"]]`. To rescore, reconstruct the list of per-request results with the types the task expects.
- When reasoning tag stripping is disabled or no tags are present, `resps` is omitted from the JSONL if it would be identical to `filtered_resps`.

### Reasoning Tag Stripping (`--reasoning_tags`)

By default, `<think>...</think>` blocks are stripped from model output before scoring. This ensures reasoning models (Qwen3-VL, DeepSeek-R1, QwQ, etc.) are scored on clean output.

```bash
# Default: stripping enabled with <think>...</think>
python -m lmms_eval --model qwen3_vl --tasks mme --log_samples --output_path ./logs/mme --limit 1

# Disable stripping
python -m lmms_eval --model qwen3_vl --tasks mme --reasoning_tags none

# Custom tag pairs (JSON format)
python -m lmms_eval --model qwen3_vl --tasks mme \
    --reasoning_tags '[["<think>", "</think>"], ["<reasoning>", "</reasoning>"]]'
```

Per-task override is also supported via the `reasoning_tags` field in the task YAML:

```yaml
# In your task YAML
reasoning_tags: [["<think>", "</think>"], ["<reasoning>", "</reasoning>"]]
```

Task-level config takes priority over the CLI flag.

## Regression Test

Now after each PR, we need to run the regression test to make sure the performance of the model is not degraded.

```bash
python3 tools/regression.py
```

Scores and branch differences are displayed in percentage points. The following
is an illustrative report, not an evaluation result. A standard error is shown
only when available; unavailable scores or comparisons are reported as `N/A`.

```text
|task|llava-onevision-qwen2-0.5b-ov|
|--|--|
|ai2d (main)|50.00 ± 10.00|
|ai2d (feature)|55.00 ± 9.00|
|ai2d (diff)|**+5.00**|
|videomme (main)|25.00|
|videomme (feature)|30.00|
|videomme (diff)|**+5.00**|
|ocrbench (main)|N/A|
```
