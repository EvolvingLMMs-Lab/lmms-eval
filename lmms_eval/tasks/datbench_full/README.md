# DatBench-Full

[DatBench-Full](https://huggingface.co/datasets/DatologyAI/DatBench-Full/tree/32c676ec51d9ce6c40be6ee012dbd661fb5888cb)
contains 151,750 examples across nine independently runnable test configurations.
Use these tasks to compare checkpoints on specific capabilities, such as counting
objects, locating regions or reading tables. The [DatBench paper](https://arxiv.org/abs/2601.02316)
describes the benchmark design. The smaller curated DatBench release overlaps
with Full, so report the two releases separately.

## Choose a task

Each task loads the Hugging Face configuration named by the last part of its
task ID. For example, `datbench_full_chart` loads `chart`, split `test`.
The shared template pins the dataset revision linked above.

The table counts each test example once using its `eval_mode` value at the
pinned revision. Percentages use the number of examples in each task as
the denominator. The total row uses all 151,750 examples.

| Task | Examples | Direct | Direct share | LLM judge | Judge share |
| --- | ---: | ---: | ---: | ---: | ---: |
| `datbench_full_chart` | 6,018 | 3,747 | 62.26% | 2,271 | 37.74% |
| `datbench_full_counting` | 22,424 | 22,424 | 100.00% | 0 | 0.00% |
| `datbench_full_document` | 13,082 | 13,082 | 100.00% | 0 | 0.00% |
| `datbench_full_general` | 59,610 | 4,554 | 7.64% | 55,056 | 92.36% |
| `datbench_full_grounding` | 26,452 | 26,452 | 100.00% | 0 | 0.00% |
| `datbench_full_math` | 5,818 | 1,970 | 33.86% | 3,848 | 66.14% |
| `datbench_full_scene` | 7,628 | 7,628 | 100.00% | 0 | 0.00% |
| `datbench_full_spatial` | 3,512 | 3,512 | 100.00% | 0 | 0.00% |
| `datbench_full_table` | 7,206 | 5,349 | 74.23% | 1,857 | 25.77% |
| **Total** | **151,750** | **88,718** | **58.46%** | **63,032** | **41.54%** |

For a run without judge credentials, choose counting, document, grounding,
scene or spatial. Chart, general, math and table each contain both scoring
modes. For a full run, the LLM judge column gives the number of examples
that require a verdict. Retries can increase the actual number of API calls.

## Setup

### Use the lmms-eval ANTLR runtime

The [compatibility fork](https://github.com/PieceOfBulka/DatBench/tree/eb75b628da0daaf2b07860dfca65444fbf095847)
adds an opt-in MathVision parser to the [upstream evaluator](https://github.com/datologyai/DatBench/tree/cdb54782d9f40595baffebd9f421f2ca77766234).
The commands below retain lmms-eval's ANTLR 4.13.2 and use
`latex2sympy2-extended`. The fork defaults to the original parser, so set
`DATBENCH_LATEX_PARSER` before importing DatBench in every evaluation process.

```bash
uv venv .venv-datbench --python 3.12
source .venv-datbench/bin/activate
echo latex2sympy2 > "$VIRTUAL_ENV/datbench-excludes.txt"
uv pip install --excludes "$VIRTUAL_ENV/datbench-excludes.txt" -e . \
  'datbench[extended] @ git+https://github.com/PieceOfBulka/DatBench.git@eb75b628da0daaf2b07860dfca65444fbf095847'
export DATBENCH_LATEX_PARSER=extended
python -c "from datbench import DatBenchEvaluator"
python -m nltk.downloader wordnet
```

The exclusion applies only to the original parser dependency, which remains
in DatBench's package metadata. Dependency checkers may flag it as missing.
Run the activated environment's Python directly. WordNet is needed for
METEOR on full-page OCR examples in the document task.

Record the parser and version with math results. For example, the extended
parser accepts a bare `50%` as one half, while the original 1.9.1 parser
expects an escaped percent sign. Use the original scorer when reproducing
the original MathVision protocol.

<details>
<summary>Alternative setup with the original upstream scorer</summary>

Start in a fresh shell with `DATBENCH_LATEX_PARSER` unset.

Use a dedicated environment from the repository root. The official scorer's
`latex2sympy2` and the default lmms-eval math dependencies pin different ANTLR
runtimes. The override below selects the 4.9.3 parser supported by
`latex2sympy2_extended` and compatible with the scorer's generated grammar.
Run the environment's Python directly so a project sync does not replace it.

```bash
uv venv .venv-datbench-original --python 3.12
source .venv-datbench-original/bin/activate
echo 'antlr4-python3-runtime==4.9.3' > "$VIRTUAL_ENV/antlr.txt"
uv pip install --overrides "$VIRTUAL_ENV/antlr.txt" -e . \
  'latex2sympy2==1.9.1' \
  'datbench @ git+https://github.com/datologyai/DatBench.git@cdb54782d9f40595baffebd9f421f2ca77766234'
python -m nltk.downloader wordnet
```

The scorer can print a version warning about the grammar generated with
ANTLR 4.7.2. The runtime override is local to this environment. To check
the installation, run `python -c "from datbench import DatBenchEvaluator"`.

</details>

## Run

From the repository root, activate the environment above and choose a
supported vision-language model. This example uses a CUDA device and
limits generation to 32 tokens for a quick check. Hugging Face may download
the entire configuration even when inference is limited to two examples.

```bash
python -m lmms_eval --model huggingface \
  --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct \
  --tasks datbench_full_counting --batch_size 1 --limit 2 \
  --gen_kwargs max_new_tokens=32 --log_samples --output_path ./results/datbench-smoke
```

For a full evaluation, omit the limit and the smoke-test token override.
For example, run two tasks with a local model on a CUDA machine.

```bash
python -m lmms_eval --model huggingface \
  --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct \
  --tasks datbench_full_counting,datbench_full_spatial \
  --batch_size 1 --output_path ./results/datbench-full
```

### Configure the judge

For rows marked `eval_mode: judge`, set `JUDGE_MODEL_NAME` and
`OPENAI_API_KEY` before running. Set `OPENAI_API_URL` to the API root
for a custom OpenAI-compatible judge. The judge receives the rubric,
question, references, extracted model answer and sample context as text.
Report the judge model alongside results. Failed calls and unreadable
verdicts raise errors.

The default endpoint is OpenAI. For a compatible service, set the API root
including its version path, for example `https://<host>/v1`. Supply the key
through your environment. Check where requests will be sent before starting
a run. The adapter sends no images to the judge. Judge calls may incur costs.

```bash
# Set OPENAI_API_KEY securely before running this example.
export JUDGE_MODEL_NAME='<judge-model-id>'
python -m lmms_eval --model huggingface \
  --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct \
  --tasks datbench_full_chart --batch_size 1 \
  --output_path ./results/datbench-chart
```

## How scoring works

Each example uses one image and the exact concatenation of the prompt
prefix, question and suffix. Generation defaults to greedy decoding with
a 4,096-token budget. After removing think blocks, the adapter passes the
first response to the [official evaluator](https://github.com/datologyai/DatBench/blob/cdb54782d9f40595baffebd9f421f2ca77766234/AGENTS.md)
with strict judge validation. Each task reports `accuracy` as the mean of
the per-example scores, including fractional credit.

| Row type | How the score is obtained |
| --- | --- |
| Direct | The source-specific scorer parses the prediction. For example, CountBench uses numeric matching and DocVQA can award partial credit for a close transcription. |
| Judge | The evaluator builds a request from the row's rubric. The adapter extracts the final answer and requests a Boolean verdict. The judge configuration requests temperature 0, top-p 1 and at most 256 output tokens. |

A score of `0.75` can therefore reflect partial credit. Each example has
equal weight within its task. The nine tasks produce separate scores.
A simple average of those scores would give each capability equal weight,
while pooling all rows would give larger configurations more influence.

## Comparing checkpoints

DatBench-Full can help track which visual capabilities improve during
pretraining and across training stages. Compare the same examples at each
checkpoint and keep image preprocessing, prompts, generation settings and
judge configuration fixed. Report the dataset revision, sample count and
score for each task.

The default protocol uses one image and one prompt per example. It does
not add few-shot demonstrations, run a text-only control or rotate answer
choices, even when a row is marked `is_circular`.

## Check the adapter

With pytest installed in the same environment, run the focused tests below.
They exercise prompt fidelity, direct scoring, fractional credit, judge request
construction and invalid verdicts. The judge is mocked. Check the test summary
for skips if the optional scorer is missing.

```bash
python -m lmms_eval tasks list | grep datbench_full
python -m pytest -q test/tasks/test_datbench_full.py
```
