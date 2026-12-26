# MEGA-Bench: Scaling Multimodal Evaluation to over 500 Real-World Tasks [ICLR 2025]

![image](https://github.com/user-attachments/assets/5fd44fa9-0ec2-4298-ad0c-e883cb1edf7f)

MEGA-Bench contains 505 multimodal tasks with diverse data sources, input/output formats, and skill requirements. The taxonomy tree is derived from the application dimension, which guides and calibrates the annotation process. The benchmark is equiped with a suite of 45 evaluation metrics to handle various output formats beyond multiple-choice questions.

Following this doc, the evaluation result contains the final scores and multi-dimensional breakdown, which has a consistent format as [MEGA-Bench Leaderboard](https://huggingface.co/spaces/TIGER-Lab/MEGA-Bench). Below is an example from evaluating `llava-ov-7b` on the core set.

```json
{
    "model_summary": {
        "core": {
            "num_eval_tasks": 440,
            "num_eval_samples": 6531,
            "macro_mean_score": 0.21890499112354772
        },
        "open": ...,
        "overall_score": 0.21890499112354772
    },
    "keyword_stats": {
        "skills": {
            "Object Recognition and Classification": {
                "count": 272,
                "num_samples": 4193,
                "tasks": [],
                "average_score": 0.237467941941504
            },
            "Domain-Specific Knowledge and Skills": {
                "count": 66,
                "num_samples": 1153,
                "tasks": [],
                "average_score": 0.2134904060117354
            },
            "Mathematical and Logical Reasoning": {
                "count": 103,
                "num_samples": 1762,
                "tasks": [],
                "average_score": 0.19061988965845886
            },
            "Spatial and Temporal Reasoning": {
                "count": 144,
                "num_samples": 2278,
                "tasks": [],
                "average_score": 0.1953679420247293
            },
            ...
        }
        ...
    }
}
```



## Step-1: Get the model response files with lmms-eval

```bash
# Core set (440 tasks)
python3 -m accelerate.commands.launch \
    --num_processes=8 \
    -m lmms_eval \
    --model llava_onevision \
    --tasks megabench_core  \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix llava_ov_megabench_core \
    --output_path ./logs/ \
    --model_args=pretrained=lmms-lab/llava-onevision-qwen2-7b-ov,conv_template=qwen_1_5,model_name=llava_qwen

# Open-ended set (65 tasks)
python3 -m accelerate.commands.launch \
    --num_processes=8 \
    -m lmms_eval \
    --model llava_onevision \
    --tasks megabench_open  \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix llava_ov_megabench_open \
    --output_path ./logs/ \
    --model_args=pretrained=lmms-lab/llava-onevision-qwen2-7b-ov,conv_template=qwen_1_5,model_name=llava_qwen
```


## Step-2: Run MEGA-Bench metrics to obtain the evaluation scores and breakdown analysis


Install the dependencies of MEGA-Bench's evaluation metrics.

```bash
pip install -r lmms_eval/tasks/megabench/requirements.txt
```

This replaces some packages that `lmms-eval` installs, such as `antlr4-python3-runtime` 4.13, so use a separate environment for this step: install `lmms-eval` there first, then the requirements.

Evaluate the submission file with stand-alone evaluator adapted from [MEGA-Bench's codebase](https://github.com/TIGER-AI-Lab/MEGA-Bench).

```bash
# Run the metrics for the core set
python lmms_eval/tasks/megabench/evaluator.py --subset_name core --submission_file logs/llava-ov-7b/submissions/megabench_core_all_query_responses.json  --output_file logs/llava-ov-7b/megabench_scores/megabench_core_data_with_scores.json
```

Note: please set up the OpenAI API key in the environment variable `OPENAI_API_KEY` to evaluate the open set.

```bash
# Run the metrics for the open-ended set
python lmms_eval/tasks/megabench/evaluator.py --subset_name open --submission_file logs/llava-ov-7b/submissions/megabench_open_all_query_responses.json  --output_file logs/llava-ov-7b/megabench_scores/megabench_open_data_with_scores.json
```

```bash
# Derive the breakdown results
python lmms_eval/tasks/megabench/breakdown/derive_breakdown_results.py  --input_dir logs/llava-ov-7b/megabench_scores

```

### LaTeX parser

Numerical and LaTeX answers go through a LaTeX parser. `evaluator.py` offers two, and `--latex_parser` selects one:

| | `sympy` (default) | `latex2sympy2` |
| --- | --- | --- |
| Used by the official MEGA-Bench scorer | Yes | No |
| Needs | `antlr4-python3-runtime` 4.11, from `requirements.txt` | `latex2sympy2-extended`, which `lmms-eval` already installs with antlr 4.13 |
| Without the dependency | Stops before scoring and prints the install command | Same |
| Use it for | Scores to report or compare with the leaderboard | A quick check without changing the environment |

Do not compare scores from different parsers. They agree on common answers such as `\frac{3}{4}`, `2 \times 3` or `x^2+2x+1`, but not on all. Known differences:

| Answer | Correct answer | `sympy` | `latex2sympy2` |
| --- | --- | --- | --- |
| `1\frac{1}{2}` | `1.5` | 0 (read as 1 × 1/2) | 1 |
| `1{,}000` | `1000` | 0 | 1 |
| `\text{5}` | `5` | 0 | 1 |
| `2**10` | `1024` | 0 (read as 2) | 1 |
| `e^{x}` | `\exp(x)` | 0 | 1 |
| `\frac34` | `0.75` | 1 | 0 |
| `3 +` | `3` | 1 | 0 |

The output file records the parser under `latex_parser`. The evaluator reuses the scores it finds in an existing `--output_file`, so give a new file name when you change the parser.

Before this option existed, scoring with antlr 4.13 went on without a LaTeX parser: `\frac{3}{4}` scored 0 against `0.75` with no message, and every answer to a LaTeX equality metric scored 0 with only a log line. Compute such scores again, in a new output file.

### Breakdown results

The results in `logs/llava-ov-7b/megabench_scores/analysis` are what used by [MEGA-Bench leaderboard](https://huggingface.co/spaces/TIGER-Lab/MEGA-Bench). The leaderboard can be updated by putting the files in the results directory of the leadboard's [HuggingFace space](https://huggingface.co/spaces/TIGER-Lab/MEGA-Bench/tree/main/static/eval_results/Default).
