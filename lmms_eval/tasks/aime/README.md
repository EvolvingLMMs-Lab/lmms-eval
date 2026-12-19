# AIME

## Paper
The American Invitational Mathematics Examination (AIME) is a selective and prestigious 15-question 3-hour test given to high school students who qualify based on their AMC 10 or AMC 12 scores. All problems have integer answers between 0 and 999 inclusive. Questions increase in difficulty as the exam progresses.

The AIME dataset evaluates mathematical problem-solving capabilities on competition-level mathematics problems.

Homepage: https://huggingface.co/datasets/simplescaling/aime_nofigures

## Dataset

This implementation includes both:
- `aime_nofigures`: AIME problems without figures/diagrams
- `aime_figures`: AIME problems with figures/diagrams

The dataset uses problems from AIME competitions, formatted for language model evaluation.

## Groups and Tasks

#### Groups

- `math_word_problems`

#### Tasks

- `aime_nofigures`: AIME problems without figures
- `aime_figures`: AIME problems with figures
- `aime24_nofigures`: AIME 2024 problems without figures
- `aime24_figures`: AIME 2024 problems with figures
- `aime25_nofigures`: AIME 2025 problems without figures
- `aime26`: AIME 2026 (all 30 problems from AIME 2026 I & II, greedy decoding)
- `aime26_agg8`: AIME 2026 with 8-sample aggregation (`exact_match`, `cov@2/4/8`, `maj@2/4/8`, `avg@2/4/8`)
- Various aggregated versions (agg8, agg64) for multiple sampling

### AIME 2026 (`aime26`, `aime26_agg8`)

- **Dataset:** [`MathArena/aime_2026`](https://huggingface.co/datasets/MathArena/aime_2026) (pinned revision `d61f486805306e6e6b5913504c07763a99e1b112`, CC BY-NC-SA 4.0; 30 text-only LaTeX problems from AIME 2026 I & II)
- **Grading:** Deterministic integer extraction (`0`–`999`) in `aime26_utils.py` following the [MathArena](https://github.com/eth-sri/matharena) `\boxed{}` prompt (no LLM judge required). Supports chat and simple backends; `aime26_agg8` uses order-invariant plurality voting over valid predictions with fractional tie credit.

```bash
# Single-sample greedy evaluation (use --tasks aime26_agg8 for 8-sample aggregation)
python -m lmms_eval \
  --model vllm \
  --model_args model=Qwen/Qwen2.5-VL-7B-Instruct \
  --tasks aime26 \
  --batch_size 1 \
  --log_samples \
  --output_path ./logs/aime26
```

### Evaluation

The evaluation checks if the model's output matches the correct integer answer (0-999). The implementation includes:
- Answer extraction from model outputs
- Support for boxed answers (e.g., `\boxed{123}`)
- Optional GPT-4o-mini based answer extraction for complex formats
- Coverage and majority voting metrics for aggregated tasks

### Environment Variables (legacy `aime` / `aime24` / `aime25` only)

- `PROCESSOR=gpt-4o-mini`: Use GPT-4o-mini for answer extraction
- `PROMPTSTEP`: Add thinking steps prompt
- `PROMPTTOKEN`: Add thinking tokens prompt
- `PROMPTLONG`: Add long thinking prompt
- `PROMPTSHORT`: Add short thinking prompt

### Checklist

- [ ] Is in Eval-harness v1.0?
- [ ] Has been checked for regression from v1.0?
- [ ] Has been checked for equivalence with original paper methodology?
- [ ] "Main" checked variant clearly denoted?