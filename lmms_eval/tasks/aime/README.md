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

- **Dataset:** [`MathArena/aime_2026`](https://huggingface.co/datasets/MathArena/aime_2026) (`default` config, `train` split, 30 text-only LaTeX problems covering AIME 2026 I and II; integer answers in `0`–`999`)
- **Pinned revision:** `d61f486805306e6e6b5913504c07763a99e1b112`
- **License:** CC BY-NC-SA 4.0
- **Prompt & Grading:** Follows the [MathArena](https://github.com/eth-sri/matharena) instruction (`Put your final answer within \boxed{}. The answer is an integer between 0 and 999 inclusive.`) and uses deterministic exact integer extraction/matching in `aime26_utils.py` (no external LLM judge required).
  - Strict AIME domain contract: only base-10 integers in `0`–`999` (including leading zeros such as `042` -> `42` and `000` -> `0`) are accepted as valid predictions; negative numbers, non-integers, out-of-range integers (`>= 1000`), and malformed/empty replies are treated as unextracted (`""`) and scored `0.0`.
  - Strips standard reasoning tags (`<think>`, `<thinking>`, `<thought>`, `<reasoning>`, including unclosed trailing reasoning blocks) before extracting from `<answer>...</answer>`, `\boxed{...}` / `\fbox{...}`, explicit final-answer phrases, or standalone numeric replies.
  - Exposes `doc_to_visual` (returning `[]`), `doc_to_text`, `doc_to_messages`, and `doc_to_target` for compatibility with both simple and chat backends.
  - For `aime26_agg8`, `maj@k` computes an order-invariant plurality vote over non-empty extracted answers with expected tie credit (`1 / num_tied` when the gold answer is tied for the plurality, `0.0` otherwise).

Example commands:

```bash
# Single-sample AIME 2026 (chat backend by default; add --force_simple for simple backend)
python -m lmms_eval \
  --model qwen2_5_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct \
  --tasks aime26 \
  --batch_size 1 \
  --log_samples \
  --output_path ./logs/aime26

# Single-sample greedy evaluation with vLLM (chat backend by default)
python -m lmms_eval \
  --model vllm \
  --model_args model=Qwen/Qwen2.5-VL-7B-Instruct \
  --tasks aime26 \
  --batch_size 1 \
  --log_samples \
  --output_path ./logs/aime26_vllm

# 8-sample aggregation (exact_match, cov@2/4/8, maj@2/4/8, avg@2/4/8)
python -m lmms_eval \
  --model vllm \
  --model_args model=Qwen/Qwen2.5-VL-7B-Instruct \
  --tasks aime26_agg8 \
  --batch_size 1 \
  --log_samples \
  --output_path ./logs/aime26_agg8
```

### Evaluation

The evaluation checks if the model's output matches the correct integer answer (0-999). The implementation includes:
- Answer extraction from model outputs
- Support for boxed answers (e.g., `\boxed{123}`)
- Optional GPT-4o-mini based answer extraction for complex formats
- Coverage and majority voting metrics for aggregated tasks

### Environment Variables (legacy `aime` / `aime24` / `aime25` only)

These environment variables apply only to the legacy `aime` / `aime24` / `aime25` tasks using `utils.py` and are not used by `aime26` or `aime26_agg8`:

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