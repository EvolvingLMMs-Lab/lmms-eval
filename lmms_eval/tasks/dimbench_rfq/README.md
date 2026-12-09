# DimBench-RFQ

Reading 2D machining drawings the way a quotation engineer does. Each item is one drawing and one question:

- the title block;
- every printed dimension and every hole and thread callout;
- the hole table;
- the stock envelope, or a shaft's turned profile.

The answer is JSON inside `<answer></answer>`.

- Dataset: [deep1024/dimbench-rfq](https://huggingface.co/datasets/deep1024/dimbench-rfq), config `rfq2`
- Code, generator and write-ups: [Deepesh1024/DimBench-RL](https://github.com/Deepesh1024/DimBench-RL)

Drawings are generated from CAD solids, so answer keys are exact.

| task | split | items | what it tests |
|---|---|---|---|
| `dimbench_rfq_test` | `test` | 500 | milled blocks and turned shafts, the same sheet style as the training split |
| `dimbench_rfq_hard` | `hard` | 500 | a scanned bilingual DIN-style sheet, plus turned flanges, a part family absent from training |

`dimbench_rfq` runs both.

## Metrics

- `score`: mean partial credit in [0, 1].
  - Title block, envelope and turned profile: per field.
  - Hole table: records matched one to one.
  - Copied dimension and callout strings: multiset F1.
  - Every extra predicted field or item counts against the answer, and common spelling variants are accepted
    (`Ø40` / `40`, `through` / `THRU`).
- `exact`: share of items answered fully correctly.
- `read_title`, `read_dims`, `read_callouts`, `extract_holes`, `extract_envelope`, `extract_profile`: `score` per
  task kind.

The scorer is a direct port of `scoring.py` in the DimBench-RL repository.

```bash
python -m lmms_eval --model qwen3_vl --model_args pretrained=Qwen/Qwen3-VL-4B-Instruct --tasks dimbench_rfq --batch_size 1
```
