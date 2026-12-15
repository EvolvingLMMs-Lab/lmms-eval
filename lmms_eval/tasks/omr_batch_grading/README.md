# OMR batch grading

An exam office needs six individual results from one image. The model must
read each candidate number, pick the right exam key, grade 40 responses and
rank the six candidates. A single missed mark can change two people's ranks.

The 4970 × 3410 JPEG was generated from a fixed plan of marks, then rotated,
warped and shaded sheet by sheet. No student records were used. The test split
contains **one synthetic batch**, not 240 independent examples. It does not
measure accuracy on other layouts or real photographs.

## Examples

These are illustrations, not answers taken from the image.

- **Single choice:** If the key is `D`, a half-filled D earns +4. Marking both
  C and D earns −1. A mark halfway between C and D is `GAP` and also earns −1.
  A blank is `""` and earns 0.
- **Multiple choice:** If the key is `ACE`, `AC` earns +2, `ACE` earns +4 and
  `ACD` earns −2 because D is wrong. A circle drawn around E counts as E.
- **Ranking:** If candidates 100001 and 100002 both score 75, candidate 100001
  ranks higher. The lower candidate number breaks the tie.

## Scoring

- `batch_exact` is 1 only if every candidate record is correct and there are
  no missing or extra candidates.
- `candidate_exact` is the fraction of the six expected records matched
  exactly. Extra candidates fail the batch but do not change this fraction.

For example, if five records are perfect but the sixth has a wrong total,
`batch_exact` is 0 and `candidate_exact` is 5/6. A correct total cannot hide
a wrong answer, a wrong point value or a wrong rank.

The model sees only the image and the prompt, which includes the rules and
four exam keys. Return one plain JSON object, without Markdown fences.
Duplicate keys, invalid JSON and non-object responses score zero. Whitespace
and object key order do not matter. Array order and JSON types do.

The grader compares a fingerprint of each complete record with the six stored
fingerprints. It uses SHA-256 on the UTF-8 encoding of
`json.dumps([candidate_number, record], sort_keys=True, separators=(",", ":"))`.
No model judge or dataset download is needed.

## Local checks

From the repository root:

```bash
python -m pytest -q test/eval/test_omr_batch_grading.py
python -m lmms_eval --model dummy --tasks omr_batch_grading --limit 1 --batch_size 1 --device cpu
```

The dummy command checks task discovery and metric reporting only; both scores
should be zero. For real evaluation, use a supported vision backend that can
retain enough image detail and generate the full structured response.
