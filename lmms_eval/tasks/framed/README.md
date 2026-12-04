# FRAMED: Where Is the Propaganda?

arXiv: **TODO (paper identifier pending)**.
Dataset: [bilaljawaid980/FRAMED](https://huggingface.co/datasets/bilaljawaid980/FRAMED), config `eval`, split `test` (3,964 items; 2,027 images).

Use task `framed` with a **chat-interface backend**. `doc_to_messages` preserves the Appendix-B system/user roles; `doc_to_text` returns the exact user turn and `doc_to_visual` prepares first-frame RGB JPEG q95, longest side 2048, without upscaling. Legacy simple backends require the bundled system prompt to be supplied separately through the framework's system-instruction/chat-template interface. No JSON-mode or tools are requested.

All six metrics are percentages; TD is in percentage points. TD uses only consistent, successfully parsed T1/T2 propaganda pairs (`TD_valid` in the original scorer). Miss-flip keeps all matched propaganda pairs. Caption blame counts `caption` and `both`, over all T2 items. Label-flip checks Q1 across C1/C2/C3; flip checks their technique IDs, independently of Q1/Q3, matching the paper's code. Invalid responses receive no correct credit. Paired metrics use `pair_key` and complete pairs/triples; absent denominators return NaN.

The default is zero shot, temperature 0, max tokens 512. The bundled prompt files and parser come from the benchmark's frozen `eval/` protocol. Empty `until` prevents the framework's default blank-line stop from truncating JSON. Few-shot runs require the paper's fixed examples and are outside this zero-shot adapter.

## Offline verification

```bash
python lmms_eval/tasks/framed/verify_saved_responses.py --benchmark-root /path/to/PropagandaBench
```

This feeds the original final-attempt raw outputs (including recorded JSON retries) through the actual task parser and six YAML aggregation functions, checks prompt fingerprints, and compares all 10 models with `eval/results/scores/summary.csv`. No model, API, dotenv file, or token is used. The comparison report is kept outside the task in the pull-request notes. Live-inference E2E evidence: **NOT RUN**, as instructed; it remains required by the repository before a future PR can claim live E2E validation.

```bibtex
@misc{framed2026,
  title = {FRAMED: Where Is the Propaganda?},
  year = {2026},
  note = {arXiv identifier pending},
  url = {https://huggingface.co/datasets/bilaljawaid980/FRAMED}
}
```
