# TABVERSE

TABVERSE measures how the representation of a table changes a model's answers. The task reads the named `qa/test` (700 questions) and `suc/test` (629 tables) splits of [MBZUAI/TABVERSE](https://huggingface.co/datasets/MBZUAI/TABVERSE/tree/2bc300e32ad9df3a5f8bf05f4452f4d339629286). The three formats are HTML, Markdown and LaTeX.

| Selector | Inputs and outputs | Coverage |
| --- | --- | --- |
| `tabverse_qa` | Answer a question from the rendered image, the markup given to a vision-language model, or the markup given to a text model. | 9 leaves × 700 |
| `tabverse_suc` | Answer ten independent questions about a table, including cell lookup, reverse lookup and row or column retrieval. | 9 leaves × 6,290 |
| `tabverse_sr` | Reconstruct the requested markup from an image. All nine source/target combinations are included. | 9 leaves × 629 |

Select `tabverse` to run all 27 leaves. Individual leaves include `tabverse_qa_image_html`, `tabverse_suc_vlm_text_markdown`, `tabverse_qa_llm_text_latex` and `tabverse_sr_markdown_to_latex`. Image, VLM-text and LLM-text are distinct prompt protocols. Select the protocol appropriate for the model under evaluation. The benchmark reports outcomes by task and format.

## Run

Install the structure scoring dependencies with `uv sync --extra tabverse`. Use a chat backend for distinct system and user messages. For image inputs the user message contains one RGB image followed by the instruction. Simple backends receive concatenated system and user text. The default budgets are 256 new tokens for QA/SUC and 5,000 for SR with greedy decoding, following the main open-weight runners. Record the model's thinking mode separately. The example assumes a locally served OpenAI-compatible vision model at port 8000 and its usual client authentication.

```sh
uv run --extra tabverse python -m lmms_eval --model openai \
  --model_args model_version=Qwen/Qwen3.8-27B,base_url=http://localhost:8000/v1,enable_thinking_kwarg=false,preserve_blank_content=true \
  --tasks tabverse_qa_image_html --limit 2 --log_samples --output_path ./results
```

Use `preserve_blank_content=true` on the OpenAI chat backend to score a completed empty generation. QA and SUC include that answer. SR skips it. A transport error interrupts the run.

Each SUC leaf stacks its ten subtasks as consecutive blocks of 629 tables in the order of `SUC_TASKS`, so `--limit N` alone samples only `table_partition`. For a quick check that covers every subtask, run one pass per block with `--offset $((k * 629)) --limit N` for `k` from 0 to 9.

The first request for each mode downloads its small, revision-pinned upstream prompt resource using the datasets download cache. Offline runs may reuse these cached resources or set `TABVERSE_PROMPT_DIR` to the root of a separately obtained [authors' checkout at a462d8bc](https://github.com/mbzuai-nlp/TABVERSE/tree/a462d8bc530baccc5e2cc8512f3530bd640c0cd8). The task verifies the SHA-256 of each required file, reads its template strings as data and supplies the release's query or lookup fields. The executable templates have mode-specific system messages and wording beyond the examples in Appendix C.

## Scoring

QA reports exact match and relaxed accuracy. Multi-item exact match compares the sorted items including duplicates. SUC reports exact match, positional field accuracy and relaxed accuracy for each subtask and across its ten probes. Each observation contributes once to its applicable means.

SR reports GriTS topology and content F1, precision and recall. The usability check parses HTML, renders Markdown with table support, or compiles the predicted LaTeX table in the authors' document preamble. Valid-only means omit unusable candidates. Zero-penalty means retain them with score zero. The published evaluator skips missing predictions and its literal `ERROR` sentinel. Each format pair reports means pooled over its eligible rows and means by source dataset. The `tabverse_sr` group pools all nine format pairs using the eligible row count for each metric, reproducing the authors’ OVERALL. With incomplete usability coverage the group reports topology and content F1 only. Use `--log_samples` to inspect which observations contributed.

For **LaTeX usability**, set `TABVERSE_TEX_IMAGE` to the immutable image ID (`sha256:…`) of a trusted, locally installed Docker image containing pdfLaTeX, the booktabs and multirow packages, a POSIX shell and GNU coreutils. The scoring process requires permission to run that image. Each compilation runs as an unprivileged user with a read-only root filesystem, no host bind mounts, no network, bounded scratch space, resource limits and a timeout. An initial compile checks the toolchain. With this option unset, LaTeX usability and its four dependent metrics are omitted from native aggregates and the six GriTS metrics remain available. Report the image ID for comparisons involving compilation.

## Sources and attribution

Momina Ahsan, Sarfraz Ahmad, Ming Shan Hee, Roy Ka-Wei Lee and Preslav Nakov. [TABVERSE: Benchmarking Cross-Format Table Understanding in LLMs and VLMs](https://arxiv.org/abs/2606.09578), 2026. The authors publish the paper and benchmark collection under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source tables come from WikiTableQuestions, SQA, HybridQA, TabFact and FEVEROUS and retain applicable source terms. The adapter implements the scoring rules independently. Template material is retrieved separately from the [authors' repository](https://github.com/mbzuai-nlp/TABVERSE/tree/a462d8bc530baccc5e2cc8512f3530bd640c0cd8); its README and LICENSE give differing terms for the code.
