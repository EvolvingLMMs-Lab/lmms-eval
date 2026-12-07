# OfficeQA Pro V2

OfficeQA Pro V2 evaluates financial reasoning over 1,435 U.S. government PDFs from 1793–2024. Its 90 questions often require finding and combining figures across reports. This task evaluates a **corpus-enabled agent** through the ordinary chat-completions interface. The agent owns retrieval, computation and any web tools. A plain model endpoint cannot read the corpus from a path in the prompt. [Dataset and access terms](https://huggingface.co/datasets/databricks/officeqa-pro-v2) · [Databricks evaluation setup](https://github.com/databricks/officeqa/tree/7b9a3c154ef9fb40215bb67934afc43e6799de16#officeqa-pro-v2--agent-harness-performance)

## Running an agent

1. Accept the dataset terms on Hugging Face and authenticate the evaluator with a read token. Download the PDF corpus at the dataset revision used by the task.

   ```bash
   hf download databricks/officeqa-pro-v2 --repo-type dataset \
     --revision 65a2b315780417bc50d7bfe6e5bdb904e63fda65 \
     --include 'pdfs/*.pdf' --local-dir officeqa-data
   ```

2. Mount **only** `officeqa-data/pdfs` read-only in the agent environment, for example at `/corpus`. Give the agent file search, PDF page reading, web search and a sandbox for calculations to reproduce the published tool setting. Start a fresh session for each question. Keep the evaluator's CSV, credential and logs outside the agent environment. The reference download contains about 13.3 GB of PDFs. A parsed-corpus run can use `parsed_corpus/jsons/*.json` from the same revision. Record the representation and available tools alongside its score.
3. Point the chat backend at the **agent gateway** and set `OFFICEQA_CORPUS_DIR` to the path the agent sees. In the evaluator environment, set `OPENAI_API_KEY` to the gateway credential (Hermes calls it `API_SERVER_KEY`). Keep the Hugging Face read token in the evaluator. The corpus variable supplies the location to the agent's system message. Verify the gateway can actually search a document and open a page. An OpenAI-compatible agent server such as the [Hermes Agent API server](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server) can connect the agent to a separately served model.

   ```bash
   export OFFICEQA_CORPUS_DIR=/corpus
   uv run python -m lmms_eval --model openai \
     --model_args model_version=hermes-agent,base_url=http://127.0.0.1:8642/v1,strict_generation=true,preserve_blank_content=true,timeout=1800,max_retries=1,num_concurrent=1 \
     --tasks officeqa_pro_v2 --batch_size 1 --limit 1
   ```

Omit `--limit` for all 90 questions. Before reporting accuracy, reconcile the completed requests against the intended question count and inspect the gateway log for timeouts and tool errors. The OpenAI backend can return a string beginning with `[LMMS_EVAL_REQUEST_FAILED` when transport fails. Rerun failed requests before reporting a score. Keep sample logs private because they contain the answer keys. The evaluator reads `officeqa_pro_v2.csv` from the release's `train` split. The agent receives the question and corpus instructions. The answer and source-document annotations stay with the evaluator. The two message roles follow [Appendix E.5 of the technical report](https://arxiv.org/html/2603.08655v1#A5.SS5), with wording adapted to the Receipts and Expenditures corpus.

## Scoring

`officeqa_pro_v2_accuracy` is the mean of binary per-question scores. Each complete reply is passed to Databricks' `score_answer` at zero numerical tolerance. The scorer extracts the last complete `<FINAL_ANSWER>` tag when present, accepts direct answers, and applies the official checks for units, ordered lists and answer shape. The separate `officeqa` task uses a different release and metric.

The scoring code is adapted from [Databricks' reward.py](https://github.com/databricks/officeqa/blob/7b9a3c154ef9fb40215bb67934afc43e6799de16/reward.py) under the [Apache 2.0 license](LICENSE-APACHE). Dataset terms and attribution are on the [dataset card](https://huggingface.co/datasets/databricks/officeqa-pro-v2).
