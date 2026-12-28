# WorldVQA with a text judge

Run `--tasks worldvqa_judge` for the detailed-answer protocol from [WorldVQA](https://arxiv.org/abs/2602.02537). The public [train split](https://huggingface.co/datasets/moonshotai/WorldVQA/tree/29e1d54b27ffb34cdffb4cdc95d29afcf101f1f7) contains 3,000 image questions across eight domains.

Set `OPENAI_API_URL` to an OpenAI-compatible API root serving `gpt-oss-120b` and set `OPENAI_API_KEY` for authentication. Use `JUDGE_MODEL` if the server uses another deployment name. Changing the judge can affect comparability.

The task uses the [authors' English and Chinese instructions](https://github.com/MoonshotAI/WorldVQA/blob/d8dded9da9243dc27e1b4ab023863f5ce377a97d/eval/eval.py#L233-L258) and their [judge prompt](https://github.com/MoonshotAI/WorldVQA/blob/d8dded9da9243dc27e1b4ab023863f5ce377a97d/eval/eval.py#L21-L124) verbatim. It generates one answer at temperature zero and scores the final text after any closing `</think>` tag twice.

- `accuracy` is the primary metric. The judge receives the question, reference and answer. Only a verdict with an explanation and a final `Label: Correct` earns one point.
- `exact_match` compares the entire answer with the reference, ignoring case and ASCII punctuation. This is a diagnostic on the same detailed response. Use `worldvqa` for the existing short-answer protocol.

The adapter caps generation at 4,096 tokens and judging at 1,024. Empty or unfinished answers score zero. A malformed verdict scores zero for accuracy without a format retry. Transport failures propagate after provider retries.
