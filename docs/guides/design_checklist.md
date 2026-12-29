# Design Checklist for Pull Requests

Use this list before you open a pull request, and when you review one. It collects rules that are stated in other guides or that maintainers already apply in review. The linked page or pull request is the source of each rule.

End-to-end evidence has its own section in [CONTRIBUTING.md](../../CONTRIBUTING.md#end-to-end-validation).

## Every pull request

- **One change.** Search the open pull requests first. If two make the same change, the earlier complete one is merged and useful tests from the other are added to it ([#1858](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1858)). If yours builds on another open pull request, name it in the first lines of the description.
- **A test that fails on `main`.** A bug fix adds a CPU test under `test/` that fails without the fix. A new scorer has a test with at least one correct, one wrong and one unreadable reply.
- **Score changes are stated.** If scores change for replies that a model already gave, say so under "Risk / Compatibility", with the direction and which earlier numbers are no longer comparable.
- **Changed scores raise the task version.** If a change to a task's prompt, data or scoring can change its scores, raise `metadata.version` in the task YAML in the same pull request, for example from `0.0` to `0.1` ([#1981](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1981)). Write it as `version: 0.1`, not as a list item: the evaluator does not read `- version: 0.1`. A change to shared code does not raise the version of every task that uses it; list the affected tasks in the description.
- **Defaults stay the same.** New behavior in shared code is off by default, or the description explains why the old default was wrong.

## New benchmarks

- **Published and used by others.** The benchmark has a paper or a public release, and people other than its author use it ([#1884](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1884), [#1907](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1907)). If you are not sure that yours qualifies, open an issue before you write the task.
- **Data on the Hugging Face Hub, under a license.** Do not commit images, audio, video or dataset files to this repository. The gold answers can be inspected, and there are enough items to compare models.
- **Pinned data.** Set `revision` in `dataset_kwargs` when the scores should match a published version.
- **Runs from the task folder.** Prompts and scoring live in `lmms_eval/tasks/<name>/`. If a task has to install or run code from another repository, use the official repository at a fixed commit and ask a maintainer in an issue first.
- **Listed.** Add the task to [current_tasks.md](../advanced/current_tasks.md).

## Prompts and scoring

- **Same as the official scorer.** Link the official prompt and scorer at a fixed commit. Describe every difference in the description or the task README.
- **Shared answer readers.** Read option letters and yes/no answers with the helpers in [Reading the Answer From a Response](task_guide.md#reading-the-answer-from-a-response). Do not write a new parser for them.
- **No reasoning-tag handling in the task.** The framework removes `<think>` blocks before `process_results`.
- **Nothing from the gold answer in the prompt.** This includes marking schemes, rubrics and few-shot examples taken from the test split.
- **A failed judge call is not a score.** When a judge call still fails after its retries, stop the run with an error that names the cause ([#1794](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1794)), or leave the sample out of the average and log how many samples were left out ([#1597](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1597)). Do not count the sample as wrong and do not pick an answer at random. If the judge did reply but the reply cannot be read, use the official scorer's rule for it, or describe the difference.
- **Model output is data.** Do not call `eval()` or `exec()` on a reply in the evaluator process. A benchmark that scores programs runs them in a separate interpreter ([#1915](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1915)).

## Shared code

This covers `lmms_eval/api/`, `evaluator.py`, `protocol.py`, `llm_judge/`, `models/model_utils/` and `tasks/_task_utils/`.

- **Fix a shared defect once.** If several tasks have the same defect, fix the shared helper, or explain why the fix belongs in one task.
- **Judges go through `llm_judge`.** A new task gets its judge from `get_server` instead of its own HTTP client. See [LLM Judge](llm_judge.md).
- **Failed requests are not answers.** The evaluator stops a run when a model request fails after all retries. Do not turn that failure text into a score.
- **Roadmap items need their gate.** A change that implements an item of the [conditional roadmap](../architecture/modular-evaluation-pipeline-rfc.md#conditional-roadmap) shows the measurement that its promotion gate asks for.
