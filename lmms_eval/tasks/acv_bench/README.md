# ACV-Bench

A nine-item benchmark that asks whether a vision-language model checks the *premise* of a question before answering.

Most items are easy for a human with paper and pencil; the difficulty is that the most fluent answer is the wrong one. Four items presuppose something the image contradicts (a tray with "more than five blue cups" when no tray has more than four, four boxes with "exactly six keys" when none has six), so the only correct answer is `none`; one of them requires all four numbers. The remaining five items test exact counting on crowded arrangements, seven-segment geometry, an analog clock, and enclosed holes in capital letters.

## Dataset

* Hugging Face: [`yuntian-cong/acv-bench`](https://huggingface.co/datasets/yuntian-cong/acv-bench)
* GitHub (evaluator + raw files): [`xiaoyuanagi/acv-bench`](https://github.com/xiaoyuanagi/acv-bench)
* Kaggle mirror: [`congyuntian/acv-bench`](https://www.kaggle.com/datasets/congyuntian/acv-bench)

Fields: `id`, `image` (repo-relative path), `question`, `answer` (canonical accepted answer), `gold_answers` (list of accepted forms), `subset`, `note` (the ground-truth count behind each image).

## Usage

```bash
python -m lmms_eval \
  --model qwen2_5_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct \
  --tasks acv_bench \
  --batch_size 1
```

The metric `acv_exact_match` is exact match after normalisation: `none`-type answers are accepted when the reply states that nothing satisfies the premise, and numeric answers require every requested number to be present (so an all-of-the-above item needs all four numbers).

## Design notes

* 9 items, 5 subsets (`false_premise` 4, `counting` 2, `geometry` 1, `time` 1, `text_geometry` 1).
* Deterministic scoring, no API calls, no LLM judge.
* Small by design: it is a probe, not a leaderboard. Items were built to isolate premise-checking from raw counting skill, so a model that counts correctly can still fail by answering the question as asked.

## Citation

```
@misc{cong2026acvbench,
  title  = {ACV-Bench: Adversarial Counting and False-Premise Visual QA},
  author = {Cong, Yuntian},
  year   = {2026},
  note   = {Independent Researcher, Luoyang, China. ORCID 0009-0007-8507-0890},
  url    = {https://github.com/xiaoyuanagi/acv-bench}
}
```
