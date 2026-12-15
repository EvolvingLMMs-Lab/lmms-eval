# MMNeedle

MMNeedle asks a model to locate a captioned COCO photograph inside a sequence of stitched images. An answer is a one-based `image, row, column` triple, or `-1` when the target photograph is absent. This task implements the **single-needle** protocol from [Wang et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.166/). [Project and results](https://mmneedle.github.io/) · [Authors' repository](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack)

## Prepare the evaluation data

From the repository root, run:

```bash
python lmms_eval/tasks/mmneedle/prepare.py
```

This downloads the authors' [pinned Hugging Face release](https://huggingface.co/datasets/Wang-ML-Lab/MMNeedle/tree/0d9dc814696356ebf5c640e57a1c66f165c2fd5f/data), including the **11.4 GB** stitched-image archive. The script reuses the Hugging Face cache. It extracts the required JPEGs once under `data/mmneedle/` and writes one JSONL manifest per setting. If the three release files are already available locally, pass `--source-dir /path/to/snapshot/data`. The manifests contain absolute image paths; rerun preparation after moving the images.

The default takes annotation IDs **0–999** (target present) and **5000–5999** (target absent) for each setting: 2,000 examples per setting, 14,000 in total. The release contains 5,000 examples of each polarity per setting. Use `--limit-per-polarity 5000` for all 70,000 and record this choice when reporting results. The order follows the original annotations. [Author's ID ranges](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/opensource_model/scripts/single-needle.sh#L1-L8) · [Seven-setting launcher](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/test.sh#L3-L17) · [Reference annotation loop](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/needle.py#L243-L275)

## Run

`mmneedle` runs all seven settings. In the task names, `m` counts the input images and `NxN` is the grid on each image.

| Input images | Tasks |
| --- | --- |
| 1 | `mmneedle_m1_2x2`, `mmneedle_m1_4x4`, `mmneedle_m1_8x8` |
| 10 | `mmneedle_m10_1x1`, `mmneedle_m10_2x2`, `mmneedle_m10_4x4`, `mmneedle_m10_8x8` |

For a two-example check of both polarities, run the following from the repository root. Preparation replaces the selected manifest; rerun without the limit before a full evaluation. Applying only the evaluation CLI's `--limit 2` to a full manifest selects two **positive** examples.

```bash
python lmms_eval/tasks/mmneedle/prepare.py --setting m10_4x4 --limit-per-polarity 1
python -m lmms_eval --model qwen2_5_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct \
  --tasks mmneedle_m10_4x4 --batch_size 1 --log_samples --output_path ./output/mmneedle
```

The task uses the published instruction and image order. The shared YAML sets a generation budget of 300 new tokens, matching the authors' OpenAI example. Their generation settings vary by backend; report model-specific overrides alongside results. [Image ordering and API request](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/needle.py#L77-L99) · [Prompt and target construction](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/needle.py#L268-L301)

## Scoring

Each setting reports four percentages. The denominator for each is the number of scored answers in its own polarity group.

| Metric | A correct answer |
| --- | --- |
| `positive_existence` | On a positive example, the cleaned response differs from `-1`. |
| `positive_index` | The text before the first comma followed by a space equals the target image number. |
| `positive_exact` | The entire cleaned string equals the target triple, including its separators. |
| `negative_existence` | On a negative example, the cleaned response equals `-1`. |

For example, with target `2, 1, 4`, the answer `2` earns existence and index credit. The answer `(2, 1, 4)` earns only existence credit. On a negative example, a paragraph ending in `-1` receives zero. The reference removes newlines, trims whitespace and outer periods, then trims whitespace again. It skips a missing generation and scores an empty string. A group with no scored examples contributes no metric. [Original answer parsing, scoring and aggregation](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/evaluate.py#L33-L99)

## Code and data provenance

| Step | Authors' implementation |
| --- | --- |
| Associate COCO images with captions | [Caption mapping](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/annotations_trainval/file_to_caption.py) |
| Sample source images and stitch the grids | [Image sampling](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/sample_images.py) · [Grid construction](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/sample_stitched_images.py) |
| Generate positive and negative single-needle annotations | [Single-needle sampling](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/sample_single_needle.py) |
| Build model inputs and serialize ground truth | [Inference and targets](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/needle.py#L236-L315) |
| Compute and aggregate the published metrics | [Single-needle evaluator](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/evaluate.py#L33-L99) |

The adapter reads the released JPEGs and annotations directly. The photographs and captions originate from [MS COCO](https://cocodataset.org/); the dataset card and the [authors' code license](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/LICENSE) provide attribution and licensing information.
