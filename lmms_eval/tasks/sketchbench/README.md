# SketchBench

Can a model read an engineering drawing? Every item is a beam on two supports, with its loads and dimensions only in the picture. The model gives two numbers: the reaction at support B in kN and the largest bending moment in kN·m.

- Dataset: [tunassahin/sketchbench](https://huggingface.co/datasets/tunassahin/sketchbench)
- Generator, grader and every raw reply: [tunassahin/engineering-ai-evals](https://github.com/tunassahin/engineering-ai-evals)

The drawings are generated and the answers are computed from equilibrium, so the key is exact.

| task | items | what it is |
|---|---|---|
| `sketchbench_hard` | 160 | drawings built around four ways to misread a figure, 40 each |
| `sketchbench_hard_words` | 160 | the same beams as a list of loads and distances, without an image |
| `sketchbench_development` | 300 | 100 easier beams, each with a changed twin and a copy with irrelevant data |

`sketchbench` runs the first two. The difference between them shows which mistakes come from the drawing and which from the statics.

The four kinds in `sketchbench_hard`:

- `crowded`: six loads and many short steps in one chain of dimensions
- `almost`: a mirror image, except that one load is 0.25 or 0.5 m off
- `baselines`: some loads are dimensioned from A, the others from B
- `missing`: one step has no number, and it follows from the overall length

## Metrics

- `accuracy`: share of items with both numbers within 2 % of the key
- `accuracy_<kind>`: the same for one kind
- `answered`: share of replies that end with the `ANSWER:` line the prompt asks for; the others count as wrong

The parser and the tolerance are those of the source repository. Its published scores are up to three items lower, because answers inside the tolerance that come from a misread dimension are counted as wrong there after reading the reply.

```bash
python -m lmms_eval --model qwen3_vl --model_args pretrained=Qwen/Qwen3-VL-4B-Instruct --tasks sketchbench --batch_size 1
```
