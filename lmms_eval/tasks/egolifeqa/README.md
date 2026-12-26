# EgoLifeQA

EgoLifeQA is the question-answering benchmark of [EgoLife](https://egolife-ai.github.io/) ([paper](https://arxiv.org/abs/2503.03803), CVPR 2025). Six people wore smart glasses for a week while living together. The questions ask about the camera wearer's past: who used an object first, what was discussed the last time, what someone usually does. Each question has four options (A to D).

The released split, `EgoLifeQA/EgoLifeQA_A1_JAKE.json` in [lmms-lab/EgoLife](https://huggingface.co/datasets/lmms-lab/EgoLife), has 500 questions about one wearer, Jake (`A1_JAKE`): EventRecall 126, EntityLog 125, RelationMap 125, TaskMaster 63, HabitInsight 61.

Every question has a `query_time` (when it is asked) and a `target_time` (when the answer is visible). The paper keeps only questions whose answer lies at least five minutes before the question; in the released questions the gap is often hours or days.

## Tasks

| Task | Video input |
| --- | --- |
| `egolifeqa_evidence` | The 30-second clips that contain the annotated `target_time` moments, in time order: one clip for 460 of the 500 questions, 2 to 4 clips for the other 40. |
| `egolifeqa_query` | The latest 30-second clip that starts at or before `query_time`. |
| `egolifeqa` | Group that runs both. |

The paper evaluates EgoLifeQA with a retrieval system (EgoRAG) that searches the whole week of video. A single model call in lmms-eval cannot take a week of video, so this task offers two settings with fixed inputs:

- `egolifeqa_evidence` gives the model the clips around the answer, as a retrieval system that finds the right moments would. It measures whether a model can answer once it sees the evidence. It is not comparable with the paper's EgoRAG numbers.
- `egolifeqa_query` gives the model only what the wearer sees when asking. The evidence is earlier, so this setting measures what a model gets from the current scene and prior knowledge.

13 questions give their evidence as a time range, from under a minute to several hours long and sometimes across days. For those, `egolifeqa_evidence` shows the clips at the two ends of the range, not the clips in between. A question with more than four evidence clips keeps four, evenly spaced from the first to the last.

The prompt states the start time of each clip, the time of the question, and that "I", "me" and "my" refer to the camera wearer. The model answers with an option letter, read by `extract_final_mcq_answer`; a response that states no option is wrong. The metric `egolifeqa_accuracy` is the accuracy in percent; the log also shows the accuracy of each question category.

202 of the 500 questions are marked `need_audio` (the answer is in speech). Models that ignore the audio track cannot use it.

## Videos

The questions are downloaded from the Hub when the task runs. The videos are not: put them under a video root with the layout of the Hub repository.

```
<video root>/A1_JAKE/DAY1/DAY1_A1_JAKE_11210000.mp4    # <DAYn>_<participant>_<clip start HHMMSSFF>.mp4
```

The video root is `$EGOLIFE_VIDEO_DIR` if set, else `$HF_HOME/egolife` (`~/.cache/huggingface/egolife` when `HF_HOME` is unset). All of Jake's clips (6,266 files, about 103 GB) can be downloaded with

```bash
hf download lmms-lab/EgoLife --repo-type dataset --include "A1_JAKE/*" --local-dir "${HF_HOME:-$HOME/.cache/huggingface}/egolife"
```

A missing day directory stops the run with the command that downloads it. If a time falls between two clips (a recording gap, or a clip missing from a partial download), the earlier clip is used and a warning names the expected file. With all of Jake's clips this happens for 4 question times and for the evidence of 2 questions, all at recording gaps.

The prompt states the start time of the clips found on disk. After adding or replacing videos, rebuild cached requests (`--cache_requests refresh`) so that the cached prompts match the clips.

## Usage

```bash
EGOLIFE_VIDEO_DIR=/path/to/egolife python -m lmms_eval \
    --model qwen3_vl \
    --model_args pretrained=Qwen/Qwen3-VL-4B-Instruct,max_num_frames=32,max_pixels=401408 \
    --tasks egolifeqa \
    --batch_size 1
```

The task is generative (`generate_until`), so it runs with chat and simple video models that do not implement log-likelihood scoring. The model must accept several videos in one request for the 40 `egolifeqa_evidence` questions with more than one clip. With transformers 5.x, the `qwen2_5_vl` wrappers fail on such requests (they pass `fps` as a list, which the processor rejects); `egolifeqa_query` always has one video. Wrappers that take one video per request cannot run those 40 questions: the simple `internvl2` and `internvl3` wrappers stop with an assertion, and some others (for example simple `llava_onevision`) read only the first clip.

## Citation

```bibtex
@misc{yang2025egolifeegocentriclifeassistant,
      title={EgoLife: Towards Egocentric Life Assistant},
      author={Jingkang Yang and Shuai Liu and Hongming Guo and Yuhao Dong and Xiamengwei Zhang and Sicheng Zhang and Pengyun Wang and Zitang Zhou and Binzhu Xie and Ziyue Wang and Bei Ouyang and Zhengyu Lin and Marco Cominelli and Zhongang Cai and Yuanhan Zhang and Peiyuan Zhang and Fangzhou Hong and Joerg Widmer and Francesco Gringoli and Lei Yang and Bo Li and Ziwei Liu},
      year={2025},
      eprint={2503.03803},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2503.03803},
}
```
