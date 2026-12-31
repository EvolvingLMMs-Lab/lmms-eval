# OmniLiveAct

[OmniLiveAct](https://github.com/OpenBMB/OmniLiveAct) ([dataset](https://huggingface.co/datasets/openbmb/OmniLiveAct))
evaluates **real-time tool calling in a continuous audiovisual stream**: a
model watches 1 fps video and listens to 16 kHz audio, must detect
user-instructed visual, auditory, or audio-visual events, and call the proper
tool at the right time with schema-correct arguments. The benchmark contains
100 tasks and 194 expected actions (52 V / 26 A / 22 A/V triggers).

## Metrics

| Metric | Definition |
| --- | --- |
| `omniliveact_task_pass_at_1` | share of tasks whose **every** expected action passes |
| `omniliveact_action_pass_at_1` | share of expected actions that pass |
| `omniliveact_trigger_timing_accuracy` | share of expected actions with any tool call within ±2 s of the trigger |
| `omniliveact_tool_name_accuracy` | share of expected actions with an exact tool-name match in the ±3 s pairing window |
| `omniliveact_argument_semantic_pass_rate` | share of tool-name-correct calls whose LLM argument score is ≥ 4 / 5 |

A single action passes only when it satisfies **all three** conditions:
trigger timing within **±2 s**, exact expected tool name, and LLM argument
judge score **≥ 4 / 5**. The scorer is ported from the official
[`omniliveact/scoring.py`](https://github.com/OpenBMB/OmniLiveAct) and
[`judge.py`](https://github.com/OpenBMB/OmniLiveAct) (MIT License): action/call
matching, multi-turn phase windows, chained tools, the schema precheck, and
the grounded-schema argument judge prompt are preserved. Tool-name accuracy
and argument pass rate use the official ±3 s tool-pairing diagnostic
definitions, so tool accuracy can exceed the ±2 s timing accuracy.

The official leaderboard averages **3 independent runs**. Run the task three
times and average the five metrics when comparing published numbers.

The OmniLiveAct dataset is distributed under **CC BY-NC 4.0** (academic,
non-commercial use); the official evaluation code ported by this task is MIT
licensed. Review both upstream licenses before redistribution.

## How it runs

Each task is a directory with `case.json`, `video.mp4`, `audio_16k.wav`, and
1 FPS JPEG frames. `OmniLiveActTask` downloads the pinned Hugging Face snapshot
(`data/**` only) into the Hugging Face cache, or uses a local snapshot via
`OMNILIVEACT_DATA` / `dataset_kwargs.data_root`:

```bash
# Optional: use an already downloaded full dataset snapshot
export OMNILIVEACT_DATA=/path/to/OmniLiveAct_data/data
```

`doc_to_visual` returns the case's `video.mp4` (the streaming wrapper resolves
its parent directory to read `case.json`, the frames, and the audio track).
`doc_to_text` returns the case's per-case `slot_protocol_v1` system prompt
(including tool schemas).

### MiniCPM-o 5.5 streaming wrapper

`minicpm_o_55_duplex` (alias `minicpm_o_55`) implements the official
[`FcDuplex` slot protocol](https://huggingface.co/openbmb/MiniCPM-o-5_5) for
OmniLiveAct:

- every 1 s unit feeds one JPEG frame + one second of 16 kHz audio through
  `streaming_prefill`;
- the spoken slot chooses listen/speak and the non-spoken slot emits
  constrained think/tool-call tokens (`listen_budget=45`,
  `speak_budget=25` by default);
- closed FC spans and `<call:...>` marker recovery are executed in the
  deterministic OmniLiveAct tool sandbox, and tool results are fed back on the
  next unit;
- per-unit listen/speak decisions, tool calls, and final transcripts are
  returned as a JSON result matching the official `result.json` schema.

The argument judge uses lmms-eval's shared `llm_judge` providers. Configure it
through the standard judge environment variables:

```bash
export API_TYPE=openai                         # or another llm_judge provider
export OPENAI_API_KEY=...
export OPENAI_API_BASE=...                     # optional OpenAI-compatible endpoint
export OMNILIVEACT_JUDGE_MODEL=gpt-4.1         # default; also reads JUDGE_MODEL_VERSION / MODEL_VERSION
export OMNILIVEACT_JUDGE_CACHE=/path/to/cache.jsonl  # optional; defaults under HF_HOME
```

Judge calls are cached on disk; a failed judge call raises an error instead of
being scored as zero. The deterministic tool sandbox uses the official replay
contract: matching calls return the annotated `expected_tool_result`, other
schema-valid calls receive a generic success result, and invalid calls return
an error.

### Example

```bash
python -m lmms_eval \
  --model minicpm_o_55_duplex \
  --model_args pretrained=openbmb/MiniCPM-o-5_5,device_map=cuda \
  --tasks omniliveact \
  --batch_size 1 \
  --limit 8
```

The wrapper needs PyTorch, Transformers with `trust_remote_code` support
and `accelerate` (all included in `uv sync` / `pip install -e .`), plus the
MiniCPM-o 5.5 checkpoint and `USE_HUB_KERNELS=0` on offline clusters. On an 8-GPU node, launch one process
per GPU (set `CUDA_VISIBLE_DEVICES` / `RANK` / `WORLD_SIZE` through the
lmms-eval launcher); each rank loads one model instance and the evaluator
shards tasks across ranks. Results from the wrapper can also be saved with
`result_save_dir=/path/to/results` and rescored with the official OmniLiveAct
`evaluate_run.py` for alignment checks.
