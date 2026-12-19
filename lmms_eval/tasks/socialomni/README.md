# SocialOmni

[SocialOmni](https://github.com/MAC-AutoML/SocialOmni) evaluates who said what,
when a participant should speak and how they should respond. Use an audio-video
backend that consumes the **audio track** of the supplied MP4. This task targets
the simple model interface. For Qwen2.5-Omni use `--force_simple`.

| Task | Frozen split | Metric (0–100) |
| --- | ---: | --- |
| `socialomni_who` | 2,000 perception questions | Accuracy, macro F1 over A/B/C/D |
| `socialomni_when` | 200 interaction questions | Accuracy, macro F1 over YES/NO |
| `socialomni_how` | 128 gold positives | Qgold, mean response quality over all gold positives |

The group `socialomni` runs all three. How is generated independently of the
model's When answer. Empty continuations count as zero. Nonempty ones require
three valid scores from {0, 25, 50, 75, 100}. Invalid or missing votes fail the
run. These tasks report independent metrics only. Conditional quality and
coverage that require joining When with How are outside this integration.

## Setup

Install FFmpeg with libx264 and AAC support, including `ffprobe`. Prefixes
without an audio stream fail before inference. From your lmms-eval checkout:

```bash
uv sync --frozen --only-group dev --inexact --python 3.12
git clone https://github.com/MAC-AutoML/SocialOmni.git ../SocialOmni
git -C ../SocialOmni checkout b6a0504463cf56e32b412807b57cb2faa416ca09
export SOCIALOMNI_REPO="$(cd ../SocialOmni && pwd)"
export SOCIALOMNI_MEDIA=/path/to/extracted/SocialOmni
```

Use a trusted checkout. The task executes the reference
[hosted-omni](https://github.com/MAC-AutoML/SocialOmni/tree/b6a0504463cf56e32b412807b57cb2faa416ca09/evaluation/hosted-omni)
scripts in a separate interpreter for the prompt cards, timestamp rules,
audio and video trimming, and judge requests. It reads the frozen arXiv v3
annotations from that checkout. Extract the [media](https://huggingface.co/datasets/alexisty/SocialOmni)
under `level_1/videos/` and `level_2/videos/` inside `SOCIALOMNI_MEDIA`.
Only selected examples need local media.

Who and When run offline. How sends the candidate answer, curated dialogue
context, instruction and reference to three configured judge endpoints.
Copy `$SOCIALOMNI_REPO/evaluation/hosted-omni/judges.example.json` outside
the repositories, set each `base_url` and supply the credential named by
`api_key_env` through your environment. Set `SOCIALOMNI_JUDGES` to the private
JSON path. Keep the standard Gemini 3.8 Flash, Qwen3.8-Omni-Flash and GPT-5.6-Sol
settings. This panel differs from the historical paper panel. Use a private
`SOCIALOMNI_CACHE` directory (default `~/.cache/lmms_eval/socialomni`) for
prefix clips and judge request records.

## Small run

```bash
uv pip install -e . torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 transformers==4.57.3 \
  'qwen-omni-utils[decord]==0.0.9' 'moviepy>=2' librosa==0.11.0 'audioread<4' soundfile
uv run --no-sync python -m lmms_eval --model qwen2_5_omni --force_simple \
  --model_args pretrained=Qwen/Qwen2.5-Omni-7B,attn_implementation=sdpa \
  --tasks socialomni --limit 2 --batch_size 1 --process_docs_parallel 2 --log_samples --output_path ./results
```

Remove `--limit 2` for the full splits. The limit applies per task. Use
`--tasks socialomni_who,socialomni_when` to skip paid judge requests.
The Qwen2.5-Omni simple backend sets `thinker_do_sample=False`, so its text
generation can ignore the task's temperature of 0.3. Treat this command as
an integration check when comparing against hosted results.
