# Checking audio in a WorldQA run

Some [WorldQA](https://zhangyuanhan-ai.github.io/WorldQA/) questions use auditory clues. To investigate missing sound, pick the `video_idx` for one question and inspect the same MP4 that the evaluation used. The [task helper](../../lmms_eval/tasks/worldqa/utils.py) returns the path to `<video_idx>.mp4` (or `.MP4`) under the task's cached `videos` directory.

List the audio streams with FFprobe, replacing `sample.mp4` with that path:

```sh
ffprobe -v error -select_streams a -show_entries stream=index,codec_name,channels,sample_rate -of json "sample.mp4"
```

A successful command with an empty `streams` array means the container has no audio track. If the array has an entry, measure the decoded samples of the first audio track:

```sh
ffmpeg -hide_banner -nostats -i "sample.mp4" -map 0:a:0 -af astats -f null -
```

Under `Overall`, check `Number of samples` and `Peak level dB`. With a positive sample count, a peak of `-inf` means every decoded sample was zero. A finite peak indicates some nonzero audio. For multiple tracks, repeat with `0:a:1` and subsequent audio track indices.

The task passes the file path to the selected model. For example, the [Video-LLaVA adapter](../../lmms_eval/models/simple/video_llava.py) reads video frames and sends them to its processor with the text prompt. Audio in the container alone does not establish that a backend used it. When reporting a discrepancy, include the dataset revision, `video_idx`, stream and peak results, model/backend, model arguments, and lmms-eval commit.
