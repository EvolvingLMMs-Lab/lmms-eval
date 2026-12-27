import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from lmms_eval.tasks.longvideobench import utils


def _make_doc(duration, offset):
    return {
        "question": "Question?",
        "duration": duration,
        "starting_timestamp_for_subtitles": offset,
        "subtitle_path": "subs.json",
        "video_path": "video.mp4",
        **{f"option{i}": str(i) for i in range(5)},
    }


class LongVideoBenchTimingTest(unittest.TestCase):
    def test_fractional_duration_below_frame_cap(self):
        # A 3.5 s clip at 25 fps yields three frames, with a stride of 29.
        with TemporaryDirectory() as tmp:
            doc = _make_doc(duration=3.5, offset=10)
            cue = {"start": "00:00:12.100", "end": "00:00:13.100", "line": "CUE"}
            (Path(tmp) / "subs.json").write_text(json.dumps([cue]), encoding="utf-8")
            kwargs = {"pre_prompt": "", "post_prompt": ""}
            decoder = Mock()
            decoder.VideoReader.return_value.get_avg_fps.return_value = 25
            with patch.object(utils, "_resolve_dataset_dir", return_value=(tmp, {})), patch.object(utils, "import_decord", return_value=decoder):
                self.assertTrue(utils.longvideobench_doc_to_text(doc, kwargs).startswith("Question?"))
                decoder.VideoReader.assert_not_called()
                kwargs["insert_interleave_subtitles"] = True
                for _ in range(2):
                    prompt = utils.longvideobench_doc_to_text(doc, kwargs)
                    self.assertEqual(prompt.split("Question?")[0].splitlines(), ["<image>"] * 3 + ["CUE"])
                decoder.VideoReader.assert_called_once()

    def test_interleaving_uses_decoded_indices(self):
        with TemporaryDirectory() as tmp:
            doc = _make_doc(duration=60, offset=0)
            kwargs = {"insert_interleave_subtitles": True, "pre_prompt": "", "post_prompt": ""}
            reader = Mock()
            reader.get_avg_fps.return_value = 25
            reader.get_batch.return_value.asnumpy.return_value = np.zeros((16, 2, 2, 3), dtype=np.uint8)
            decoder = Mock()
            decoder.VideoReader.return_value = reader
            with patch.object(utils, "_resolve_dataset_dir", return_value=(tmp, {})), patch.object(utils, "import_decord", return_value=decoder):
                # 1500 frames at 25 fps, stride 93. Last frame is at 55.80 s, not 56.25 s.
                for start, end, position in [(55.1, 56.1, 15), (56.0, 57.1, None), (55.2, 56.8, 16), (55.0, 57.5, 16)]:
                    with self.subTest(start=start):
                        cue = {"timestamp": [start, end], "text": "CUE"}
                        (Path(tmp) / "subs.json").write_text(json.dumps([cue]), encoding="utf-8")
                        prompt = utils.longvideobench_doc_to_text(doc, kwargs)
                        expected = ["<image>"] * 16
                        if position is not None:
                            expected.insert(position, "CUE")
                        self.assertEqual(prompt.split("Question?")[0].splitlines(), expected)
                images = utils.longvideobench_doc_to_visual_i(doc)
                reader.get_batch.assert_called_once_with([93 * i for i in range(16)])
                self.assertEqual(len(images), 16)

    def test_ntsc_fps_clip_and_sub_second_clip(self):
        # 46 s at 29.97 fps: 1378 frames, stride 86. Frame 15 is at 43.04 s, not 43.125 s.
        with TemporaryDirectory() as tmp:
            kwargs = {"insert_interleave_subtitles": True, "pre_prompt": "", "post_prompt": ""}
            decoder = Mock()
            decoder.VideoReader.return_value.get_avg_fps.return_value = 29.97
            cue = {"timestamp": [42.58, 43.58], "text": "CUE"}
            (Path(tmp) / "subs.json").write_text(json.dumps([cue]), encoding="utf-8")
            with patch.object(utils, "_resolve_dataset_dir", return_value=(tmp, {})), patch.object(utils, "import_decord", return_value=decoder):
                prompt = utils.longvideobench_doc_to_text(_make_doc(duration=46, offset=0), kwargs)
                self.assertEqual(prompt.split("Question?")[0].splitlines(), ["<image>"] * 16 + ["CUE"])
                # A clip shorter than one second has no frames, so the prompt has no images or cues.
                prompt = utils.longvideobench_doc_to_text(_make_doc(duration=0.5, offset=0), kwargs)
                self.assertEqual(prompt.split("Question?")[0].strip(), "")
