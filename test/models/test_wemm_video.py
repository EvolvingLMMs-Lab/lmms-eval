"""CPU tests for the WeMM-Video chat adapter without downloading weights."""

import os
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import torch
from transformers import BatchFeature

from lmms_eval.api.instance import Instance
from lmms_eval.api.task import TaskConfig
from lmms_eval.models import get_model, get_model_manifest
from lmms_eval.models.chat import wemm_video
from lmms_eval.protocol import ChatMessages
from test.models.test_video_interval import RATE, _audio, _colors, _write_av_video


class TestWeMMVideo(unittest.TestCase):
    def make_model(self, **kwargs: Any) -> wemm_video.WeMM_Video:
        accelerator = mock.Mock(num_processes=1, process_index=0)
        accelerator.unwrap_model.side_effect = lambda model: model
        backend = mock.Mock(device=torch.device("cpu"), dtype=torch.float32)
        backend.eval.return_value = backend
        self.processor_loader = mock.Mock()
        self.model_loader = mock.Mock()
        self.model_loader.from_pretrained.return_value = backend
        with mock.patch.multiple(
            wemm_video,
            Accelerator=mock.Mock(return_value=accelerator),
            AutoProcessor=self.processor_loader,
            AutoModelForImageTextToText=self.model_loader,
            _has_image_text_to_text=True,
        ):
            return wemm_video.WeMM_Video(**kwargs)

    def test_registry_resolves_chat_only(self) -> None:
        manifest = get_model_manifest("wemm_video")
        self.assertEqual(manifest.chat_class_path, "lmms_eval.models.chat.wemm_video.WeMM_Video")
        self.assertIsNone(manifest.simple_class_path)
        self.assertIs(get_model("wemm_video"), wemm_video.WeMM_Video)
        self.assertFalse(wemm_video.WeMM_Video.is_simple)

    def test_processor_and_model_share_checkpoint_and_revision(self) -> None:
        self.make_model(revision="test-revision")
        for loader in (self.processor_loader, self.model_loader):
            call = loader.from_pretrained.call_args
            self.assertEqual(call.args, ("tencent/WeMM-Video-9B",))
            self.assertEqual(call.kwargs["revision"], "test-revision")
            self.assertTrue(call.kwargs["trust_remote_code"])

    def test_rejects_batched_conversations(self) -> None:
        with self.assertRaisesRegex(ValueError, "batch_size=1"):
            self.make_model(batch_size=2)

    def test_instruct_defaults_to_greedy_even_with_task_sampling(self) -> None:
        model = self.make_model()
        task = {"do_sample": True, "temperature": 0.8, "top_p": 0.9, "num_beams": 3, "presence_penalty": 1.5, "max_new_tokens": 16}
        kwargs = model._build_generate_kwargs(task, BatchFeature())
        self.assertEqual(kwargs, {"use_cache": True, "max_new_tokens": 65536, "do_sample": False, "num_beams": 1})

    def test_thinking_sampling_by_modality(self) -> None:
        model = self.make_model(enable_thinking=True)
        cases = [(("video",), 0.6), (("audio",), 0.9), (("image",), 1.0), ((), 1.0), (("video_audio",), 0.6)]
        for kinds, temperature in cases:
            with self.subTest(kinds=kinds):
                inputs = SimpleNamespace(input_ids=torch.tensor([[1, 2]]), media_metadata=[{"type": kind} for kind in kinds])
                kwargs = model._build_generate_kwargs({"do_sample": False, "temperature": 0}, inputs)
                self.assertTrue(kwargs["do_sample"])
                self.assertEqual(kwargs["temperature"], temperature)
                self.assertEqual(kwargs["top_p"], 0.95)
                self.assertEqual(kwargs["top_k"], 20)
                self.assertEqual(kwargs["repetition_penalty"], 1.0)
                self.assertEqual(kwargs["logits_processor"][0].penalty, 1.5)
                self.assertNotIn("presence_penalty", kwargs)

    def test_presence_penalty_counts_only_distinct_generated_tokens(self) -> None:
        model = self.make_model(enable_thinking=True)
        inputs = SimpleNamespace(input_ids=torch.tensor([[1, 2]]), media_metadata=[])
        processors = model._build_generate_kwargs({}, inputs)["logits_processor"]
        scores = processors(torch.tensor([[1, 2, 2, 3, 3]]), torch.zeros(1, 5))
        torch.testing.assert_close(scores, torch.tensor([[0.0, 0.0, -1.5, -1.5, 0.0]]))

    def test_task_overrides_keep_model_token_budget(self) -> None:
        model = self.make_model(use_model_defaults=False, max_new_tokens=128)
        task = {"do_sample": True, "temperature": 0.4, "top_k": 8, "max_new_tokens": 16, "until": ["END"]}
        kwargs = model._build_generate_kwargs(task, BatchFeature())
        self.assertEqual(kwargs, {"use_cache": True, "max_new_tokens": 128, "do_sample": True, "temperature": 0.4, "top_k": 8})

    def test_video_soundtrack_and_thinking_are_independent(self) -> None:
        messages = ChatMessages(messages=[{"role": "user", "content": [{"type": "video", "url": "clip.mp4"}]}])
        cases = [
            ({}, True, False),
            ({"enable_thinking": True}, True, True),
            ({"use_audio": False}, False, False),
            ({"use_audio": False, "enable_thinking": True}, False, True),
        ]
        for options, audio, thinking in cases:
            with self.subTest(options=options):
                model = self.make_model(**options)
                model._apply_chat_template(messages)
                call = model.processor.apply_chat_template.call_args
                self.assertEqual(call.args[0][-1]["content"], [{"type": "video", "video": "clip.mp4"}])
                self.assertEqual(call.kwargs["use_audio_in_video"], audio)
                self.assertEqual(call.kwargs["enable_thinking"], thinking)

    def test_video_intervals_preserve_frames_and_audio(self) -> None:
        model = self.make_model()
        with TemporaryDirectory() as directory:
            path = os.path.join(directory, "source.mkv")
            _write_av_video(path)
            source, _ = _audio(path)
            bounds = [(2, 4), (None, 1), (5, None)]
            videos = [{"type": "video", "url": path, "start_time": start, "end_time": end} for start, end in bounds]
            messages = ChatMessages(messages=[{"role": "user", "content": videos}])
            clips = []

            def inspect_clips(conversation: list[dict], **kwargs: Any) -> BatchFeature:
                self.assertTrue(kwargs["use_audio_in_video"])
                for item, (start, end) in zip(conversation[-1]["content"], bounds, strict=True):
                    clip = item["video"]
                    clips.append(clip)
                    self.assertEqual(item, {"type": "video", "video": clip})
                    self.assertEqual(_colors(clip, None, None), _colors(path, start, end))
                    audio, rate = _audio(clip)
                    self.assertEqual(rate, RATE)
                    np.testing.assert_array_equal(audio, source[:, (start or 0) * RATE : None if end is None else end * RATE])
                return BatchFeature()

            model.processor.apply_chat_template.side_effect = inspect_clips
            model._apply_chat_template(messages)
            self.assertEqual(len(clips), len(bounds))
            self.assertFalse(any(os.path.exists(clip) for clip in clips))

    def test_rejects_reversed_video_interval(self) -> None:
        model = self.make_model()
        video = {"type": "video", "url": "clip.mp4", "start_time": 4.0, "end_time": 1.0}
        messages = ChatMessages(messages=[{"role": "user", "content": [video]}])
        with self.assertRaisesRegex(ValueError, "Invalid video interval"):
            model._apply_chat_template(messages)
        model.processor.apply_chat_template.assert_not_called()

    def test_standalone_audio_survives_disabled_video_soundtrack(self) -> None:
        model = self.make_model(use_audio=False)
        audio = {"array": np.array([[0, 1, 0], [1, 1, -1]]), "sampling_rate": 16000}
        for kind in ("audio", "video"):
            with self.subTest(kind=kind):
                messages = ChatMessages(messages=[{"role": "user", "content": [{"type": kind, "url": audio}]}])
                model._apply_chat_template(messages)
                item = model.processor.apply_chat_template.call_args.args[0][-1]["content"][0]
                self.assertEqual(item["type"], "audio")
                waveform, rate = item["audio"]
                self.assertEqual(rate, 16000)
                np.testing.assert_allclose(waveform, [0.5, 1.0, -0.5])

    def test_generate_until_decodes_only_completion_and_caches_final_answer(self) -> None:
        model = self.make_model(enable_thinking=True)
        model.cache_hook = mock.Mock()
        model.task_dict = {"task": {"test": [{"question": "Which option?"}]}}
        inputs = BatchFeature({"input_ids": torch.tensor([[1, 2]])})
        inputs.media_metadata = []
        model.processor.apply_chat_template.return_value = inputs
        model.model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
        reply = "<think>discard <stop></think> Step 1.\n\nStep 2.\nAnswer: B"
        model.tokenizer.decode.side_effect = ["<think>discard <stop></think> B<stop> extra", reply, reply]
        messages = mock.Mock(return_value=[{"role": "user", "content": [{"type": "text", "text": "Which option?"}]}])
        implicit = TaskConfig(generation_kwargs={}).generation_kwargs
        tasks = [{"until": "<stop>"}, implicit, {**implicit, "until": ["\n\n"]}]
        requests = [Instance("generate_until", ("question", messages, task, 0, "task", "test"), idx=0, metadata={"task": "task", "doc_id": 0, "repeats": 1}) for task in tasks]

        expected = ["B", "Step 1.\n\nStep 2.\nAnswer: B", "Step 1."]
        self.assertEqual(model.generate_until(requests), expected)
        self.assertEqual(model.tokenizer.decode.call_args.args[0].tolist(), [3, 4])
        self.assertEqual(model.cache_hook.add_partial.call_args_list, [mock.call("generate_until", ("question", task), answer) for task, answer in zip(tasks, expected)])


if __name__ == "__main__":
    unittest.main()
