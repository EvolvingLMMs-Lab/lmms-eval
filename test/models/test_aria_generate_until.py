"""Aria.generate_until: text-only requests, unreadable videos, failed generation, <image> markers
and the task's max_new_tokens. The processor and model are mocks, so no weights are downloaded."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from lmms_eval.models.simple.aria import Aria


def _request(context, visual, doc_id, gen_kwargs=None):
    return SimpleNamespace(args=(context, dict(gen_kwargs or {"until": ["\n"]}), lambda doc: doc, doc_id, "demo", "test"))


def _make_aria(docs, generate=None):
    instance = Aria.__new__(Aria)
    tokenizer = MagicMock()
    tokenizer.encode.side_effect = lambda text, add_special_tokens=False: list(range(len(text)))

    processor = MagicMock()
    processor.tokenizer = tokenizer
    processor.apply_chat_template.side_effect = lambda messages, add_generation_prompt: repr(messages[0]["content"])
    processor.calls = []

    def process(text=None, images=None, return_tensors=None, **kwargs):
        processor.calls.append({"text": text, "images": images})
        inputs = {"input_ids": torch.zeros((1, 3), dtype=torch.long), "attention_mask": torch.ones((1, 3), dtype=torch.long)}
        if images:
            inputs["pixel_values"] = torch.zeros((len(images), 3, 4, 4))
        return inputs

    processor.side_effect = process
    processor.decode.side_effect = lambda ids, skip_special_tokens=True: f"answer-{int(ids[0])}"

    model = MagicMock()
    model.dtype = torch.bfloat16
    model.generate.side_effect = generate or (lambda **kwargs: torch.tensor([[0, 0, 0, kwargs["input_ids"].shape[1] + len(processor.calls)]]))

    instance._tokenizer = tokenizer
    instance._image_processor = processor
    instance._model = model
    instance._device = "cpu"
    instance._rank = 0
    instance.batch_size_per_gpu = 1
    instance.max_frames_num = 4
    instance.accelerator = SimpleNamespace(is_main_process=False, unwrap_model=lambda m: m)
    instance.cache_hook = MagicMock()
    instance.task_dict = {"demo": {"test": docs}}
    return instance


class TestAriaGenerateUntil(unittest.TestCase):
    def test_text_only_request_is_answered_without_images(self):
        aria = _make_aria([[]])
        results = aria.generate_until([_request("What is 2 + 2?", [], 0)])
        self.assertEqual(len(results), 1)
        call = aria._image_processor.calls[0]
        self.assertIsNone(call["images"])
        self.assertIn("What is 2 + 2?", call["text"])

    def test_unreadable_video_gives_one_empty_answer_and_the_run_continues(self):
        image = Image.new("RGB", (8, 8))
        aria = _make_aria([["missing.mp4"], [image]])
        aria.load_video = MagicMock(side_effect=RuntimeError("cannot open"))
        results = aria.generate_until([_request("video?", None, 0), _request("image?", None, 1)])
        self.assertEqual(results[0], "")
        self.assertEqual(len(results), 2)
        self.assertEqual(len(aria._image_processor.calls), 1)  # the video request never reaches the processor

    def test_failed_generation_does_not_reuse_the_previous_answer(self):
        image = Image.new("RGB", (8, 8))
        calls = {"n": 0}

        def generate(**kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise torch.cuda.OutOfMemoryError("out of memory")
            return torch.tensor([[0, 0, 0, 7]])

        aria = _make_aria([[image], [image]], generate=generate)
        # Same context length, so the collator keeps the request order
        results = aria.generate_until([_request("first ?", None, 0), _request("second?", None, 1)])
        self.assertEqual(results, ["answer-7", ""])

    def test_images_are_placed_at_their_markers(self):
        red, blue = Image.new("RGB", (8, 8), "red"), Image.new("RGB", (8, 8), "blue")
        aria = _make_aria([[red, blue]])
        aria.generate_until([_request("Left <image> right <image> which is red?", None, 0)])
        content = aria._image_processor.apply_chat_template.call_args[0][0][0]["content"]
        self.assertEqual(
            [part["type"] for part in content],
            ["text", "image", "text", "image", "text"],
        )
        self.assertNotIn("<image>", "".join(part["text"] or "" for part in content))

    def test_task_max_new_tokens_is_kept(self):
        image = Image.new("RGB", (8, 8))
        aria = _make_aria([[image], [image]])
        aria.generate_until([_request("short?", None, 0, {"until": ["\n"], "max_new_tokens": 16}), _request("long?", None, 1, {"until": ["\n"]})])
        budgets = sorted(call.kwargs["max_new_tokens"] for call in aria._model.generate.call_args_list)
        self.assertEqual(budgets, [16, 1024])

    def test_processor_is_loaded_without_remote_code(self):
        # The hub config points to processor code that the checkpoint repo no longer ships
        module = "lmms_eval.models.simple.aria"
        with patch(f"{module}.AriaForConditionalGeneration") as model, patch(f"{module}.AriaProcessor") as processor, patch(f"{module}.Accelerator") as accelerator:
            accelerator.return_value = SimpleNamespace(num_processes=1)
            Aria(pretrained="rhymes-ai/Aria", device="cpu")
        model.from_pretrained.assert_called_once()
        self.assertFalse(processor.from_pretrained.call_args.kwargs.get("trust_remote_code", False))


if __name__ == "__main__":
    unittest.main()
