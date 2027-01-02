"""LensVLM image expansion for single-question document tasks."""

import json
import math
import re
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from types import ModuleType
from typing import Any

import torch
from accelerate import Accelerator
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

from lmms_eval.api.instance import GenerationResult, Instance, TokenCounts
from lmms_eval.api.model import lmms
from lmms_eval.api.reasoning import strip_reasoning_tags
from lmms_eval.api.registry import register_model
from lmms_eval.imports import optional_import
from lmms_eval.protocol import ChatMessages


def _load_prompts() -> ModuleType:
    # Importing lensvlm runs its evaluator, which patches Transformers globally.
    # Resolve the standalone prompt module without executing the package initializer.
    package = PathFinder.find_spec("lensvlm")
    spec = PathFinder.find_spec("lensvlm.prompts", package.submodule_search_locations) if package and package.submodule_search_locations else None
    if spec is None or spec.loader is None:
        raise ImportError("Add a checkout of https://github.com/apple-aiml-research/ml-lensvlm to PYTHONPATH. See docs/guides/model_guide.md#lensvlm.")
    prompts = module_from_spec(spec)
    spec.loader.exec_module(prompts)
    return prompts


def _read_page(action: str, page_count: int) -> int | None:
    """Accept only one complete read_page call with a one-based integer index."""
    match = re.fullmatch(r"<tool_call>(.*?)</tool_call>", action, flags=re.DOTALL)
    if not match:
        return None
    try:
        call = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or call.get("name") != "read_page":
        return None
    args = call.get("arguments")
    page = args.get("page") if isinstance(args, dict) else None
    # JSON booleans are also instances of int in Python.
    return page if type(page) is int and 1 <= page <= page_count else None


@register_model("lensvlm")
class LensVLM(lmms):
    """Scan thumbnails, then provide original document images on demand."""

    is_simple = False

    def __init__(
        self,
        pretrained: str = "apple/LensVLM-9B",
        device: str = "cuda",
        device_map: str | None = None,
        dtype: str = "auto",
        batch_size: int | str = 1,
        compression: float = 10,
        max_turns: int = 6,
        max_pixels: int = 4194304,
    ) -> None:
        super().__init__()
        self.batch_size = int(batch_size)
        if self.batch_size != 1:
            raise ValueError("LensVLM requires --batch_size 1")
        if compression < 1 or not math.isfinite(compression):
            raise ValueError("compression must be a finite pixel-area ratio >= 1")
        if max_turns < 1 or max_pixels < 1:
            raise ValueError("max_turns and max_pixels must be positive")
        self.scale = 1 / math.sqrt(compression)
        self.max_turns = max_turns

        self.prompts = _load_prompts()
        model_cls, available = optional_import("transformers", "Qwen3_5ForConditionalGeneration")
        if not available:
            raise ImportError("LensVLM requires Transformers with Qwen3.5 support. Run uv sync with the repository lockfile.")

        self.accelerator = Accelerator()
        self._rank = self.accelerator.process_index
        self._world_size = self.accelerator.num_processes
        placement = self.accelerator.device if self.world_size > 1 else device_map or device
        self.processor = AutoProcessor.from_pretrained(pretrained, min_pixels=1, max_pixels=max_pixels)
        self.tokenizer = self.processor.tokenizer
        self.model = model_cls.from_pretrained(pretrained, dtype=dtype, device_map=placement).eval()
        self.device = self.model.device

        # The checkpoint has two end-of-sequence tokens. Also stop immediately
        # after a complete tool call so the model cannot supply its own reply.
        eos = self.model.generation_config.eos_token_id
        self.stop_ids = [*(eos if isinstance(eos, list) else [eos]), self.tokenizer.convert_tokens_to_ids("</tool_call>")]

    def _document(self, chat: ChatMessages) -> tuple[list[dict], list[Image.Image]]:
        if len(chat.messages) != 1 or chat.messages[0].role != "user":
            raise ValueError("LensVLM expects one user turn with document images and a question")
        pages, videos, audios = chat.extract_media()
        question = "\n".join(part.text for part in chat.messages[0].content if part.type == "text").strip()
        if videos or audios or not pages or not question or not all(isinstance(page, Image.Image) for page in pages):
            raise ValueError("LensVLM requires PIL page images and a nonempty question")

        # The paper's native-document compression ratio is measured in pixels.
        content = []
        for page in pages:
            size = (max(1, round(page.width * self.scale)), max(1, round(page.height * self.scale)))
            content.append({"type": "image", "image": page.resize(size, Image.Resampling.LANCZOS)})
        # The structured parts above replace the prompt builder's <image> tags.
        content.append({"type": "text", "text": self.prompts.build_user_prompt(question, 0).strip()})
        return [{"role": "system", "content": self.prompts.SYSTEM_PROMPT_IMAGE_ZOOM}, {"role": "user", "content": content}], pages

    @torch.inference_mode()
    def _infer_one(self, chat: ChatMessages, gen_kwargs: dict[str, Any]) -> GenerationResult:
        messages, pages = self._document(chat)
        kwargs = {key: gen_kwargs[key] for key in ("max_new_tokens", "num_beams") if key in gen_kwargs}
        kwargs.setdefault("max_new_tokens", 2048)
        temperature = gen_kwargs.get("temperature", 0)
        kwargs["do_sample"] = gen_kwargs.get("do_sample", temperature > 0)
        if kwargs["do_sample"]:
            kwargs.update({key: gen_kwargs[key] for key in ("temperature", "top_p", "top_k") if gen_kwargs.get(key) is not None})

        counts = TokenCounts(input_tokens=0, output_tokens=0)
        for turn in range(self.max_turns):
            inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(self.device)
            prompt_length = inputs["input_ids"].shape[-1]
            tokens = self.model.generate(**inputs, eos_token_id=self.stop_ids, use_cache=True, **kwargs)[0, prompt_length:]
            counts.input_tokens += prompt_length
            counts.output_tokens += len(tokens)
            response = self.processor.decode(tokens, skip_special_tokens=True).strip()
            # The template pre-fills <think>. A truncated reasoning block is
            # neither an answer nor an instruction to expand a page.
            if "</think>" not in response and len(tokens) >= kwargs["max_new_tokens"]:
                break
            # A second reasoning block can end at EOS before its closing tag.
            if response.rfind("<think>") > response.rfind("</think>"):
                response = response.rsplit("<think>", 1)[0]
            action = strip_reasoning_tags(response, [["<think>", "</think>"]])
            if "<tool_call>" not in action:
                answers = re.findall(r"<answer>(.*?)</answer>", action, flags=re.DOTALL)
                answer = answers[-1] if answers else action
                until = gen_kwargs.get("until") or []
                for stop in [until] if isinstance(until, str) else until:
                    if stop:
                        answer = answer.partition(stop)[0]
                return GenerationResult(answer.strip(), counts)

            number = _read_page(action, len(pages))
            if number is None or turn + 1 == self.max_turns:
                break
            eval_logger.debug("LensVLM expanding page {} of {}", number, len(pages))
            messages.append({"role": "assistant", "content": response})
            content = [
                {"type": "text", "text": f"<tool_response>\nHigh-resolution image of Page {number}:\n"},
                {"type": "image", "image": pages[number - 1]},
                {"type": "text", "text": "\n</tool_response>"},
            ]
            messages.append({"role": "user", "content": content})

        eval_logger.warning("LensVLM produced no final answer after {} turn(s)", turn + 1)
        return GenerationResult("", counts)

    def generate_until(self, requests: list[Instance]) -> list[GenerationResult]:
        """Answer each document in order and count tokens across all model calls."""
        results = []
        for request in tqdm(requests, disable=self.rank != 0, desc="Model Responding"):
            context, doc_to_messages, gen_kwargs, doc_id, task, split = request.args
            doc = self.task_dict[task][split][doc_id]
            result = self._infer_one(ChatMessages(messages=doc_to_messages(doc)), gen_kwargs)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), result.text)
            results.append(result)
        return results

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        """Only document generation is supported."""
        raise NotImplementedError("LensVLM does not support loglikelihood")

    def generate_until_multi_round(self, requests: list[Instance]) -> list[str]:
        """Page expansions are internal to each single-question request."""
        raise NotImplementedError("LensVLM does not support multi-round tasks")
