"""Hugging Face chat adapter for WeMM-Video with the release WeMMProcessor."""

from contextlib import ExitStack
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from tqdm import tqdm
from transformers import AutoProcessor, BatchFeature, LogitsProcessor, LogitsProcessorList, PretrainedConfig, PreTrainedTokenizerBase

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.reasoning import strip_reasoning_tags
from lmms_eval.api.registry import register_model
from lmms_eval.imports import optional_import
from lmms_eval.protocol import ChatMessages

AutoModelForImageTextToText, _has_image_text_to_text = optional_import("transformers", "AutoModelForImageTextToText")


class _PresencePenalty(LogitsProcessor):
    """Apply a presence penalty once per distinct completion token."""

    def __init__(self, penalty: float, prompt_length: int) -> None:
        self.penalty = penalty
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = input_ids[:, self.prompt_length :]
        return scores.scatter(1, generated, scores.gather(1, generated) - self.penalty)


@register_model("wemm_video")
class WeMM_Video(lmms):
    """Hugging Face chat adapter for the WeMM-Video model family.

    Set pretrained to tencent/WeMM-Video-2B, tencent/WeMM-Video-4B,
    tencent/WeMM-Video-9B (default), or tencent/WeMM-Video-35BA3B.
    See https://github.com/Tencent/WeMM-Video for setup instructions.

    Set enable_thinking=True for reasoning and use_audio=False for silent video.
    Standalone audio is independent of the video soundtrack setting. The release
    processor handles one conversation at a time. When a task specifies a
    start or end time in seconds, the adapter clips the video and its audio
    together before passing the file to the processor.

    Instruct uses greedy decoding by default. Thinking uses the model card's
    sampling settings for each modality. Set use_model_defaults=False to use
    task or CLI decoding settings. Set max_new_tokens in model_args to change
    the output budget for either mode.
    """

    is_simple = False

    # Greedy decoding settings used for Instruct evaluation.
    INSTRUCT_DEFAULT_GEN_KWARGS = {"do_sample": False, "num_beams": 1}

    THINKING_DEFAULT_GEN_KWARGS = {
        "do_sample": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    }

    def __init__(
        self,
        pretrained: str = "tencent/WeMM-Video-9B",
        revision: str = "main",
        device: str = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Union[int, str] = 1,
        use_cache: bool = True,
        attn_implementation: str = "sdpa",
        use_audio: bool = True,
        enable_thinking: bool = False,
        use_model_defaults: bool = True,
        max_new_tokens: int = 65536,
        fps: float = 2.0,
        nframes: Optional[int] = None,
        min_frames: int = 4,
        max_frames: int = 768,
        min_pixels: int = 4096,
        max_pixels: Optional[int] = None,
        total_pixels: int = 61440000,
        system_prompt: Optional[str] = "You are a helpful assistant.",
    ) -> None:
        super().__init__()
        if not _has_image_text_to_text:
            raise ImportError("WeMM-Video requires a Transformers version with AutoModelForImageTextToText. See the model card for setup instructions.")
        if int(batch_size) != 1:
            raise ValueError("WeMMProcessor supports one conversation at a time. Use batch_size=1.")
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self.use_audio = use_audio
        self.enable_thinking = enable_thinking
        self.use_model_defaults = use_model_defaults
        self.max_new_tokens = max_new_tokens
        self.system_prompt = self._resolve_system_prompt(system_prompt) if system_prompt else None
        self.video_kwargs = {
            "fps": fps,
            "nframes": nframes,
            "min_frames": min_frames,
            "max_frames": max_frames,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "total_pixels": total_pixels,
        }

        self.accelerator = Accelerator()
        self._rank = self.accelerator.process_index
        self._world_size = self.accelerator.num_processes
        self.device_map = device_map or device
        if self.world_size > 1:
            if self.accelerator.distributed_type != DistributedType.MULTI_GPU:
                raise ValueError("WeMM-Video distributed inference requires MULTI_GPU.")
            self.device_map = f"cuda:{self.accelerator.local_process_index}"

        self.processor = AutoProcessor.from_pretrained(pretrained, revision=revision, trust_remote_code=True)
        self._model = AutoModelForImageTextToText.from_pretrained(
            pretrained,
            revision=revision,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map=self.device_map,
            attn_implementation=attn_implementation,
        ).eval()
        self._device = self._model.device
        self._config = self._model.config
        if self.world_size > 1:
            self._model = self.accelerator.prepare_model(self._model, evaluation_mode=True)

    @property
    def config(self) -> PretrainedConfig:
        return self._config

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self.processor.tokenizer

    @property
    def model(self) -> torch.nn.Module:
        return self.accelerator.unwrap_model(self._model)

    @property
    def eot_token_id(self) -> int:
        return self.tokenizer.eos_token_id

    @property
    def batch_size(self) -> int:
        return self.batch_size_per_gpu

    @property
    def device(self) -> torch.device:
        return self._device

    def _apply_chat_template(self, chat_messages: ChatMessages) -> BatchFeature:
        messages = chat_messages.to_hf_messages()
        if self.system_prompt and not any(message["role"] == "system" for message in messages):
            self._apply_system_prompt(messages, self.system_prompt)

        with ExitStack() as files:
            for message in messages:
                for item in message["content"]:
                    # The automatic chat conversion labels untyped dataset dicts as video.
                    video = item.get("video")
                    if item["type"] == "video" and isinstance(video, dict) and "array" in video and "sampling_rate" in video:
                        item.update(type="audio", audio=item.pop("video"))
                    elif item["type"] == "video" and ("video_start" in item or "video_end" in item):
                        # WeMMProcessor decodes the whole file, so clip both streams before tokenization.
                        from lmms_eval.models.chat.huggingface import _processor_video

                        item["video"] = _processor_video(item, files)
                        item.pop("video_start", None)
                        item.pop("video_end", None)
                    if item["type"] != "audio":
                        continue
                    audio = item["audio"]
                    if hasattr(audio, "get_all_samples"):
                        samples = audio.get_all_samples()
                        item["audio"] = (samples.data.float().mean(dim=0).cpu().numpy(), samples.sample_rate)
                    elif isinstance(audio, dict) and "array" in audio:
                        waveform = np.asarray(audio["array"], dtype=np.float32)
                        if waveform.ndim == 2:
                            waveform = waveform.mean(axis=0 if waveform.shape[0] < waveform.shape[1] else 1)
                        item["audio"] = (waveform, audio["sampling_rate"])

            return self.processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
                use_audio_in_video=self.use_audio,
                **self.video_kwargs,
            )

    def _build_generate_kwargs(self, gen_kwargs: dict, inputs: BatchFeature) -> dict:
        kwargs = {"use_cache": self.use_cache, "max_new_tokens": self.max_new_tokens}
        if not self.use_model_defaults:
            for key in (*self.THINKING_DEFAULT_GEN_KWARGS, "num_beams", "min_p"):
                if gen_kwargs.get(key) is not None:
                    kwargs[key] = gen_kwargs[key]
        elif self.enable_thinking:
            kwargs.update(self.THINKING_DEFAULT_GEN_KWARGS)
            kinds = {item["type"] for item in inputs.media_metadata}
            if kinds == {"audio"}:
                kwargs["temperature"] = 0.9
            elif kinds.isdisjoint({"video", "video_audio"}):
                kwargs["temperature"] = 1.0
        else:
            kwargs.update(self.INSTRUCT_DEFAULT_GEN_KWARGS)
        penalty = kwargs.pop("presence_penalty", 0.0)
        if penalty:
            kwargs["logits_processor"] = LogitsProcessorList([_PresencePenalty(penalty, inputs.input_ids.shape[1])])
        return kwargs

    @torch.inference_mode()
    def generate_until(self, requests: List[Instance]) -> List[str]:
        """Generate one answer per request in the original request order."""
        results = []
        model = self.model
        for request in tqdm(requests, disable=self.rank != 0, desc="Model Responding"):
            context, doc_to_messages, gen_kwargs, doc_id, task, split = request.args
            doc = self.task_dict[task][split][doc_id]
            messages = ChatMessages(messages=doc_to_messages(doc))
            inputs = self._apply_chat_template(messages).to(device=self.device, dtype=model.dtype)
            output = model.generate(**inputs, **self._build_generate_kwargs(gen_kwargs, inputs))
            answer = self.tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            del inputs, output
            if self.enable_thinking:
                answer = strip_reasoning_tags(answer, [["<think>", "</think>"]])
            until = gen_kwargs.get("until") or []
            if isinstance(until, str):
                until = [until]
            for term in until:
                if term:
                    answer = answer.split(term, 1)[0]
            results.append(answer)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), answer)
        return results

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        """Likelihood scoring is unsupported."""
        raise NotImplementedError("WeMM-Video supports generate_until tasks only.")

    def generate_until_multi_round(self, requests: List[Instance]) -> List[str]:
        """Multi-round generation is unsupported."""
        raise NotImplementedError("WeMM-Video supports generate_until tasks only.")
