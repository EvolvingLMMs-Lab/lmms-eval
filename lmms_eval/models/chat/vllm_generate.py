import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoProcessor

from lmms_eval.api.instance import GenerationResult, Instance, TokenCounts
from lmms_eval.api.registry import register_model
from lmms_eval.api.stopping import truncate_at_stop
from lmms_eval.imports import optional_import
from lmms_eval.models.chat.vllm import VLLM as VLLMChat
from lmms_eval.models.model_utils.gen_metrics import log_metrics
from lmms_eval.protocol import ChatMessages

LLM, _ = optional_import("vllm", "LLM")
SamplingParams, _ = optional_import("vllm", "SamplingParams")
fetch_video, _ = optional_import("qwen_vl_utils", "fetch_video")
process_vision_info, _ = optional_import("qwen_vl_utils", "process_vision_info")

WORKERS = int(os.getenv("WORKERS", "32"))


def _as_uint8_thwc(frames):
    """Normalize decoded frames to uint8 (T, H, W, C), the layout vLLM's own decoders emit.

    qwen_vl_utils.fetch_video returns float32 (T, C, H, W). Repro:
    lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct on nextqa_mc_test hits
    Image.fromarray(frame) in vllm's LlavaOnevision2 processor, which requires
    uint8 channels-last; same underlying mismatch also reproduces on
    google/gemma-4-12B-it-qat-w4a16-ct.
    """
    if isinstance(frames, torch.Tensor):
        frames = frames.cpu().numpy()
    frames = np.asarray(frames)
    if frames.ndim != 4:
        raise ValueError(f"Expected 4-D video frames (T, C, H, W) or (T, H, W, C), got shape {frames.shape}")
    if frames.shape[1] in (1, 3, 4) and frames.shape[-1] not in (1, 3, 4):
        frames = frames.transpose(0, 2, 3, 1)
    if frames.dtype != np.uint8:
        frames = np.clip(np.rint(frames), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frames)


@register_model("vllm_generate")
class VLLMGenerate(VLLMChat):
    """
    Different from .chat, use generate method instead of chat method.
    The input is a list of vllm inputs, and the output is a list of responses.
    The vllm inputs are a list of dictionaries, each dictionary contains the following keys:
    - prompt: the prompt to the model
    - multi_modal_data: the multi-modal data to the model
    - mm_processor_kwargs: the multi-modal processor kwargs to the model
    The vllm inputs are built from the Instance.
    The responses are a list of strings.

    So that we allow the processor to process correct video especially for Qwen3-VL series
    """

    is_simple = False

    def __init__(
        self,
        model="Qwen/Qwen2.5-VL-3B-Instruct",
        tensor_parallel_size=1,
        data_parallel_size=1,
        gpu_memory_utilization=0.8,
        batch_size=1,
        max_frame_num=768,
        trust_remote_code=True,
        chat_template=None,
        max_pixels: int = 1605632,
        min_image_pixels=28,
        fps: Optional[int] = None,
        nframes: Optional[int] = 32,
        max_new_tokens: int = 4096,
        **kwargs,
    ):
        super().__init__(
            model,
            tensor_parallel_size,
            data_parallel_size,
            gpu_memory_utilization,
            batch_size,
            max_frame_num,
            trust_remote_code,
            chat_template,
            max_pixels,
            min_image_pixels,
            fps,
            nframes,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )
        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=trust_remote_code)
        if self.chat_template is not None:
            with open(self.chat_template, "r") as f:
                chat_template = f.read()
                self.processor.chat_template = chat_template

    def make_one_request(self, request: Instance) -> Tuple[list[dict], dict]:
        """
        Build OpenAI-style messages and per-request sampling params from an Instance.
        Returns (messages, params_dict). Does not mutate input.
        """
        ctx, doc_to_messages, gen_kwargs, doc_id, task, split = request.arguments
        raw_messages = doc_to_messages(self.task_dict[task][split][doc_id])
        chat_messages = ChatMessages(messages=raw_messages)
        # Copy to avoid side-effects across threads
        _gen = dict(gen_kwargs or {})
        _gen["max_new_tokens"] = self._select_max_new_tokens(_gen.get("max_new_tokens"))
        _gen.setdefault("temperature", 0)
        _gen.setdefault("top_p", 0.95)
        params = self._build_sampling_params_dict(_gen)

        video_kwargs = {
            "max_pixels": self.max_pixels,
            "min_pixels": self.min_image_pixels,
            "max_frames": self.max_frame_num,
        }
        if self.fps is not None:
            video_kwargs["fps"] = self.fps
        else:
            video_kwargs["nframes"] = self.nframes
        messages = chat_messages.to_hf_messages(video_kwargs=video_kwargs)
        images, videos, audios = chat_messages.extract_media()
        video_inputs = []
        video_metadatas = []
        kwargs = {}
        for video in videos:
            video_dict = {
                "type": "video",
                "video": video,
                **video_kwargs,
            }
            final_video, fps = fetch_video(video_dict, return_video_metadata=True, return_video_sample_fps=True)
            frames, video_metadata = final_video
            # Set unconditionally (not gated on processor type): some processors
            # read do_sample_frames from mm_processor_kwargs (set below) and
            # ignore this; others (e.g. GLM-4.1V) read it from metadata instead
            # and need it here. Processor-name checks are avoided on purpose.
            video_metadata["do_sample_frames"] = False
            video_inputs.append(_as_uint8_thwc(frames))
            video_metadatas.append(video_metadata)
            kwargs["fps"] = fps
            kwargs["do_sample_frames"] = False
        if len(videos) == 0:
            video_inputs = None
            video_metadatas = None
        if len(images) == 0:
            images = None
        if len(audios) == 0:
            audios = None

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        vllm_inputs = {"prompt": text, "multi_modal_data": {}}
        if images is not None:
            vllm_inputs["multi_modal_data"]["image"] = images
        if video_inputs is not None:
            vllm_inputs["multi_modal_data"]["video"] = []
            for video_input, video_metadata in zip(video_inputs, video_metadatas):
                # do_sample_frames=False below tells vLLM to trust our frames/fps,
                # which requires metadata to be attached regardless of processor type.
                video_input = (video_input, video_metadata)
                vllm_inputs["multi_modal_data"]["video"].append(video_input)
                vllm_inputs["mm_processor_kwargs"] = {
                    **kwargs,
                }

        return vllm_inputs, params

    def generate_until(self, requests) -> List[GenerationResult]:
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")

        batch_size = self.batch_size_per_gpu
        batched_requests = [requests[i : i + batch_size] for i in range(0, len(requests), batch_size)]
        total_elapsed_time = 0
        sample_token_counts: Optional[TokenCounts] = None
        for batch_requests in batched_requests:
            batched_vllm_inputs = []
            batched_sampling_params = []
            with ThreadPoolExecutor(max_workers=WORKERS) as executor:
                futures = [executor.submit(self.make_one_request, request) for request in batch_requests]
                for future in futures:
                    vllm_inputs, sampling_params = future.result()
                    batched_vllm_inputs.append(vllm_inputs)
                    batched_sampling_params.append(sampling_params)

            start_time = time.time()

            def _run_generate(request_items: list[tuple[dict, dict]]) -> list[str]:
                inputs = [vllm_inputs for vllm_inputs, _ in request_items]
                sampling_params = [SamplingParams(**params) for _, params in request_items]
                response = self.client.generate(inputs, sampling_params)
                return [o.outputs[0].text for o in response]

            response_text = self._run_tp_synced(list(zip(batched_vllm_inputs, batched_sampling_params)), _run_generate)
            end_time = time.time()

            # Calculate timing metrics for batch
            total_elapsed_time += end_time - start_time

            assert len(response_text) == len(batch_requests)
            res.extend(GenerationResult(text=truncate_at_stop(text, (request.arguments[2] or {}).get("until")), token_counts=sample_token_counts) for request, text in zip(batch_requests, response_text))
            pbar.update(len(batch_requests))

        if not self.disable_log_stats:
            metrics = self.get_format_metrics()
            total_tokens = metrics["generation_tokens"]
            avg_speed = total_tokens / total_elapsed_time if total_elapsed_time > 0 else 0
            metric_dict = {
                "total_gen_tokens": total_tokens,
                "total_elapsed_time": total_elapsed_time,
                "avg_speed": avg_speed,
                "additional_metrics": {
                    "ttft": metrics["ttft"],
                    "tpot": metrics["tpot"],
                    "rank": self.rank,
                },
            }
            log_metrics(**metric_dict)

        pbar.close()
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        # TODO
        assert False, "GPT4V not support"

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")

    def get_format_metrics(self):
        metrics = self.client.get_metrics()
        ttft = 0
        tpot = 0
        generation_tokens = 0
        for metric in metrics:
            name = metric.name
            if "time_to_first_token" in name:
                ttft = metric.sum / metric.count
            if "time_per_output_token_seconds" in name:
                tpot = metric.sum / metric.count
            if name == "vllm:generation_tokens":
                generation_tokens = metric.value

        metrics = {
            "ttft": ttft,
            "tpot": tpot,
            "generation_tokens": generation_tokens,
        }

        return metrics
