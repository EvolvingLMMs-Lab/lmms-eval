import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
import torch.distributed as dist
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.api.stopping import truncate_at_stop
from lmms_eval.imports import optional_import
from lmms_eval.models.model_utils.load_video import read_video
from lmms_eval.models.model_utils.media_encoder import encode_image_to_base64
from lmms_eval.models.model_utils.progress import make_progress

NUM_SECONDS_TO_SLEEP = int(os.getenv("NUM_SECONDS_TO_SLEEP", "5"))
WORKERS = int(os.getenv("WORKERS", "32"))

LLM, _has_vllm = optional_import("vllm", "LLM")
SamplingParams, _ = optional_import("vllm", "SamplingParams")
get_tp_group, _ = optional_import("vllm.distributed.parallel_state", "get_tp_group")


@register_model("vllm")
class VLLM(lmms):
    """
    VLLM model wrapper for large multimodal models evaluation.

    This class provides a wrapper around the VLLM library to run inference on
    vision-language models. It supports both image and video inputs with automatic
    encoding and batched processing.

    Supported models: https://docs.vllm.ai/en/latest/models/supported_models.html

    Supported media formats:
        - Images: .jpg, .jpeg, .png, .gif, .bmp, .tiff, .webp
        - Videos: .mp4, .avi, .mov, .flv, .wmv

    Chat template:
        The chat template is used to format the conversation for the model. It can be
        provided as a file path or as a template string directly.
        - Chat template intro: https://huggingface.co/docs/transformers/en/chat_templating
        - VLLM chat method: https://docs.vllm.ai/en/stable/models/generative_models.html#llmchat

    Args:
        model (str): HuggingFace model identifier or path to the model.
            Default: "Qwen/Qwen2.5-VL-3B-Instruct"
        tensor_parallel_size (int): Number of GPUs to use for tensor parallelism.
            Default: 1
        data_parallel_size (int): Global number of data-parallel replicas across the
            distributed launch. This is a world-size value, not a per-node or per-GPU
            local count. Default: 1
        gpu_memory_utilization (float): Fraction of GPU memory to use for model weights.
            Should be between 0.0 and 1.0. Default: 0.8
        batch_size (int): Number of requests to process in parallel per GPU.
            Default: 1
        max_frame_num (int): Number of frames to extract from videos. Frames
            are sampled uniformly; short clips repeat frames for compatibility
            with the historical Decord path. Default: 32
        threads (int): Number of threads to use for parallel visual encoding.
            Default: 16
        trust_remote_code (bool, optional): Whether to trust remote code when loading
            the model. Default: True
        chat_template (str, optional): Path to chat template file or template string.
            If None, uses the model's default template. Default: None
        video_decode_backend (str, optional): Video decoder used by the shared
            media loader. Defaults to PyAV and can also be set to ``torchcodec``
            or ``dali``. Use ``decord`` for legacy reproduction runs.
            ``LMMS_VIDEO_DECODE_BACKEND`` is used when omitted.
        **kwargs: Additional arguments passed to the VLLM LLM constructor.
            - NOTE: model specific arguments can be passed here without the need to add more arguments to this class (see example below)
            - String arguments that look like JSON dictionaries will be automatically parsed.


    Python Example 1: (example of passing model specific arguments)
    # ---------------------
    import subprocess
    cmd = [
            "python3",
            "-m",
            "lmms_eval",
            "--model",
            "vllm",
            "--model_args",
            "model=meta-llama/Llama-4-Scout-17B-16E-Instruct,"
            "tensor_parallel_size=4,"
            "dtype=bfloat16,"
            "max_model_len=10240,"
            "gpu_memory_utilization=0.9,"
            'override_generation_config={"attn_temperature_tuning": true},' # example of passing model specific arguments, JSON string will be parsed automatically
            "enforce_eager=True,"
            "kv_cache_dtype=fp8",
            "--tasks",
            task, # change this to your task
            "--batch_size",
            "1",
            "--limit",
            "10",
            "--log_samples",
            "--output_path",
            "logs",
        ]
    cmd_result = subprocess.run(cmd, check=False)
    # ---------------------


    Python Example 2: (example of using chat template file)
    # ---------------------
    chat_template_file = "template_deepseek_vl2.jinja"
    subprocess.run(
        f"wget https://raw.githubusercontent.com/vllm-project/vllm/main/examples/template_deepseek_vl2.jinja -O {chat_template_file}",
        check=True,
        shell=True,
    )
    cmd = [
        "python3",
        "-m",
        "lmms_eval",
        "--model",
        "vllm",
        "--model_args",
        "model=deepseek-ai/deepseek-vl2,"
        'hf_overrides={"architectures": ["DeepseekVLV2ForCausalLM"]},' # example of passing model specific arguments, JSON string will be parsed automatically
        f"chat_template={chat_template_file}," # chat template file path
        "tensor_parallel_size=2,"
        "dtype=bfloat16",
        "--tasks",
        task,
        "--batch_size",
        "1",
        "--limit",
        "1000",
        "--log_samples",
        "--output_path",
        "logs",
    ]
    cmd_result = subprocess.run(cmd, check=False)
    # ---------------------


    # NOTE: No need to pass the chat template file if it is already defined in the model tokenizer.
    # The chat method automatically applies the model's chat template to format the prompt
    # - vllm chat method: https://docs.vllm.ai/en/stable/models/generative_models.html#llmchat

    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        tensor_parallel_size: int = 1,
        data_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.8,
        batch_size: int = 1,
        max_frame_num: int = 32,
        trust_remote_code: Optional[bool] = True,
        chat_template: Optional[str] = None,
        min_image_pixels: int = 28,  # minimum image dimension, required for Qwen 2/2.5-VL models
        disable_log_stats: bool = False,
        image_first: bool = False,
        max_new_tokens: int = 1024,
        video_decode_backend: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Manually set a image token for GPT4V so that we can search for it
        # and split the text and image
        # Here we just use the same token as llava for convenient
        self.model = model
        self.max_frame_num = max_frame_num
        self.chat_template = chat_template
        self.min_image_pixels = min_image_pixels
        self.data_parallel_size = int(data_parallel_size)
        self.tensor_parallel_size = int(tensor_parallel_size)
        self.image_first = image_first
        self.max_new_tokens = int(max_new_tokens)
        self.video_decode_backend = video_decode_backend
        # Qwen 2/2.5-VL models enforce minimum image dimensions
        self._enforce_image_resize = self._is_qwen_vl_model(model)

        # Load chat template during initialization
        self.chat_template = None
        if chat_template is not None:
            # Check if it looks like a file path (contains path separators or has common template extensions)
            if os.path.sep in chat_template or chat_template.endswith((".jinja", ".jinja2", ".j2")):
                # It appears to be a file path, so it must exist
                if not os.path.isfile(chat_template):
                    raise FileNotFoundError(f"Chat template file not found: {chat_template}")
                with open(chat_template, "r") as f:
                    self.chat_template = f.read()
            else:
                # Treat as a template string
                self.chat_template = chat_template

        # Convert any string arguments that start with { and end with } to dictionaries
        for key, value in kwargs.items():
            if isinstance(value, str) and value.strip().startswith("{") and value.strip().endswith("}"):
                try:
                    kwargs[key] = json.loads(value)
                except json.JSONDecodeError:
                    eval_logger.warning(f"Failed to parse JSON-like string for argument '{key}': {value}")

        # Set up vllm client
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
                DistributedType.DEEPSPEED,
            ], "Unsupported distributed type provided. Only DDP, FSDP, and DeepSpeed are supported."
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.process_index
            self._world_size = self.accelerator.num_processes
        else:
            self.accelerator = accelerator
            self._rank = self.accelerator.process_index
            self._world_size = self.accelerator.num_processes
        expected_world_size = self.tensor_parallel_size * self.data_parallel_size
        if self.data_parallel_size > 1 and accelerator.num_processes == 1:
            raise ValueError(
                "vLLM data parallel requires torchrun/accelerate multi-process launch. "
                f"Expected world_size = tensor_parallel_size * data_parallel_size = {expected_world_size}, "
                "but got single-process execution. Re-launch lmms_eval with torchrun or another "
                "distributed launcher instead of passing data_parallel_size to a single process."
            )
        if accelerator.num_processes > 1:
            kwargs["distributed_executor_backend"] = "external_launcher"
            if expected_world_size > 1 and accelerator.num_processes != expected_world_size:
                raise ValueError(f"For external_launcher mode, accelerate world size must equal tensor_parallel_size * data_parallel_size ({expected_world_size}), but got {accelerator.num_processes}.")
        self.client = LLM(
            model=self.model,
            tensor_parallel_size=self.tensor_parallel_size,
            data_parallel_size=self.data_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=trust_remote_code,
            disable_log_stats=disable_log_stats,
            seed=1,
            **kwargs,
        )
        self.disable_log_stats = disable_log_stats

        self.device = self.accelerator.device
        self.batch_size_per_gpu = int(batch_size)

        self._tp_group_cpu = None
        self._tp_world_size = 1
        self._tp_rank_in_group = 0
        self._setup_tp_group_for_request_sync()
        self._watchdog_dir = os.getenv("LMMS_WATCHDOG_DIR", "").strip()
        self._watchdog_path = ""
        if self._watchdog_dir:
            os.makedirs(self._watchdog_dir, exist_ok=True)
            self._watchdog_path = os.path.join(self._watchdog_dir, f"rank_{self._watchdog_rank()}.json")
            self._write_watchdog_heartbeat("init", batch_idx=-1)

    def _setup_tp_group_for_request_sync(self) -> None:
        if self.tensor_parallel_size <= 1 or get_tp_group is None:
            return
        try:
            tp_group = get_tp_group()
            self._tp_group_cpu = tp_group.cpu_group
            self._tp_world_size = int(tp_group.world_size)
            self._tp_rank_in_group = int(tp_group.rank_in_group)
        except Exception as exc:
            if self._world_size > 1:
                raise RuntimeError("Failed to initialize vLLM TP group for synchronized request dispatch. This is required when tensor_parallel_size > 1 under distributed launch.") from exc
            eval_logger.warning(f"Failed to initialize TP group for request sync: {exc}")

    def _watchdog_rank(self) -> int:
        if dist.is_available() and dist.is_initialized():
            try:
                return int(dist.get_rank())
            except Exception:
                pass
        return int(self.rank)

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        return str(value)

    def _summarize_batch_requests(self, batch_requests) -> tuple[list[str], list[Any], list[dict[str, Any]]]:
        task_names = []
        doc_ids = []
        request_items = []
        for request in batch_requests or []:
            try:
                _, _, _, doc_id, task, split = request.arguments
            except Exception:
                continue
            task_names.append(str(task))
            doc_ids.append(self._json_safe(doc_id))
            request_items.append(
                {
                    "task": str(task),
                    "split": self._json_safe(split),
                    "doc_id": self._json_safe(doc_id),
                }
            )
        return task_names, doc_ids, request_items

    def _write_watchdog_heartbeat(self, phase: str, batch_idx: int, batch_requests=None) -> None:
        if not self._watchdog_path:
            return

        task_names, doc_ids, request_items = self._summarize_batch_requests(batch_requests)
        payload = {
            "rank": self._watchdog_rank(),
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "phase": phase,
            "batch_idx": batch_idx,
            "updated_at": time.time(),
            "request_count": len(batch_requests or []),
            "task_names": task_names,
            "doc_ids": doc_ids,
            "requests": request_items,
        }
        tmp_path = f"{self._watchdog_path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=True, sort_keys=True)
            os.replace(tmp_path, self._watchdog_path)
        except OSError as exc:
            eval_logger.warning(f"Failed to write watchdog heartbeat {self._watchdog_path}: {exc}")

    def _select_max_new_tokens(self, request_max_new_tokens: Any) -> int:
        if request_max_new_tokens is None:
            return self.max_new_tokens
        try:
            request_max_new_tokens = int(request_max_new_tokens)
        except (TypeError, ValueError):
            eval_logger.warning("Invalid max_new_tokens from task (%s), falling back to model setting (%s)." % (request_max_new_tokens, self.max_new_tokens))
            return self.max_new_tokens
        return max(request_max_new_tokens, self.max_new_tokens)

    @staticmethod
    def _normalize_top_p_for_vllm(top_p: Any) -> Any:
        if isinstance(top_p, bool):
            return top_p
        try:
            numeric_top_p = float(top_p)
        except (TypeError, ValueError):
            return top_p
        if numeric_top_p == 0.0:
            return 1.0
        return top_p

    def _build_sampling_params_dict(self, gen_kwargs: dict[str, Any]) -> dict[str, Any]:
        n = gen_kwargs.get("n")
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n != 1):
            raise ValueError("generation parameter n must be the integer 1 because the vLLM backends consume exactly one output")

        params = {
            "max_tokens": gen_kwargs["max_new_tokens"],
            "temperature": gen_kwargs["temperature"],
            "top_p": self._normalize_top_p_for_vllm(gen_kwargs["top_p"]),
        }
        optional_params = (
            "n",
            "seed",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
        )
        for key in optional_params:
            if gen_kwargs.get(key) is not None:
                params[key] = gen_kwargs[key]
        return params

    def _run_tp_synced(
        self,
        local_inputs: list[Any],
        run_fn: Callable[[list[Any]], list[Any]],
    ) -> list[Any]:
        if self._tp_world_size <= 1 or self._tp_group_cpu is None:
            return run_fn(local_inputs)
        if not dist.is_available() or not dist.is_initialized():
            return run_fn(local_inputs)

        gathered_inputs = [None for _ in range(self._tp_world_size)]
        dist.all_gather_object(gathered_inputs, local_inputs, group=self._tp_group_cpu)

        merged_inputs = []
        offsets = [0]
        for rank_inputs in gathered_inputs:
            rank_inputs = rank_inputs or []
            merged_inputs.extend(rank_inputs)
            offsets.append(len(merged_inputs))

        if len(merged_inputs) == 0:
            return []

        merged_outputs = run_fn(merged_inputs)
        if len(merged_outputs) != len(merged_inputs):
            raise RuntimeError(f"vLLM output count mismatch after TP request synchronization: expected {len(merged_inputs)}, got {len(merged_outputs)}")

        start = offsets[self._tp_rank_in_group]
        end = offsets[self._tp_rank_in_group + 1]
        return merged_outputs[start:end]

    def _is_qwen_vl_model(self, model: str) -> bool:
        qwen_vl_patterns = ["qwen2-vl", "qwen2.5-vl"]
        return any(pattern in model.lower() for pattern in qwen_vl_patterns)

    def _maybe_resize_image(self, img: Image.Image) -> Image.Image:
        # edge‐case validation
        if self.min_image_pixels <= 0:
            return img
        if min(img.size) <= 0:
            raise ValueError(f"Invalid image dimensions: {img.size}")

        if not self._enforce_image_resize or min(img.size) >= self.min_image_pixels:
            return img

        scale = self.min_image_pixels / min(img.size)  # maintain original aspect ratio
        new_size = tuple(int(dim * scale) for dim in img.size)
        return img.resize(new_size, Image.BICUBIC)

    # Function to encode the image
    def encode_image(self, image: Union[Image.Image, str]):
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        else:
            img = image.copy()

        img = self._maybe_resize_image(img)
        return encode_image_to_base64(
            img,
            image_format="PNG",
            convert_rgb=False,
            quality=None,
            copy_if_pil=False,
        )

    # Function to encode the video
    def encode_video(self, video_path):
        # Decord historically returned max_frame_num entries by repeating
        # indices for short clips. Decode each available frame once, then
        # reproduce that adapter-level contract independently of the backend.
        frames = read_video(
            video_path,
            num_frm=self.max_frame_num,
            force_include_last_frame=True,
            backend=self.video_decode_backend,
        )
        if 0 < len(frames) < self.max_frame_num:
            repeat_indices = np.linspace(0, len(frames) - 1, self.max_frame_num, dtype=int)
            frames = frames[repeat_indices]

        base64_frames = []
        for frame in frames:
            img = Image.fromarray(frame)
            img = self._maybe_resize_image(img)
            base64_frames.append(
                encode_image_to_base64(
                    img,
                    image_format="PNG",
                    convert_rgb=False,
                    quality=None,
                    copy_if_pil=False,
                )
            )

        return base64_frames

    def flatten(self, input):  # noqa: A002 - Preserve the existing keyword argument name.
        new_list = []
        for i in input:
            if isinstance(i, (list, tuple)):
                new_list.extend(i)
            else:
                new_list.append(i)
        return new_list

    def generate_until(self, requests) -> List[str]:
        res = []
        pbar = make_progress(total=len(requests), disable=(self.rank != 0), desc="Model Responding")

        batch_size = self.batch_size_per_gpu
        batched_requests = [requests[i : i + batch_size] for i in range(0, len(requests), batch_size)]
        for batch_idx, batch_requests in enumerate(batched_requests):
            self._write_watchdog_heartbeat("encode_start", batch_idx=batch_idx, batch_requests=batch_requests)
            try:
                batched_messages = []
                for idx in range(len(batch_requests)):
                    contexts, gen_kwargs, doc_to_visual, doc_id, task, split = batch_requests[idx].arguments
                    gen_kwargs = dict(gen_kwargs or {})
                    gen_kwargs["max_new_tokens"] = self._select_max_new_tokens(gen_kwargs.get("max_new_tokens"))
                    gen_kwargs.setdefault("temperature", 0)
                    gen_kwargs.setdefault("top_p", 0.95)
                    sampling_params = SamplingParams(**self._build_sampling_params_dict(gen_kwargs))

                    visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
                    if None in visuals:
                        visuals = []
                        imgs = []
                    else:
                        visuals = self.flatten(visuals)
                        imgs = []  # multiple images or frames for video
                        all_tasks = []
                        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
                            for visual in visuals:
                                if isinstance(visual, str) and (".mp4" in visual or ".avi" in visual or ".mov" in visual or ".flv" in visual or ".wmv" in visual):
                                    all_tasks.append(executor.submit(self.encode_video, visual))
                                elif isinstance(visual, str) and (".jpg" in visual or ".jpeg" in visual or ".png" in visual or ".gif" in visual or ".bmp" in visual or ".tiff" in visual or ".webp" in visual):
                                    all_tasks.append(executor.submit(self.encode_image, visual))
                                elif isinstance(visual, Image.Image):
                                    all_tasks.append(executor.submit(self.encode_image, visual))

                            for task in all_tasks:
                                imgs.append(task.result())

                    messages = [{"role": "user", "content": []}]
                    if self.image_first:
                        for img in self.flatten(imgs):
                            messages[0]["content"].append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{img}"},
                                }
                            )
                        messages[0]["content"].append({"type": "text", "text": contexts})
                    else:
                        messages[0]["content"].append({"type": "text", "text": contexts})
                        for img in self.flatten(imgs):
                            messages[0]["content"].append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{img}"},
                                }
                            )
                    batched_messages.append(messages)

                self._write_watchdog_heartbeat("chat_start", batch_idx=batch_idx, batch_requests=batch_requests)

                # NOTE:
                # The chat method automatically applies the model's chat template to format the prompt
                # - vllm chat method: https://docs.vllm.ai/en/stable/models/generative_models.html#llmchat
                # The logic here is similar to the vllm implementation as shown here (https://docs.vllm.ai/en/stable/models/generative_models.html#llmchat)
                # - vllm implementation: https://github.com/vllm-project/vllm/blob/d97841078b6e0dde8da36d5a2b8e8857a2c37944/vllm/entrypoints/chat_utils.py#L829
                def _run_chat(inputs: list[Any]) -> list[str]:
                    if self.chat_template is not None:
                        response = self.client.chat(
                            sampling_params=sampling_params,
                            messages=inputs,
                            chat_template=self.chat_template,
                        )
                    else:
                        response = self.client.chat(sampling_params=sampling_params, messages=inputs)
                    return [o.outputs[0].text for o in response]

                response_text = self._run_tp_synced(batched_messages, _run_chat)
                self._write_watchdog_heartbeat("chat_done", batch_idx=batch_idx, batch_requests=batch_requests)

                assert len(response_text) == len(batch_requests)
                res.extend(truncate_at_stop(text, (request.arguments[1] or {}).get("until")) for request, text in zip(batch_requests, response_text))
                pbar.update(len(batch_requests))
                self._write_watchdog_heartbeat("batch_done", batch_idx=batch_idx, batch_requests=batch_requests)
            except Exception:
                self._write_watchdog_heartbeat("error", batch_idx=batch_idx, batch_requests=batch_requests)
                raise

        pbar.close()
        self._write_watchdog_heartbeat("complete", batch_idx=len(batched_requests))
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        # TODO
        assert False, "GPT4V not support"

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
