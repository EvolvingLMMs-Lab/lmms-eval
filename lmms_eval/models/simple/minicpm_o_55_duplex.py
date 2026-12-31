"""MiniCPM-o 5.5 full-duplex streaming wrapper for OmniLiveAct.

Runs the official ``openbmb/MiniCPM-o-5_5`` Hugging Face checkpoint in its
``as_fc_duplex(...)`` streaming tool-use mode. Each 1-second unit receives one
1 fps JPEG frame and one second of 16 kHz audio, optionally followed by a tool
result from the previous unit; the model's spoken slot decides listen/speak,
its non-spoken slot emits constrained think/tool-call tokens, and closed FC
spans execute in OmniLiveAct's deterministic tool sandbox.

Ported from the official OmniLiveAct evaluation adapter
(https://github.com/OpenBMB/OmniLiveAct, MIT License). The wrapper is designed
for the ``omniliveact`` task in this repository; one request corresponds to
one OmniLiveAct case directory (the video path in ``doc_to_visual`` identifies
its parent directory, which also contains ``case.json``, ``audio_16k.wav`` and
``frames/``).
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import math
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.omniliveact import (
    OmniLiveActCase,
    OmniLiveActToolWorld,
    audio_unit_count,
    frame_for_unit,
    iter_audio_units,
    load_audio_16k,
    load_frames,
    load_omniliveact_case,
)

MODEL_REPO = "openbmb/MiniCPM-o-5_5"
DEFAULT_MAX_SPOKEN_TOKENS = 64
DEFAULT_DEFAULT_BUDGET = 512
DEFAULT_LISTEN_BUDGET = 45
DEFAULT_SPEAK_BUDGET = 25
DEFAULT_DRAIN_UNITS = 5
DEFAULT_DECODE_MODE = "greedy"
DEFAULT_DECODING_POLICY = "constrained_decoding"
DEFAULT_TTS_PAD_PROTOCOL = "revised"

_CALL_RE = re.compile(r"<\s*call\s*:\s*([A-Za-z_][\w.-]*)\s*(?:\((.*?)\))?\s*>", re.I | re.S)
_CALL_FALLBACK_RE = re.compile(r"<\s*call\s*:\s*([A-Za-z_][\w.-]*)", re.I)
_CALL_CLOSE_RE = re.compile(r"</?\s*call[^>]*>", re.I)


def _patch_transformers_tp_plan_bug() -> None:
    """Guard transformers caching_allocator_warmup for remote-code models.

    Some transformers versions iterate ``model._tp_plan`` during
    ``from_pretrained`` after ``torch.distributed`` is initialized; the
    trust-remote-code MiniCPM-o class leaves it as ``None``. Upstream guards
    this in newer releases; mirror the fix for the older transition versions.
    """

    try:
        import transformers.modeling_utils as modeling_utils

        warmup = getattr(modeling_utils, "caching_allocator_warmup", None)
        if warmup is None or getattr(warmup, "_minicpmo_tp_plan_patched", False):
            return

        @functools.wraps(warmup)
        def _safe_warmup(model, *args, **kwargs):
            if getattr(model, "_tp_plan", None) is None:
                try:
                    model._tp_plan = []
                except Exception:
                    pass
            return warmup(model, *args, **kwargs)

        _safe_warmup._minicpmo_tp_plan_patched = True
        modeling_utils.caching_allocator_warmup = _safe_warmup
    except Exception:
        pass


def _patch_transformers_moe_strategy() -> None:
    """Make transformers MoE device selection tolerant of missing CUDA props."""

    try:
        from transformers.integrations import moe as hf_moe
    except Exception:
        return
    if getattr(hf_moe, "_omniliveact_safe_strategy", False):
        return
    original = getattr(hf_moe, "_cuda_strategy", None)
    if original is None:
        return

    @functools.lru_cache(maxsize=None)
    def _safe_cuda_strategy(device: Any) -> Tuple[float, bool]:
        try:
            return original(device)
        except (AttributeError, RuntimeError):
            try:
                props = torch.cuda.get_device_properties(device)
                rate = getattr(props, "memory_clock_rate", 0) or 0
                width = getattr(props, "memory_bus_width", 0) or 0
                bandwidth = 2.0 * float(rate) * 1e3 * float(width) / 8.0
            except Exception:
                bandwidth = 0.0
            try:
                cap = torch.cuda.get_device_capability(device)[0]
            except Exception:
                cap = 0
            return bandwidth, cap in (9, 10)

    hf_moe._cuda_strategy = _safe_cuda_strategy
    strategies = getattr(hf_moe, "_DEVICE_STRATEGIES", None)
    if isinstance(strategies, dict):
        strategies["cuda"] = _safe_cuda_strategy
    hf_moe._omniliveact_safe_strategy = True


def _protocol_module(model: Any) -> Any:
    package = model.__module__.rsplit(".", 1)[0]
    return importlib.import_module(f"{package}.fc_protocol")


def _strip_markers(text: Any) -> str:
    value = str(text or "")
    value = _CALL_RE.sub(" ", value)
    value = _CALL_FALLBACK_RE.sub(" ", value)
    value = _CALL_CLOSE_RE.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip()


def _parse_marker_arguments(raw: str) -> Dict[str, Any]:
    value = (raw or "").strip()
    if not value:
        return {}
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return {"query": value[1:-1]}
    match = re.search(r"(?:query|q)\s*=\s*(['\"])(.*?)\1", value, re.S | re.I)
    if match:
        return {"query": match.group(2)}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {"query": value.strip("'\"")}
    return dict(parsed) if isinstance(parsed, dict) else {"query": str(parsed)}


def _marker_calls(unit_index: int, texts: List[str], unit_sec: float, allowed_tools: Dict[str, str], existing: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Recover marker-only calls from non-spoken/spoken text."""

    by_name = {str(call.get("name") or "").lower(): call for call in existing}
    recovered: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for text in texts:
        for match in _CALL_RE.finditer(str(text or "")):
            name_lower = match.group(1).lower()
            if name_lower not in allowed_tools or name_lower in seen:
                continue
            seen.add(name_lower)
            arguments = _parse_marker_arguments(match.group(2) or "")
            if name_lower in by_name:
                current = by_name[name_lower]
                if not current.get("arguments") and arguments:
                    current["arguments"] = arguments
                    current["arguments_backfilled_from_marker"] = True
                    if not current.get("wire"):
                        current["wire"] = match.group(0)
                continue
            recovered.append(
                {
                    "unit_index": int(unit_index),
                    "unit_time_sec": float(unit_index) * unit_sec,
                    "tool_call_id": None,
                    "name": allowed_tools[name_lower],
                    "arguments": arguments,
                    "wire": match.group(0),
                    "error": None,
                    "source": "marker_recovery",
                }
            )
    return recovered


def _span_to_call(unit_index: int, span: Any, unit_sec: float) -> Optional[Dict[str, Any]]:
    """Normalize one official FC closed span into a tool-call record."""

    def field(name: str) -> Any:
        if isinstance(span, dict):
            return span.get(name)
        return getattr(span, name, None)

    if field("type") != "tool_call":
        return None
    tool_call = field("tool_call")
    if hasattr(tool_call, "model_dump"):
        tool_call = tool_call.model_dump()
    if not isinstance(tool_call, dict):
        return None
    arguments = tool_call.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            pass
    return {
        "unit_index": int(unit_index),
        "unit_time_sec": float(unit_index) * unit_sec,
        "tool_call_id": None,
        "name": tool_call.get("name"),
        "arguments": arguments,
        "wire": tool_call.get("wire") or field("wire"),
        "error": tool_call.get("error") or field("error"),
        "source": "fc_span",
    }


def _dedupe_calls(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[Tuple[Any, ...]] = set()
    unique: List[Dict[str, Any]] = []
    for call in calls:
        key = (
            call.get("unit_index"),
            call.get("name"),
            json.dumps(call.get("arguments"), sort_keys=True, default=str),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(call)
    return unique


def _assign_call_ids(calls: List[Dict[str, Any]], unit_index: int) -> None:
    for idx, call in enumerate(calls):
        if call.get("source", "fc_span") != "fc_span":
            continue
        if not call.get("tool_call_id"):
            call["tool_call_id"] = f"call_{unit_index}_{idx}"


def _load_case_from_visual(visual: Any) -> OmniLiveActCase:
    """Resolve an OmniLiveAct case from doc_to_visual media."""

    items = visual if isinstance(visual, (list, tuple)) else [visual]
    for item in items:
        if item is None:
            continue
        if isinstance(item, dict) and item.get("path"):
            item = item["path"]
        if not isinstance(item, (str, os.PathLike)):
            continue
        path = Path(item)
        candidates = [path, path.parent]
        for candidate in candidates:
            if candidate.is_dir() and (candidate / "case.json").is_file():
                return load_omniliveact_case(candidate)
    raise ValueError("minicpm_o_55_duplex expects OmniLiveAct task media: doc_to_visual must return the case's video.mp4 (or case directory) containing case.json, audio_16k.wav and frames/.")


@register_model("minicpm_o_55_duplex")
class MiniCPM_O_55Duplex(lmms):
    """MiniCPM-o 5.5 full-duplex streaming evaluation on OmniLiveAct."""

    def __init__(
        self,
        pretrained: str = MODEL_REPO,
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "cuda",
        batch_size: Optional[int] = 1,
        attn_implementation: str = "sdpa",
        dtype: str = "bfloat16",
        init_vision: bool = True,
        init_audio: bool = True,
        init_tts: bool = False,
        generate_audio: bool = False,
        decode_mode: str = DEFAULT_DECODE_MODE,
        default_budget: int = DEFAULT_DEFAULT_BUDGET,
        listen_budget: int = DEFAULT_LISTEN_BUDGET,
        speak_budget: int = DEFAULT_SPEAK_BUDGET,
        max_spoken_tokens: int = DEFAULT_MAX_SPOKEN_TOKENS,
        drain_units: int = DEFAULT_DRAIN_UNITS,
        decoding_policy: str = DEFAULT_DECODING_POLICY,
        tts_pad_protocol: str = DEFAULT_TTS_PAD_PROTOCOL,
        result_save_dir: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"
        _patch_transformers_tp_plan_bug()
        _patch_transformers_moe_strategy()

        self.default_budget = int(default_budget)
        self.listen_budget = int(listen_budget)
        self.speak_budget = int(speak_budget)
        self.max_spoken_tokens = int(max_spoken_tokens)
        self.drain_units = int(drain_units)
        self.decoding_policy = str(decoding_policy)
        self.tts_pad_protocol = str(tts_pad_protocol)
        self.decode_mode = str(decode_mode)
        self.generate_audio = bool(generate_audio)
        self.result_save_dir = result_save_dir

        self._rank = int(os.environ.get("RANK", 0))
        self._world_size = int(os.environ.get("WORLD_SIZE", 1))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if self._world_size > 1:
            self._device = torch.device(f"cuda:{local_rank}")
            self.device_map = f"cuda:{local_rank}"
        else:
            self._device = torch.device(device or "cuda")
            self.device_map = device_map

        os.environ.setdefault("USE_HUB_KERNELS", "0")
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError("MiniCPM-o 5.5 requires `transformers`; install lmms-eval dependencies with `uv sync` or `pip install -e .`.") from exc

        if isinstance(dtype, torch.dtype):
            torch_dtype = dtype
        else:
            try:
                torch_dtype = getattr(torch, str(dtype))
            except AttributeError as exc:
                raise ValueError(f"unsupported dtype: {dtype!r}") from exc

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "attn_implementation": attn_implementation,
            "init_vision": init_vision,
            "init_audio": init_audio,
            "init_tts": init_tts,
        }
        if self.device_map:
            load_kwargs["device_map"] = self.device_map
        try:
            self._model = AutoModel.from_pretrained(pretrained, dtype=torch_dtype, **load_kwargs)
        except TypeError:
            # transformers < 4.56 uses torch_dtype instead of dtype
            self._model = AutoModel.from_pretrained(pretrained, torch_dtype=torch_dtype, **load_kwargs)
        self._model.eval()
        if not self.device_map:
            self._model = self._model.to(self._device)
        processor = AutoProcessor.from_pretrained(pretrained, trust_remote_code=True)
        self._model.prepare_processor(processor=processor)
        if init_tts and self.generate_audio:
            self._model.init_tts()
        self._fc = self._model.as_fc_duplex(generate_audio=self.generate_audio, decode_mode=self.decode_mode)

        self._processor = processor
        self._tokenizer = getattr(processor, "tokenizer", None)
        self._config = self._model.config
        self._max_length = int(getattr(self._config, "max_position_embeddings", 32768) or 32768)
        self.batch_size_per_gpu = int(batch_size or 1)
        if self.batch_size_per_gpu > 1:
            eval_logger.warning(f"MiniCPM_O_55Duplex runs one streaming case at a time; batch_size={self.batch_size_per_gpu} only groups requests.")
        eval_logger.info(f"MiniCPM-o 5.5 FcDuplex ready: pretrained={pretrained} device_map={self.device_map} decode_mode={self.decode_mode}")

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        return self._model

    @property
    def eot_token_id(self):
        return getattr(self._tokenizer, "eos_token_id", None)

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for MiniCPM_O_55Duplex")

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("Multi-round generation is not implemented for MiniCPM_O_55Duplex")

    # ------------------------------------------------------------------
    # Streaming case runner (ported from the official OmniLiveAct adapter)
    # ------------------------------------------------------------------

    def _run_case(self, case: OmniLiveActCase, *, gen_kwargs: Optional[Dict[str, Any]] = None, protocol_module: Any = None) -> Dict[str, Any]:
        gen_kwargs = gen_kwargs or {}
        unit_sec = float(case.unit_sec or 1.0)
        sample_rate = int(case.sample_rate or 16000)
        unit_samples = int(round(unit_sec * sample_rate))
        default_budget = int(gen_kwargs.get("default_budget", self.default_budget))
        listen_budget = int(gen_kwargs.get("listen_budget", self.listen_budget))
        speak_budget = int(gen_kwargs.get("speak_budget", self.speak_budget))
        max_spoken_tokens = int(gen_kwargs.get("max_spoken_tokens", self.max_spoken_tokens))
        drain_units = int(gen_kwargs.get("drain_units", self.drain_units))
        decode_mode = str(gen_kwargs.get("decode_mode", self.decode_mode))
        decoding_policy = str(gen_kwargs.get("decoding_policy", self.decoding_policy))
        tts_pad_protocol = str(gen_kwargs.get("tts_pad_protocol", self.tts_pad_protocol))

        protocol = protocol_module
        if protocol is None:
            try:
                protocol = _protocol_module(self._model)
            except Exception:
                protocol = None

        started = time.perf_counter()
        result: Dict[str, Any] = {
            "case_id": case.case_id,
            "slug": case.slug,
            "model": "MiniCPM-o-5.5",
            "backend": "o5_official_hf",
            "prompt_profile": "slot_protocol",
            "success": False,
            "error": None,
            "traceback": None,
            "total_units": 0,
            "units": [],
            "tool_calls": [],
            "tool_executions": [],
            "decoded": {},
            "timing": {},
            "instruction_turns_injected": [],
            "non_spoken_budget_policy": {"default": default_budget, "listening": listen_budget, "speaking": speak_budget},
        }
        allowed_tools: Dict[str, str] = {}
        for tool in case.tools or []:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                name = str(fn["name"])
                allowed_tools[name.lower()] = name

        fc = self._fc
        world = OmniLiveActToolWorld()
        world.set_case(case)
        try:
            try:
                fc.cleanup()
            except Exception:
                pass
            prepare_started = time.perf_counter()
            use_system_content = protocol is not None and hasattr(protocol, "O5SystemContent") and hasattr(protocol, "O5SystemTextSegment")
            if use_system_content:
                try:
                    sig = inspect.signature(fc.prepare)
                    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    use_system_content = "system_content" in sig.parameters or has_var_kw
                except (TypeError, ValueError):
                    pass
            if use_system_content:
                system = protocol.O5SystemContent(
                    segments=[protocol.O5SystemTextSegment(text=case.system_prompt)],
                    tools=case.tools,
                )
                prepare_result = fc.prepare(
                    system_content=system,
                    tts_prompt_audio_path=None,
                    generate_audio=self.generate_audio,
                    input_mode="omni",
                )
            else:
                prepare_result = fc.prepare(
                    prefix=case.system_prompt,
                    tools=case.tools,
                    generate_audio=self.generate_audio,
                    input_mode="omni",
                )
            if not isinstance(prepare_result, dict):
                prepare_result = {}
            result["prepare"] = {
                "prefill_tokens": len(prepare_result.get("prefill_ids") or []),
                "generate_audio": bool(prepare_result.get("generate_audio")),
                "has_system_audio": bool(prepare_result.get("has_system_audio")),
                "input_mode": prepare_result.get("input_mode"),
                "cost_sec": round(time.perf_counter() - prepare_started, 3),
            }

            audio = load_audio_16k(case.audio_path)
            frames = load_frames(case.frames_dir)
            total_units = audio_unit_count(len(audio) / float(sample_rate), unit_sec) + drain_units
            chunks = iter_audio_units(audio, unit_samples, total_units)
            result["total_units"] = total_units
            result["n_audio_samples"] = int(len(audio))
            result["n_frames"] = len(frames)

            all_calls: List[Dict[str, Any]] = []
            executed_keys: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
            pending_events: List[Any] = []
            query_sent = False
            turn_events_sent: set[int] = set()

            for unit_index, chunk in enumerate(chunks):
                unit_started = time.perf_counter()
                frame = frame_for_unit(frames, unit_index)
                unit_events: List[Any] = list(pending_events)
                pending_events = []
                for turn_idx, turn in enumerate(case.question_turns or []):
                    if turn_idx in turn_events_sent:
                        continue
                    delivery = str(turn.get("delivery", "text_event"))
                    if delivery not in ("text_event", "both"):
                        continue
                    t_turn = float(turn.get("t_sec", 0.0) or 0.0)
                    if unit_index >= int(math.floor(t_turn / unit_sec)):
                        turn_no = turn.get("turn", turn_idx + 1)
                        unit_events.append({"type": "standalone_event", "content": f"User instruction (turn {turn_no}): {turn.get('text', '')}"})
                        turn_events_sent.add(turn_idx)
                        result["instruction_turns_injected"].append(
                            {
                                "turn": turn_no,
                                "t_sec": t_turn,
                                "unit_index": unit_index,
                                "unit_time_sec": round(unit_index * unit_sec, 3),
                                "delivery": delivery,
                                "text": str(turn.get("text", "")),
                            }
                        )
                if not query_sent and case.query_text and unit_index >= int(math.floor(float(case.query_time_sec) / unit_sec)):
                    unit_events.append({"type": "standalone_event", "content": f"User question: {case.query_text}"})
                    query_sent = True

                prefill = fc.streaming_prefill(
                    audio_waveform=chunk,
                    frame_list=[frame],
                    tool_responses=unit_events or None,
                    sample_rate=sample_rate,
                )
                spoken = fc.streaming_spoken_generate(
                    max_tokens=max_spoken_tokens,
                    decode_mode=decode_mode,
                    tts_pad_protocol=tts_pad_protocol,
                    decoding_policy=decoding_policy,
                )
                is_listen = bool(spoken.get("is_listen"))
                is_speaking = bool(spoken.get("is_speaking")) if "is_speaking" in spoken else (not is_listen)
                raw_spoken_val = spoken.get("spoken_text")
                if raw_spoken_val is None:
                    raw_spoken_val = spoken.get("text")
                spoken_raw = str(raw_spoken_val or "")
                if is_speaking:
                    unit_budget, unit_budget_state = speak_budget, "speaking"
                elif is_listen:
                    unit_budget, unit_budget_state = listen_budget, "listening"
                else:
                    unit_budget, unit_budget_state = default_budget, "default"
                non_spoken = fc.streaming_non_spoken_generate(
                    max_tokens=unit_budget,
                    decode_mode=decode_mode,
                    decoding_policy=decoding_policy,
                )
                terminated = bool(non_spoken.get("terminated"))
                if not terminated:
                    fc.streaming_non_spoken_generate(close_reason="budget_reached", decoding_policy=decoding_policy)
                info = fc.finalize_unit()

                calls: List[Dict[str, Any]] = []
                for span in list(non_spoken.get("closed_spans") or []) + list(info.get("closed_spans") or []):
                    call = _span_to_call(unit_index, span, unit_sec)
                    if call is not None:
                        calls.append(call)
                calls = _dedupe_calls(calls)
                calls.extend(_marker_calls(unit_index, [str(non_spoken.get("text") or ""), spoken_raw], unit_sec, allowed_tools, calls))
                calls = _dedupe_calls(calls)
                _assign_call_ids(calls, unit_index)
                all_calls.extend(calls)

                for call in calls:
                    name = str(call.get("name") or "")
                    arguments = call.get("arguments")
                    try:
                        key = (unit_index, name, json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str))
                    except TypeError:
                        key = (unit_index, name, str(arguments))
                    if key in executed_keys:
                        tool_result = executed_keys[key]
                        call["result"] = tool_result
                        call["result_ok"] = bool(tool_result.get("ok"))
                        call["duplicate_execution"] = True
                    else:
                        if name not in allowed_tools.values():
                            tool_result = {"ok": False, "error": f"tool not in session schema: {name}"}
                        else:
                            tool_result = world.execute(name, arguments, unit_time_sec=unit_index * unit_sec)
                        executed_keys[key] = tool_result
                        call["result"] = tool_result
                        call["result_ok"] = bool(tool_result.get("ok"))
                        call["executed_at_unit"] = unit_index
                        result["tool_executions"].append(
                            {
                                "unit_index": unit_index,
                                "unit_time_sec": round(unit_index * unit_sec, 3),
                                "name": name,
                                "arguments": arguments,
                                "result": tool_result,
                                "tool_call_id": call.get("tool_call_id"),
                                "source": call.get("source", "fc_span"),
                            }
                        )
                    content = json.dumps({"tool": name, "ok": bool(tool_result.get("ok")), "result": tool_result}, ensure_ascii=False)
                    call_id = call.get("tool_call_id")
                    if call_id and call.get("source", "fc_span") == "fc_span":
                        pending_events.append({"call_id": str(call_id), "content": content})
                    else:
                        pending_events.append({"type": "standalone_event", "content": f"Tool result for {name}: {content}"})

                clean_spoken = _strip_markers(spoken_raw)
                result["units"].append(
                    {
                        "unit_index": unit_index,
                        "unit_time_sec": round(unit_index * unit_sec, 3),
                        "is_listen": is_listen,
                        "is_speaking": is_speaking,
                        "ls_decision": spoken.get("ls_decision"),
                        "p_speak": spoken.get("p_speak"),
                        "spoken_text": clean_spoken,
                        "spoken_text_raw": spoken_raw,
                        "spoken_full_text": clean_spoken,
                        "non_spoken_text": str(non_spoken.get("text") or ""),
                        "non_spoken_terminated": terminated,
                        "non_spoken_close_reason": non_spoken.get("close_reason"),
                        "non_spoken_budget_used": unit_budget,
                        "non_spoken_budget_state": unit_budget_state,
                        "n_video_tokens": int(prefill.get("n_video_tokens", 0)),
                        "n_audio_tokens": int(prefill.get("n_audio", 0)),
                        "tool_calls": calls,
                        "cost_sec": round(time.perf_counter() - unit_started, 3),
                    }
                )

            deduped_calls = _dedupe_calls(all_calls)
            result["tool_calls"] = deduped_calls
            if hasattr(fc, "decode_output_ids"):
                decoded = fc.decode_output_ids(tools=case.tools)
                dec_spoken = decoded.get("spoken_text")
                if dec_spoken is None:
                    dec_spoken = decoded.get("text")
                result["decoded"] = {
                    "spoken_text": _strip_markers(str(dec_spoken or "")),
                    "spoken_text_raw": str(dec_spoken or ""),
                    "think_text": decoded.get("think_text"),
                    "tool_calls": decoded.get("tool_calls") or [],
                    "n_output_tokens": len(decoded.get("output_ids") or []),
                }
            else:
                joined_spoken = " ".join(u["spoken_text"] for u in result["units"] if u.get("spoken_text")).strip()
                result["decoded"] = {"spoken_text": joined_spoken, "spoken_text_raw": joined_spoken, "think_text": "", "tool_calls": deduped_calls, "n_output_tokens": 0}
            result["clock"] = {"mode": "media", "unit_sec": unit_sec, "transport": "local_in_process_unit_loop", "media_units": total_units}
            result["success"] = True
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["traceback"] = traceback.format_exc()
            raise
        finally:
            try:
                fc.cleanup()
            except Exception:
                pass
            result["timing"] = {"total_sec": round(time.perf_counter() - started, 3), "generated_units": len(result["units"])}
        return result

    def _save_result(self, result: Dict[str, Any]) -> None:
        if not self.result_save_dir:
            return
        try:
            out_dir = Path(self.result_save_dir) / "cases" / str(result["slug"])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            eval_logger.warning(f"Failed to save MiniCPM-o 5.5 OmniLiveAct result for {result.get('slug')}: {exc}")

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res: List[str] = []

        def _collate(x):
            return x[0], x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding (MiniCPM-o 5.5 duplex)")
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        failed = 0
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]
            visuals = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
            gen_kwargs = all_gen_kwargs[0]
            for i, context in enumerate(contexts):
                visual = visuals[i] if i < len(visuals) else None
                try:
                    case = _load_case_from_visual(visual)
                    result = self._run_case(case, gen_kwargs=gen_kwargs)
                    self._save_result(result)
                    answer = json.dumps(result, ensure_ascii=False)
                except Exception as exc:
                    failed += 1
                    eval_logger.error(f"MiniCPM-o 5.5 OmniLiveAct generation failed for doc {doc_id[i]}: {exc}")
                    raise
                res.append(answer)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), answer)
                pbar.update(1)
        res = re_ords.get_original(res)
        pbar.close()
        if failed:
            eval_logger.warning(f"MiniCPM_O_55Duplex: {failed}/{len(requests)} requests failed")
        return res
