"""OmniLiveAct case, media, and deterministic tool-sandbox helpers.

Ported from the official OmniLiveAct evaluation code
(https://github.com/OpenBMB/OmniLiveAct, MIT License; dataset:
https://huggingface.co/datasets/openbmb/OmniLiveAct).  The model wrapper and
the task scorer share these helpers so both see the same tool results and
case metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_STOP = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "or",
    "is",
    "are",
    "be",
    "with",
    "at",
    "by",
    "from",
    "that",
    "this",
    "it",
    "as",
    "into",
    "my",
    "me",
    "i",
    "you",
    "your",
    "please",
    "number",
    "total",
    "exact",
    "currently",
    "current",
    "frame",
    "screen",
    "one",
    "some",
    "any",
}


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


@dataclass
class OmniLiveActCase:
    """One OmniLiveAct case loaded from ``case.json``."""

    case_id: str
    slug: str
    case_dir: Path
    question_text: str
    video_duration: float
    audio_duration: float
    system_prompt: str
    tools: List[Dict[str, Any]]
    question_type: str = "single_trigger_single_call"
    trigger_type: str = ""
    benchmark: str = ""
    task: str = ""
    instruction: Dict[str, Any] = field(default_factory=dict)
    question_turns: List[Dict[str, Any]] = field(default_factory=list)
    query_text: str = ""
    query_time_sec: float = 0.0
    expected_actions: List[Dict[str, Any]] = field(default_factory=list)
    forbidden_actions: List[Dict[str, Any]] = field(default_factory=list)
    reference_answers: List[Dict[str, Any]] = field(default_factory=list)
    annotations: Dict[str, Any] = field(default_factory=dict)
    evaluation: Dict[str, Any] = field(default_factory=dict)
    multi_turn: Dict[str, Any] = field(default_factory=dict)
    target_tools: List[str] = field(default_factory=list)
    distractor_tools: List[str] = field(default_factory=list)
    scoring_mode: str = "omniliveact"
    unit_sec: float = 1.0
    sample_rate: int = 16000

    @property
    def audio_path(self) -> Path:
        return self.case_dir / "audio_16k.wav"

    @property
    def frames_dir(self) -> Path:
        return self.case_dir / "frames"

    @property
    def video_path(self) -> Path:
        return self.case_dir / "video.mp4"


def load_omniliveact_case(case_dir: str | Path) -> OmniLiveActCase:
    """Load and normalize one OmniLiveAct case directory."""

    case_dir = Path(case_dir)
    meta = load_json(case_dir / "case.json")
    scoring_mode = str(meta.get("scoring_mode", "omniliveact"))
    if scoring_mode != "omniliveact":
        raise ValueError(f"{case_dir}: unsupported scoring_mode {scoring_mode!r}")

    turns: List[Dict[str, Any]] = []
    for idx, raw in enumerate(meta.get("question_turns") or meta.get("question_audio") or []):
        if not isinstance(raw, dict):
            continue
        turns.append(
            {
                **raw,
                "turn": int(raw.get("turn", idx + 1)),
                "t_sec": float(raw.get("t_sec", 0.0) or 0.0),
                "text": str(raw.get("text", "")),
                "delivery": str(raw.get("delivery", "text_event")),
                "audio_file": raw.get("file") or raw.get("audio_file"),
            }
        )

    raw_actions = meta.get("expected_actions") or (meta.get("annotations") or {}).get("actions") or []
    actions = [a for a in raw_actions if isinstance(a, dict)]
    actions.sort(key=lambda a: (float(a.get("trigger_time_sec", 0.0)), str(a.get("id", ""))))

    instruction = dict(meta.get("instruction") or {})
    instr_text = str(instruction.get("text") or meta.get("question_text") or (turns[0].get("text") if turns else ""))
    video_meta = meta.get("video") or {}
    video_duration = float(video_meta.get("duration_sec") or meta.get("video_duration", 0.0) or 0.0)
    audio_duration = float(meta.get("audio_duration", video_duration) or video_duration)
    annotations = dict(meta.get("annotations") or {})
    evaluation = dict(meta.get("evaluation") or {})
    source = meta.get("source") if isinstance(meta.get("source"), dict) else {}

    return OmniLiveActCase(
        case_id=str(meta["case_id"]),
        slug=str(meta["slug"]),
        case_dir=case_dir,
        question_text=instr_text,
        video_duration=video_duration,
        audio_duration=audio_duration,
        system_prompt=str(meta.get("system_prompt", "")),
        tools=list(meta.get("tools") or []),
        question_type=str(meta.get("question_type") or "single_trigger_single_call"),
        trigger_type=str(meta.get("trigger_type") or annotations.get("trigger_type") or ""),
        benchmark=str(source.get("benchmark") or meta.get("benchmark") or ""),
        task=str(source.get("task") or meta.get("task") or ""),
        instruction=instruction,
        question_turns=turns,
        query_text=str(meta.get("query_text", "")),
        query_time_sec=float(meta.get("query_time_sec", 0.0) or 0.0),
        expected_actions=actions,
        forbidden_actions=[a for a in (meta.get("forbidden_actions") or annotations.get("forbidden_actions") or []) if isinstance(a, dict)],
        reference_answers=[a for a in (meta.get("reference_answers") or annotations.get("reference_answers") or []) if isinstance(a, dict)],
        annotations=annotations,
        evaluation=evaluation,
        multi_turn=dict(meta.get("multi_turn") or annotations.get("question_type_contract") or {}),
        target_tools=list(meta.get("target_tools") or []),
        distractor_tools=list(meta.get("distractor_tools") or []),
        unit_sec=float(meta.get("unit_sec", annotations.get("unit_sec", 1.0)) or 1.0),
        sample_rate=int(meta.get("sample_rate", annotations.get("sample_rate", 16000)) or 16000),
    )


def load_audio_16k(path: str | Path) -> np.ndarray:
    """Load a mono 16 kHz waveform as float32."""

    import wave

    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getnchannels() == 1 and handle.getsampwidth() == 2 and handle.getframerate() == 16000:
                pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
                return (pcm.astype(np.float32) / np.float32(32768.0)).reshape(-1)
    except (wave.Error, EOFError):
        pass

    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(f"load_audio_16k: {path} is not a 16 kHz mono 16-bit WAV and librosa is not installed") from exc
    audio, sample_rate = librosa.load(str(path), sr=16000, mono=True)
    if int(sample_rate) != 16000:
        raise ValueError(f"expected 16 kHz audio, got {sample_rate}")
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def load_frames(frames_dir: str | Path) -> List[Any]:
    """Load 1 fps JPEG frames as PIL RGB images."""

    from PIL import Image

    paths = sorted(Path(frames_dir).glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no .jpg frames in {frames_dir}")
    return [Image.open(path).convert("RGB") for path in paths]


def audio_unit_count(duration_sec: float, unit_sec: float) -> int:
    return max(1, int(math.ceil(duration_sec / unit_sec)))


def iter_audio_units(audio: np.ndarray, unit_samples: int, total_units: int) -> List[np.ndarray]:
    chunks: List[np.ndarray] = []
    for index in range(total_units):
        start = index * unit_samples
        chunk = audio[start : start + unit_samples]
        if chunk.size < unit_samples:
            chunk = np.pad(chunk, (0, unit_samples - chunk.size))
        chunks.append(np.ascontiguousarray(chunk, dtype=np.float32))
    return chunks


def frame_for_unit(frames: List[Any], unit_index: int) -> Any:
    return frames[min(unit_index, len(frames) - 1)]


# ---------------------------------------------------------------------------
# Argument normalization (used by the deterministic tool sandbox)
# ---------------------------------------------------------------------------


def _norm(value: Any) -> str:
    text = str(value if value is not None else "").lower().replace("_", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(value: Any) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(value if value is not None else "").lower().replace("_", " "))


def _content_tokens(value: Any) -> List[str]:
    toks = [t for t in _tokens(value) if t not in _STOP and len(t) > 1]
    return toks or [t for t in _tokens(value) if len(t) > 1]


def _stem_token(t: str) -> str:
    if len(t) > 6 and t.endswith("fully"):
        return t[:-5]
    if len(t) > 5 and t.endswith("ies"):
        return t[:-3] + "y"
    for suf in ("ing", "ed", "ly"):
        if len(t) > len(suf) + 2 and t.endswith(suf):
            base = t[: -len(suf)]
            if len(base) > 2 and base[-1] == base[-2] and suf in ("ing", "ed"):
                base = base[:-1]
            return base
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def args_values_equal(expected: Any, actual: Any) -> bool:
    """Compare one expected argument value to a predicted value (normalized)."""

    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(expected) == bool(actual)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            if isinstance(actual, str):
                nums = _NUMBER_RE.findall(actual)
                if not nums:
                    return False
                actual_num = float(nums[0])
            else:
                actual_num = float(actual)
            return math.isclose(float(expected), actual_num, rel_tol=0.02, abs_tol=0.02)
        except Exception:
            return False
    if isinstance(expected, str) and isinstance(actual, str):
        ne, na = _norm(expected), _norm(actual)
        if ne == na:
            return True
        if not ne or not na:
            return False
        if ne in na or na in ne:
            return True
        exp_t = _content_tokens(expected)
        act_t = set(_content_tokens(actual))
        if exp_t and act_t:
            cov = sum(1 for t in exp_t if t in act_t) / len(exp_t)
            if cov >= 0.5:
                return True
        return False
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(args_values_equal(a, b) for a, b in zip(expected, actual))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(args_values_equal(expected[k], actual[k]) for k in expected)
    return _norm(expected) == _norm(actual)


class OmniLiveActToolWorld:
    """Case-aware deterministic tool sandbox from the official harness."""

    def __init__(self) -> None:
        self.case: Optional[OmniLiveActCase] = None
        self._schemas: Dict[str, Dict[str, Any]] = {}
        self._expected_entries: List[Dict[str, Any]] = []

    def set_case(self, case: OmniLiveActCase) -> None:
        self.case = case
        self._schemas = {}
        for t in getattr(case, "tools", []) or []:
            fn = (t or {}).get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                self._schemas[str(fn["name"])] = fn.get("parameters") or {}
        self._expected_entries = []
        for act in getattr(case, "expected_actions", []) or []:
            if not isinstance(act, dict):
                continue
            chain = act.get("tool_chain") if isinstance(act.get("tool_chain"), list) else []
            if act.get("tool_plan_mode") == "chain" and len(chain) > 1:
                steps = []
                for idx, st in enumerate(chain):
                    if not isinstance(st, dict):
                        continue
                    steps.append(
                        {
                            "step": st.get("step", idx + 1),
                            "tool": str(st.get("tool") or "").strip(),
                            "args": st.get("expected_args") if isinstance(st.get("expected_args"), dict) else (st.get("args") or {}),
                            "expected_tool_result": st.get("expected_tool_result") or st.get("initial_tool_result") or "",
                            "argument_links": st.get("argument_links") or {},
                        }
                    )
                for idx, st in enumerate(steps):
                    etr = str(st.get("expected_tool_result") or "").strip()
                    if not etr:
                        linked_val = None
                        for later in steps[idx + 1 :]:
                            if not isinstance(later.get("argument_links"), dict):
                                continue
                            for arg_key, link in later["argument_links"].items():
                                if str(link).startswith(f"step{st['step']}."):
                                    linked_val = (later.get("args") or {}).get(arg_key)
                                    if linked_val is not None:
                                        break
                            if linked_val is not None:
                                break
                        if linked_val is not None:
                            etr = f"Status: success. {st['tool']} returned: {linked_val}"
                        else:
                            etr = f"Status: success. {st['tool']} returned result ID {st['tool']}-RESULT-001 for input {json.dumps(st.get('args') or {}, ensure_ascii=False, sort_keys=True)}."
                    self._expected_entries.append(
                        {
                            "action_id": act.get("id"),
                            "step": st.get("step"),
                            "tool": st.get("tool"),
                            "args": st.get("args") or {},
                            "expected_tool_result": etr,
                            "trigger_time_sec": float(act.get("trigger_time_sec") or 0.0),
                            "action": act,
                            "kind": "chain_step",
                        }
                    )
            else:
                tool = str(act.get("tool") or "").strip()
                etr = str(act.get("expected_tool_result") or act.get("initial_tool_result") or "").strip()
                if not etr:
                    etr = f"Status: success. {tool} returned result ID {tool}-RESULT-001 for input {json.dumps(act.get('args') or {}, ensure_ascii=False, sort_keys=True)}."
                self._expected_entries.append(
                    {
                        "action_id": act.get("id"),
                        "step": 1,
                        "tool": tool,
                        "args": act.get("args") or {},
                        "expected_tool_result": etr,
                        "trigger_time_sec": float(act.get("trigger_time_sec") or 0.0),
                        "action": act,
                        "kind": "action",
                    }
                )

    def _validate_args(self, name: str, arguments: Any) -> List[str]:
        errs: List[str] = []
        schema = self._schemas.get(name)
        if schema is None:
            return [f"tool not exposed in session schema: {name}"]
        if not isinstance(arguments, dict):
            return ["arguments must be a JSON object"]
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        extra = [k for k in arguments if k not in props]
        missing = [k for k in required if k not in arguments]
        if extra:
            errs.append(f"unexpected argument(s): {extra}")
        if missing:
            errs.append(f"missing required argument(s): {missing}")
        for key, value in arguments.items():
            spec = props.get(key)
            if not isinstance(spec, dict):
                continue
            if isinstance(spec.get("enum"), list) and value not in spec["enum"]:
                errs.append(f"argument '{key}' must be one of {spec['enum']}")
            typ = spec.get("type")
            if typ == "string" and not isinstance(value, str):
                errs.append(f"argument '{key}' must be string")
            elif typ == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
                errs.append(f"argument '{key}' must be integer")
            elif typ == "number" and not isinstance(value, (int, float)):
                errs.append(f"argument '{key}' must be number")
            elif typ == "boolean" and not isinstance(value, bool):
                errs.append(f"argument '{key}' must be boolean")
            elif typ == "array" and not isinstance(value, list):
                errs.append(f"argument '{key}' must be array")
            elif typ == "object" and not isinstance(value, dict):
                errs.append(f"argument '{key}' must be object")
        return errs

    def _match_expected(self, name: str, args: Dict[str, Any], time_sec: Optional[float] = None) -> Optional[Dict[str, Any]]:
        matches = []
        for entry in self._expected_entries:
            if entry.get("tool") != name:
                continue
            exp_args = entry.get("args") or {}
            if not isinstance(exp_args, dict):
                continue
            ok = True
            for k, ev in exp_args.items():
                if k not in args or not args_values_equal(ev, args.get(k)):
                    ok = False
                    break
            if ok:
                matches.append(entry)
        if not matches:
            return None
        if time_sec is None:
            matches.sort(key=lambda e: (float(e.get("trigger_time_sec") or 0.0), int(e.get("step") or 1)))
        else:
            t = float(time_sec)
            matches.sort(key=lambda e: (abs(t - float(e.get("trigger_time_sec") or 0.0)), float(e.get("trigger_time_sec") or 0.0), int(e.get("step") or 1)))
        return matches[0]

    def execute(self, name: str, arguments: Any, unit_time_sec: Optional[float] = None) -> Dict[str, Any]:
        name = str(name or "").strip()
        args = arguments if isinstance(arguments, dict) else {}
        errs = self._validate_args(name, args)
        if errs:
            return {"ok": False, "status": "error", "tool": name, "error": "; ".join(errs)}
        exp = self._match_expected(name, args, time_sec=unit_time_sec)
        if exp is not None:
            text = str(exp.get("expected_tool_result") or "").strip()
            digest = hashlib.sha1(json.dumps([name, args], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:8].upper()
            return {
                "ok": True,
                "status": "success",
                "tool": name,
                "result_id": f"{name}-{digest}",
                "text": text,
                "matched_action_id": exp.get("action_id"),
                "matched_step": exp.get("step"),
            }
        digest = hashlib.sha1(json.dumps([name, args], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:8].upper()
        return {
            "ok": True,
            "status": "success",
            "tool": name,
            "result_id": f"{name}-{digest}",
            "text": (f"Status: success. {name} completed with result ID {name}-{digest} for input {json.dumps(args, ensure_ascii=False, sort_keys=True)}."),
            "matched_action_id": None,
        }
