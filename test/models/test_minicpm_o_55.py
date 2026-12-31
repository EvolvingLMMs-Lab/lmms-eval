import inspect
import json
import wave
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from lmms_eval.api.model import lmms
from lmms_eval.models import get_model, get_model_manifest
from lmms_eval.models.model_utils.omniliveact import load_omniliveact_case
from lmms_eval.models.simple.minicpm_o_55_duplex import (
    MiniCPM_O_55Duplex,
    _load_case_from_visual,
    _marker_calls,
    _span_to_call,
    _strip_markers,
)


def _make_case_dir(tmp_path: Path) -> Path:
    case_dir = tmp_path / "synthetic_case"
    (case_dir / "frames").mkdir(parents=True)
    with wave.open(str(case_dir / "audio_16k.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000)
    Image.new("RGB", (8, 8), (0, 0, 0)).save(case_dir / "frames" / "000001.jpg", format="JPEG")
    (case_dir / "video.mp4").write_bytes(b"")
    meta = {
        "case_id": "synthetic",
        "slug": "synthetic_case",
        "schema_version": "test",
        "scoring_mode": "omniliveact",
        "question_type": "single_trigger_single_call",
        "trigger_type": "V",
        "question_text": "Call get_time when ready.",
        "system_prompt": "You are a helpful streaming assistant.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Return the current time.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            }
        ],
        "question_turns": [{"turn": 1, "t_sec": 0.0, "text": "Call get_time when ready.", "delivery": "text_event"}],
        "expected_actions": [],
        "video_duration": 1.0,
        "annotations": {"unit_sec": 1.0, "sample_rate": 16000},
        "evaluation": {"trigger_window_sec": 2.0},
    }
    (case_dir / "case.json").write_text(json.dumps(meta), encoding="utf-8")
    return case_dir


class _Protocol:
    class O5SystemTextSegment:
        def __init__(self, text=""):
            self.text = text

    class O5SystemContent:
        def __init__(self, segments=None, tools=None):
            self.segments = segments or []
            self.tools = tools or []


class _FakeFC:
    def __init__(self, spans):
        self.spans = spans
        self.prepare_args = None
        self.prefills = []
        self.non_spoken_budgets = []
        self.cleanup_calls = 0
        self.cur_unit = -1
        self.cur_unit_index = -1

    def cleanup(self):
        self.cleanup_calls += 1

    def prepare(self, system_content, tts_prompt_audio_path=None, generate_audio=None, input_mode="audio"):
        self.prepare_args = {
            "system_content": system_content,
            "tts_prompt_audio_path": tts_prompt_audio_path,
            "generate_audio": generate_audio,
            "input_mode": input_mode,
        }
        return {"prefill_ids": [1, 2, 3], "generate_audio": False, "has_system_audio": False, "input_mode": input_mode}

    def streaming_prefill(self, audio_waveform=None, frame_list=None, tool_responses=None, sample_rate=16000):
        self.cur_unit += 1
        self.prefills.append({"audio": audio_waveform, "frames": frame_list, "events": tool_responses, "sr": sample_rate})
        return {"n_video_tokens": 66, "n_audio": 10}

    def streaming_spoken_generate(self, max_tokens=64, decode_mode="greedy", tts_pad_protocol="revised", decoding_policy="constrained_decoding"):
        if self.cur_unit == 1:
            return {"is_speaking": True, "is_listen": False, "ls_decision": "speak", "p_speak": 0.9, "spoken_text": "It is noon."}
        return {"is_speaking": False, "is_listen": True, "ls_decision": "listen", "p_speak": 0.01, "spoken_text": ""}

    def streaming_non_spoken_generate(self, max_tokens=None, decode_mode="greedy", decoding_policy="constrained_decoding", close_reason=None):
        if close_reason is not None:
            return {}
        self.non_spoken_budgets.append((self.cur_unit, max_tokens))
        return {"terminated": True, "close_reason": "eos", "text": "", "closed_spans": self.spans.get(self.cur_unit, [])}

    def finalize_unit(self):
        return {"closed_spans": []}

    def decode_output_ids(self, tools=None):
        return {"spoken_text": "It is noon.", "think_text": "", "tool_calls": [{"name": "get_time", "arguments": {}}], "output_ids": [11, 12]}


def _make_wrapper(fc: _FakeFC) -> MiniCPM_O_55Duplex:
    wrapper = MiniCPM_O_55Duplex.__new__(MiniCPM_O_55Duplex)
    lmms.__init__(wrapper)
    wrapper._fc = fc
    wrapper._model = SimpleNamespace(config=SimpleNamespace(_name_or_path="fake/model"))
    wrapper.generate_audio = False
    wrapper.decode_mode = "greedy"
    wrapper.default_budget = 512
    wrapper.listen_budget = 45
    wrapper.speak_budget = 25
    wrapper.max_spoken_tokens = 64
    wrapper.drain_units = 5
    wrapper.decoding_policy = "constrained_decoding"
    wrapper.tts_pad_protocol = "revised"
    wrapper.result_save_dir = None
    return wrapper


def test_minicpm_o_55_registration_and_defaults():
    manifest = get_model_manifest("minicpm_o_55_duplex")
    assert manifest.simple_class_path == "lmms_eval.models.simple.minicpm_o_55_duplex.MiniCPM_O_55Duplex"
    assert get_model("minicpm_o_55_duplex") is MiniCPM_O_55Duplex
    assert get_model("minicpm_o_55") is MiniCPM_O_55Duplex

    params = inspect.signature(MiniCPM_O_55Duplex.__init__).parameters
    assert params["pretrained"].default == "openbmb/MiniCPM-o-5_5"
    assert params["decode_mode"].default == "greedy"
    assert params["listen_budget"].default == 45
    assert params["speak_budget"].default == 25
    assert params["max_spoken_tokens"].default == 64


def test_minicpm_o_55_marker_and_span_helpers():
    assert _strip_markers('Hi <call:get_time("now")> there') == "Hi there"
    recovered = _marker_calls(3, ['<call:get_time("now")>'], 1.0, {"get_time": "get_time"}, [])
    assert recovered[0]["name"] == "get_time"
    assert recovered[0]["arguments"] == {"query": "now"}
    assert recovered[0]["source"] == "marker_recovery"
    existing = [{"name": "get_time", "arguments": {}}]
    assert _marker_calls(3, ['<call:get_time("now")>'], 1.0, {"get_time": "get_time"}, existing) == []
    assert existing[0]["arguments"] == {"query": "now"}

    span = {"type": "tool_call", "tool_call": {"name": "lookup", "arguments": '{"q": "x"}'}}
    call = _span_to_call(2, span, 1.0)
    assert call["unit_time_sec"] == 2.0
    assert call["name"] == "lookup"
    assert call["arguments"] == {"q": "x"}


def test_minicpm_o_55_run_case_streams_tools_and_validates_budget(tmp_path):
    case = load_omniliveact_case(_make_case_dir(tmp_path))
    span = {"type": "tool_call", "tool_call": {"name": "get_time", "arguments": {}}}
    fc = _FakeFC({0: [span]})
    wrapper = _make_wrapper(fc)

    result = wrapper._run_case(case, protocol_module=_Protocol)

    assert result["success"] is True
    assert result["total_units"] == 6
    assert len(result["units"]) == 6
    assert result["non_spoken_budget_policy"] == {"default": 512, "listening": 45, "speaking": 25}
    assert fc.prepare_args["input_mode"] == "omni"
    assert fc.prepare_args["system_content"].tools == case.tools
    assert fc.prepare_args["system_content"].segments[0].text == case.system_prompt
    assert fc.non_spoken_budgets == [(0, 45), (1, 25), (2, 45), (3, 45), (4, 45), (5, 45)]
    assert len(fc.prefills[0]["audio"]) == 16000
    assert len(fc.prefills[0]["frames"]) == 1
    assert fc.prefills[0]["events"] == [{"type": "standalone_event", "content": "User instruction (turn 1): Call get_time when ready."}]
    tool_events = fc.prefills[1]["events"]
    assert tool_events and tool_events[0]["call_id"] == "call_0_0"
    assert json.loads(tool_events[0]["content"])["tool"] == "get_time"
    assert result["tool_calls"][0]["name"] == "get_time"
    assert result["tool_executions"][0]["name"] == "get_time"
    assert result["units"][1]["spoken_text"] == "It is noon."


def test_load_case_from_visual_accepts_video_or_case_dir(tmp_path):
    case_dir = _make_case_dir(tmp_path)
    assert _load_case_from_visual([str(case_dir / "video.mp4")]).slug == "synthetic_case"
    assert _load_case_from_visual([str(case_dir)]).slug == "synthetic_case"
    try:
        _load_case_from_visual([str(tmp_path / "missing.mp4")])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for missing OmniLiveAct media")
