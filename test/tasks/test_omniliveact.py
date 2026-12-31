import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lmms_eval.llm_judge import Response
from lmms_eval.models.model_utils.omniliveact import load_omniliveact_case
from lmms_eval.tasks.omniliveact import judge as judge_mod
from lmms_eval.tasks.omniliveact import scoring as scoring_mod
from lmms_eval.tasks.omniliveact import utils as task_utils
from lmms_eval.tasks.omniliveact.task import _build_rows, resolve_omniliveact_data_root


def _case_meta():
    return {
        "case_id": "synthetic",
        "slug": "synthetic_case",
        "schema_version": "test",
        "scoring_mode": "omniliveact",
        "question_type": "same_query_multi_trigger",
        "trigger_type": "V",
        "question_text": "Watch and act.",
        "system_prompt": "Slot prompt with tools.",
        "tools": [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "play_alert", "parameters": {"type": "object", "properties": {"level": {"type": "string", "enum": ["info", "urgent"]}}, "required": ["level"]}}},
        ],
        "question_turns": [{"turn": 1, "t_sec": 0.0, "text": "Watch and act.", "delivery": "text_event"}],
        "expected_actions": [
            {"id": "A1", "phase": "initial", "trigger_time_sec": 10.0, "tool": "get_weather", "args": {"city": "Beijing"}, "response_mode": "tool_only"},
            {"id": "A2", "phase": "initial", "trigger_time_sec": 20.5, "tool": "play_alert", "args": {"level": "info"}, "response_mode": "tool_only"},
        ],
        "video_duration": 40.0,
        "annotations": {"unit_sec": 1.0, "sample_rate": 16000},
        "evaluation": {"trigger_window_sec": 2.0},
        "multi_turn": {"enabled": False},
    }


def _write_case(root: Path) -> Path:
    case_dir = root / "cases" / "synthetic_case"
    (case_dir / "frames").mkdir(parents=True)
    (case_dir / "case.json").write_text(json.dumps(_case_meta()), encoding="utf-8")
    (case_dir / "video.mp4").write_bytes(b"")
    (case_dir / "frames" / "000001.jpg").write_bytes(b"")
    (root / "manifest.json").write_text(json.dumps({"cases": [{"case_id": "synthetic", "slug": "synthetic_case"}]}), encoding="utf-8")
    return case_dir


def _call(t, name, args, ok=True):
    return {"unit_index": int(t), "unit_time_sec": float(t), "name": name, "arguments": args, "result": {"ok": ok, "text": "result"}, "result_ok": ok}


class FakeJudge:
    def __init__(self, scores=None):
        self.scores = scores or {}
        self.calls = []

    def judge(self, case, action, expected_steps, predicted_steps):
        self.calls.append((action.get("id"), expected_steps, predicted_steps))
        score = float(self.scores.get(action.get("id"), 5.0))
        return {"score": score, "correct": score >= 4.0, "reason": "fake", "judge_source": "llm", "judge_model": "fake", "judge_steps": predicted_steps}


def _case(tmp_path):
    return load_omniliveact_case(_write_case(tmp_path))


def test_omniliveact_task_loads_from_yaml(tmp_path, monkeypatch):
    _write_case(tmp_path)
    monkeypatch.setenv("OMNILIVEACT_DATA", str(tmp_path))
    from lmms_eval.tasks import TaskManager, get_task_dict

    task_dict = get_task_dict(["omniliveact"], TaskManager(verbosity="ERROR"), task_type="simple")
    task = task_dict["omniliveact"]
    assert len(task.dataset["test"]) == 1
    doc = task.dataset["test"][0]
    assert task.doc_to_visual(doc) == [doc["video_path"]]
    assert task.doc_to_text(doc) == "Slot prompt with tools."
    assert set(task.aggregation()) == {
        "omniliveact_task_pass_at_1",
        "omniliveact_action_pass_at_1",
        "omniliveact_trigger_timing_accuracy",
        "omniliveact_tool_name_accuracy",
        "omniliveact_argument_semantic_pass_rate",
    }


def test_omniliveact_scoring_exact(tmp_path):
    case = _case(tmp_path)
    result = {"tool_calls": [_call(10.0, "get_weather", {"city": "Beijing"}), _call(20.5, "play_alert", {"level": "info"})]}
    judge = FakeJudge()
    metrics = scoring_mod.score_result(result, case, judge)
    assert metrics["task_pass"] == 1
    assert metrics["action_pass"] == 2
    assert metrics["timing_pm2_hits"] == 2
    assert metrics["tool_name_correct"] == 2
    assert metrics["args_judged"] == 2
    assert metrics["args_pass_ge4"] == 2
    assert len(judge.calls) == 2


def test_omniliveact_timing_vs_tool_pairing_windows(tmp_path):
    case = _case(tmp_path)
    # A2 is 2.1 s late: outside the ±2 s time/pass window but inside the ±3 s tool metric window.
    result = {"tool_calls": [_call(10.0, "get_weather", {"city": "Beijing"}), _call(22.6, "play_alert", {"level": "info"})]}
    judge = FakeJudge()
    metrics = scoring_mod.score_result(result, case, judge)
    assert metrics["task_pass"] == 0
    assert metrics["action_pass"] == 1
    assert metrics["timing_pm2_hits"] == 1
    assert metrics["tool_name_correct"] == 2
    assert metrics["args_judged"] == 2
    assert metrics["args_pass_ge4"] == 2


def test_omniliveact_wrong_tool_still_counts_for_timing(tmp_path):
    case = _case(tmp_path)
    result = {"tool_calls": [_call(10.0, "wrong_tool", {}), _call(20.5, "play_alert", {"level": "info"})]}
    judge = FakeJudge()
    metrics = scoring_mod.score_result(result, case, judge)
    assert metrics["timing_pm2_hits"] == 2
    assert metrics["tool_name_correct"] == 1
    assert metrics["action_pass"] == 1
    assert metrics["task_pass"] == 0
    assert metrics["args_judged"] == 1
    assert metrics["args_pass_ge4"] == 1


def test_omniliveact_argument_threshold_and_all_actions_required(tmp_path):
    case = _case(tmp_path)
    result = {"tool_calls": [_call(10.0, "get_weather", {"city": "Beijing"}), _call(20.5, "play_alert", {"level": "info"})]}
    judge = FakeJudge({"A2": 3.0})
    metrics = scoring_mod.score_result(result, case, judge)
    assert metrics["action_pass"] == 1
    assert metrics["task_pass"] == 0
    assert metrics["args_judged"] == 2
    assert metrics["args_pass_ge4"] == 1


def test_omniliveact_multi_turn_phase_window(tmp_path):
    case_dir = tmp_path / "cases" / "synthetic_case"
    case_dir.mkdir(parents=True)
    meta = _case_meta()
    meta["question_type"] = "multi_turn_override"
    meta["multi_turn"] = {"enabled": True, "turn2_sec": 20.0}
    meta["expected_actions"] = [
        {"id": "A1", "phase": "initial", "trigger_time_sec": 19.0, "tool": "get_weather", "args": {"city": "Beijing"}, "response_mode": "tool_only"},
        {"id": "A2", "phase": "B", "trigger_time_sec": 26.0, "tool": "play_alert", "args": {"level": "info"}, "response_mode": "tool_only"},
    ]
    (case_dir / "case.json").write_text(json.dumps(meta), encoding="utf-8")
    case = load_omniliveact_case(case_dir)
    # A1 is inside ±2s of its trigger but after turn2_sec, so it belongs to the next phase.
    result = {"tool_calls": [_call(20.5, "get_weather", {"city": "Beijing"}), _call(26.0, "play_alert", {"level": "info"})]}
    metrics = scoring_mod.score_result(result, case, FakeJudge())
    assert metrics["task_pass"] == 0
    assert metrics["action_pass"] == 1
    assert metrics["timing_pm2_hits"] == 2


def test_omniliveact_task_loader_and_doc_hooks(tmp_path):
    _write_case(tmp_path)
    root = resolve_omniliveact_data_root({"data_root": str(tmp_path)})
    rows = _build_rows(root)
    assert len(rows) == 1
    row = rows[0]
    assert row["slug"] == "synthetic_case"
    assert row["n_actions"] == 2
    assert task_utils.omniliveact_doc_to_visual(row) == [row["video_path"]]
    assert task_utils.omniliveact_doc_to_text(row) == "Slot prompt with tools."


def test_omniliveact_process_results_and_aggregate(tmp_path, monkeypatch):
    case_dir = _write_case(tmp_path)
    case = load_omniliveact_case(case_dir)
    result = {
        "success": True,
        "tool_calls": [_call(10.0, "get_weather", {"city": "Beijing"}), _call(20.5, "play_alert", {"level": "info"})],
    }
    monkeypatch.setattr(task_utils, "_ARG_JUDGE", FakeJudge())
    doc = {"case_dir": str(case_dir), "video_path": str(case_dir / "video.mp4"), "system_prompt": case.system_prompt}
    metrics = task_utils.omniliveact_process_results(doc, [json.dumps(result)])
    assert metrics["omniliveact_task_pass_at_1"] == {"num": 1, "den": 1}
    assert metrics["omniliveact_action_pass_at_1"] == {"num": 2, "den": 2}
    assert metrics["omniliveact_trigger_timing_accuracy"] == {"num": 2, "den": 2}
    assert metrics["omniliveact_tool_name_accuracy"] == {"num": 2, "den": 2}
    assert metrics["omniliveact_argument_semantic_pass_rate"] == {"num": 2, "den": 2}
    assert task_utils.omniliveact_ratio_aggregate([{"num": 1, "den": 2}, {"num": 2, "den": 3}]) == pytest.approx(60.0)
    assert task_utils.omniliveact_ratio_aggregate([{"num": 0, "den": 0}]) == 0.0


def test_omniliveact_process_results_rejects_generation_error(tmp_path, monkeypatch):
    case_dir = _write_case(tmp_path)
    monkeypatch.setattr(task_utils, "_ARG_JUDGE", FakeJudge())
    with pytest.raises(RuntimeError, match="generation failed"):
        task_utils.omniliveact_process_results({"case_dir": str(case_dir)}, [json.dumps({"error": "boom"})])


def test_omniliveact_process_results_rejects_unreadable_reply(tmp_path, monkeypatch):
    case_dir = _write_case(tmp_path)
    monkeypatch.setattr(task_utils, "_ARG_JUDGE", FakeJudge())
    with pytest.raises(ValueError, match="not JSON"):
        task_utils.omniliveact_process_results({"case_dir": str(case_dir)}, ["not a json reply"])


def test_omniliveact_schema_precheck():
    tool_map = {
        "lookup": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query", "limit"],
        }
    }
    expected = [{"step": 1, "tool": "lookup", "args": {"query": "x"}}]
    predicted = [{"step": 1, "tool": "lookup", "args": {"query": 3, "extra": 1}}]
    issues = judge_mod._schema_precheck(tool_map, expected, predicted)
    assert any("missing required key" in issue for issue in issues)
    assert any("unexpected extra key" in issue for issue in issues)
    assert any("type int != string" in issue for issue in issues)
    assert judge_mod._schema_precheck(tool_map, expected, [{"step": 1, "tool": "lookup", "args": {"query": "x", "limit": 1}}]) == []


def test_omniliveact_judge_uses_llm_judge_and_disk_cache(tmp_path, monkeypatch):
    class _Server:
        def __init__(self):
            self.calls = 0

        def is_available(self):
            return True

        def evaluate(self, request):
            self.calls += 1
            self.last_request = request
            return Response(content='```json\n{"score": 4, "correct": true, "schema_valid": true, "reason": "ok"}\n```', model_used="fake-judge", success=True)

    server = _Server()
    monkeypatch.setattr(judge_mod, "get_server", lambda server_name, config=None: server)
    cache_path = tmp_path / "arg_judge_cache.jsonl"
    judge = judge_mod.LLMArgJudge(model="fake-judge", cache_path=cache_path)
    case = SimpleNamespace(
        case_id="synthetic",
        question_text="Watch and act.",
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}],
        question_turns=[{"text": "Watch and act."}],
    )
    action = {"id": "A1", "tool": "lookup", "args": {"query": "x"}, "trigger_condition": "event", "expected_tool_result": "ok"}
    expected = [{"step": 1, "tool": "lookup", "args": {"query": "x"}}]
    predicted = [{"step": 1, "tool": "lookup", "args": {}}]
    first = judge.judge(case, action, expected, predicted)
    second = judge.judge(case, action, expected, predicted)
    assert first["score"] == 4.0 and first["judge_source"] == "llm"
    assert second["cached"] is True
    assert server.calls == 1
    prompt = server.last_request.messages[0]["content"]
    assert "DETERMINISTIC SCHEMA PRECHECK" in prompt
    assert "missing required key" in prompt
    assert cache_path.is_file()
