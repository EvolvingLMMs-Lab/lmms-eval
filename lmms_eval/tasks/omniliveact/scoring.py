"""OmniLiveAct metric computation for lmms-eval.

Ported from the official OmniLiveAct scorer
(https://github.com/OpenBMB/OmniLiveAct, MIT License).  The five public
metrics are:

* Task Pass@1 — every expected action satisfies ±2 s timing, exact tool name,
  and LLM argument-judge score >= 4.
* Action Pass@1 — the same three conditions at the individual expected-action
  level.
* Trigger Timing Accuracy ±2 s — any predicted tool call within ±2 s of the
  expected trigger time.
* Tool Name Accuracy — exact tool-name match among actions paired within ±3 s.
* Argument Semantic Pass Rate — share of tool-name-correct calls with LLM
  argument score >= 4 (0–5 scale).

The deterministic action matching below mirrors the official scorer, including
call de-duplication, chain tools, and multi-turn phase windows.  Argument
scores come from the LLM judge in ``judge.py``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from lmms_eval.models.model_utils.omniliveact import OmniLiveActCase, args_values_equal


def _parse_args(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return {"_raw": value}
        return dict(parsed) if isinstance(parsed, dict) else {"_raw": parsed}
    return {"_raw": value}


def _call_records(result: Dict[str, Any], unit_sec: float = 1.0) -> List[Dict[str, Any]]:
    """Extract, parse, and chronologically sort predicted tool-call records."""

    records: List[Dict[str, Any]] = []
    raw_calls = result.get("tool_calls") or []
    if not raw_calls:
        raw_calls = []
        for unit in result.get("units") or []:
            if not isinstance(unit, dict):
                continue
            for raw in unit.get("tool_calls") or []:
                if not isinstance(raw, dict):
                    continue
                merged = dict(raw)
                merged.setdefault("unit_index", unit.get("unit_index", 0))
                if merged.get("unit_time_sec") is None:
                    merged["unit_time_sec"] = unit.get("unit_time_sec")
                raw_calls.append(merged)
    for idx, raw in enumerate(raw_calls):
        if not isinstance(raw, dict):
            continue
        args = _parse_args(raw.get("arguments"))
        unit_index = int(raw.get("unit_index", 0) or 0)
        t = raw.get("unit_time_sec")
        t = float(t) if isinstance(t, (int, float)) else unit_index * unit_sec
        res = raw.get("result")
        res_text = ""
        if isinstance(res, dict):
            res_text = str(res.get("text") or res.get("message") or res.get("result") or "").strip()
            if not res_text:
                res_text = json.dumps(res, ensure_ascii=False, sort_keys=True)
        elif res is not None:
            res_text = str(res).strip()
        ok = bool(raw.get("result_ok"))
        if isinstance(res, dict) and "ok" in res:
            ok = ok and bool(res.get("ok"))
        ok = ok and bool(res_text)
        records.append(
            {
                "index": idx,
                "unit_index": unit_index,
                "unit_time_sec": round(t, 3),
                "name": str(raw.get("name") or "").strip(),
                "arguments": args,
                "arguments_text": json.dumps(args, ensure_ascii=False, sort_keys=True),
                "tool_call_id": raw.get("tool_call_id"),
                "wire": raw.get("wire"),
                "source": raw.get("source", "fc_span"),
                "error": raw.get("error"),
                "result": res,
                "result_text": res_text,
                "result_ok": ok,
                "matched_action_id": None,
                "matched_step": None,
            }
        )
    records.sort(key=lambda c: (c["unit_time_sec"], c["unit_index"], c["index"]))
    for i, c in enumerate(records):
        c["order"] = i
    return records


def _action_steps(action: Dict[str, Any]) -> List[Dict[str, Any]]:
    chain = action.get("tool_chain") if isinstance(action.get("tool_chain"), list) else []
    if action.get("tool_plan_mode") == "chain" and len(chain) > 1:
        out = []
        for idx, st in enumerate(chain):
            if not isinstance(st, dict):
                continue
            args = st.get("expected_args") if isinstance(st.get("expected_args"), dict) else (st.get("args") if isinstance(st.get("args"), dict) else {})
            out.append(
                {
                    "step": st.get("step", idx + 1),
                    "tool": str(st.get("tool") or "").strip(),
                    "args": args or {},
                    "depends_on": st.get("depends_on") or [],
                    "argument_links": st.get("argument_links") or {},
                }
            )
        if out:
            return out
    return [
        {
            "step": 1,
            "tool": str(action.get("tool") or "").strip(),
            "args": action.get("args") if isinstance(action.get("args"), dict) else {},
            "depends_on": [],
            "argument_links": {},
        }
    ]


def _phase_label(action: Dict[str, Any]) -> str:
    return str(action.get("phase") or "initial")


def _expected_tool(action: Dict[str, Any]) -> str:
    tool = action.get("expected_tool")
    return str(tool if tool is not None else action.get("tool") or "").strip()


def timing_matches(actions: List[Dict[str, Any]], calls: List[Dict[str, Any]], tol: float, *, tool_aware: bool = False) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
    """Pair each expected action with the closest unused call within ``tol`` seconds."""

    ordered_actions = sorted(actions, key=lambda a: float(a.get("trigger_time_sec", 0.0)))
    ordered_calls = sorted(calls, key=lambda c: float(c.get("unit_time_sec", 0.0)))
    used = set()
    out: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = []
    for a in ordered_actions:
        st = float(a.get("trigger_time_sec", 0.0))
        cands = []
        for i, c in enumerate(ordered_calls):
            if i in used:
                continue
            d = abs(float(c.get("unit_time_sec", 0.0)) - st)
            if d <= tol + 1e-6:
                cands.append((d, i, c))
        if tool_aware and cands:
            exact = [x for x in cands if str(x[2].get("name")) == _expected_tool(a)]
            if exact:
                cands = exact
        if cands:
            cands.sort(key=lambda x: (x[0], x[1]))
            _, i, c = cands[0]
            used.add(i)
            out.append((a, c))
        else:
            out.append((a, None))
    return out


def _judge_score_for_pair(case: OmniLiveActCase, action: Dict[str, Any], call: Dict[str, Any], calls: List[Dict[str, Any]], arg_judge: Any) -> float:
    """Judge one ±3s tool-correct action using the official predicted chain steps."""

    steps = _action_steps(action)
    expected_steps = [{"step": st.get("step"), "tool": st.get("tool"), "args": st.get("args") or {}} for st in steps]
    predicted_steps = [{"step": steps[0].get("step", 1), "tool": call.get("name"), "args": call.get("arguments") or {}}]
    if len(steps) > 1:
        calls_sorted = sorted(calls, key=lambda x: (float(x.get("unit_time_sec", 0.0)), int(x.get("order", 0) or 0)))
        prev_t = float(call.get("unit_time_sec", 0.0))
        prev_ord = int(call.get("order", -1) or -1)
        chain_hi = float(action.get("trigger_time_sec", 0.0)) + 3.0 + 2.5 * (len(steps) - 1)
        for st in steps[1:]:
            nxt = next(
                (cand for cand in calls_sorted if int(cand.get("order", -1) or -1) > prev_ord and prev_t - 1e-6 <= float(cand.get("unit_time_sec", 0.0)) <= chain_hi + 1e-6 and str(cand.get("name")) == str(st.get("tool"))),
                None,
            )
            if nxt is not None:
                predicted_steps.append({"step": st.get("step"), "tool": nxt.get("name"), "args": nxt.get("arguments") or {}})
                prev_t = float(nxt.get("unit_time_sec", 0.0))
                prev_ord = int(nxt.get("order", prev_ord) or prev_ord)
            else:
                predicted_steps.append({"step": st.get("step"), "tool": None, "args": None})
    out = arg_judge.judge(case, action, expected_steps, predicted_steps)
    return float(out.get("score", 0.0))


def score_result(result: Dict[str, Any], case: OmniLiveActCase, arg_judge: Any, *, accepted_sources: Tuple[str, ...] = ("llm", "llm_mock")) -> Dict[str, Any]:
    """Score one OmniLiveAct ``result.json`` payload.

    Returns counts and rates matching the official ``score_tables`` metrics.
    The judge is required: failed judge calls raise rather than becoming zeros.
    """

    unit_sec = float(getattr(case, "unit_sec", 1.0) or 1.0)
    calls = _call_records(result, unit_sec=unit_sec)
    actions = [a for a in case.expected_actions if isinstance(a, dict)]
    actions = [a for _, a in sorted(enumerate(actions), key=lambda it: (float(it[1].get("trigger_time_sec", 0.0)), it[0]))]

    tw = float(case.evaluation.get("trigger_window_sec") or case.annotations.get("trigger_window_sec", 2.0) or 2.0)
    mt = case.multi_turn or {}
    turn2 = mt.get("turn2_sec")
    if not isinstance(turn2, (int, float)):
        turn2 = (case.annotations.get("question_type_contract", {}) or {}).get("turn2_sec")
    turn2 = float(turn2) if isinstance(turn2, (int, float)) else None
    mt_enabled = bool(mt.get("enabled")) or (str(case.question_type) == "multi_turn_override" and turn2 is not None)
    duration = float(case.video_duration or 0.0)

    used_call_indices: set[int] = set()
    last_order = -1
    action_reports: List[Dict[str, Any]] = []
    pass_actions = 0
    pass_cases = 0
    if actions:
        all_pass = True
    else:
        all_pass = False

    for a in actions:
        st = float(a.get("trigger_time_sec", 0.0) or 0.0)
        win_start = st - tw
        win_end = st + tw
        if mt_enabled and turn2 is not None:
            if _phase_label(a) == "B":
                win_start = max(win_start, turn2 + 1.5 - 1e-6)
            else:
                win_end = min(win_end, turn2 - 1e-6)
        steps = _action_steps(a)
        used_for_action: List[Dict[str, Any]] = []
        chain_end = min(duration + 10.0, win_end + max(0.0, 2.5 * (len(steps) - 1)))
        prev_time = -1e9
        prev_order = last_order
        for sidx, step in enumerate(steps):
            same_tool = []
            any_tool = []
            for c in calls:
                if c["order"] in used_call_indices or c["order"] < prev_order:
                    continue
                t = c["unit_time_sec"]
                lo, hi = (win_start, win_end) if sidx == 0 else (prev_time, chain_end)
                if not (lo - 1e-6 <= t <= hi + 1e-6):
                    continue
                if t < prev_time - 1e-6:
                    continue
                key_rank = abs(t - st) if sidx == 0 else (t - prev_time)
                if c["name"] == step["tool"]:
                    same_tool.append((key_rank, t, c["order"], c))
                else:
                    any_tool.append((key_rank, t, c["order"], c))
            chosen = None
            if same_tool:
                same_tool.sort(key=lambda x: (x[0], x[1], x[2]))
                _, t, order, c = same_tool[0]
                chosen = (t, order, c)
            elif sidx == 0 and any_tool:
                any_tool.sort(key=lambda x: (x[0], x[1], x[2]))
                _, t, order, c = any_tool[0]
                chosen = (t, order, c)
            if chosen:
                t, order, c = chosen
                c["matched_action_id"] = a.get("id")
                c["matched_step"] = step.get("step")
                used_call_indices.add(order)
                arg_names_ok = set(c["arguments"].keys()) == set((step.get("args") or {}).keys())
                arg_values_ok = all(k in c["arguments"] and args_values_equal(v, c["arguments"].get(k)) for k, v in (step.get("args") or {}).items())
                used_for_action.append(
                    {
                        "step": step.get("step"),
                        "call": c,
                        "tool": c["name"],
                        "args": c["arguments"],
                        "expected_args": step.get("args") or {},
                        "tool_ok": c["name"] == step["tool"],
                        "arg_names_ok": arg_names_ok,
                        "arg_values_ok": arg_values_ok,
                        "args_ok": arg_names_ok and arg_values_ok,
                        "time_sec": t,
                        "trigger_time_ok": bool((win_start - 1e-6 <= t <= win_end + 1e-6) if sidx == 0 else (t >= prev_time - 1e-6)),
                        "execution_ok": bool(c["result_ok"]),
                    }
                )
                prev_time = t
                prev_order = order
                last_order = order
            else:
                used_for_action.append(
                    {
                        "step": step.get("step"),
                        "call": None,
                        "tool": step["tool"],
                        "args": {},
                        "expected_args": step.get("args") or {},
                        "tool_ok": False,
                        "arg_names_ok": False,
                        "arg_values_ok": False,
                        "args_ok": False,
                        "time_sec": None,
                        "trigger_time_ok": False,
                        "execution_ok": False,
                    }
                )
        matched_steps = [s for s in used_for_action if s["call"] is not None]
        matched = len(matched_steps) == len(steps)
        trigger_ok = matched and all(s["trigger_time_ok"] for s in used_for_action)
        tool_ok = matched and all(s["tool_ok"] for s in used_for_action)
        expected_steps_payload = [{"step": st.get("step"), "tool": st.get("tool"), "args": st.get("args") or {}} for st in steps]
        predicted_steps_payload = [
            {
                "step": s.get("step"),
                "tool": s["call"]["name"] if s.get("call") else None,
                "args": s["call"]["arguments"] if s.get("call") else None,
            }
            for s in used_for_action
        ]
        if arg_judge is not None and matched_steps:
            aj = arg_judge.judge(case, a, expected_steps_payload, predicted_steps_payload)
            arg_judge_score = float(aj.get("score", 0.0))
            arg_judge_source = str(aj.get("judge_source") or "")
            arg_judge_reason = str(aj.get("reason") or "")
        else:
            arg_judge_score = 0.0
            arg_judge_source = "not_called"
            arg_judge_reason = "no predicted call matched action timing/tool sequence"
        judge_ok = arg_judge_source in accepted_sources and arg_judge_score >= 4.0
        ok = bool(matched and trigger_ok and tool_ok and judge_ok)
        if ok:
            pass_actions += 1
        else:
            all_pass = False
        action_reports.append(
            {
                "id": a.get("id"),
                "expected_tool": a.get("tool"),
                "expected_args": a.get("args") or {},
                "matched": matched,
                "trigger_ok": trigger_ok,
                "tool_ok": tool_ok,
                "arg_judge_score": round(arg_judge_score, 2),
                "arg_judge_source": arg_judge_source,
                "arg_judge_reason": arg_judge_reason,
                "pass": ok,
            }
        )
    if actions and all_pass:
        pass_cases = 1

    # Trigger Timing Accuracy: any call within ±2s, denominator = all expected actions.
    timing_pairs = timing_matches(actions, calls, 2.0)
    timing_hits = sum(1 for _, c in timing_pairs if c is not None)

    # Tool Name Accuracy & Argument Semantic Pass Rate: ±3s pairing, tool-aware.
    existing: Dict[str, float] = {}
    for report in action_reports:
        if report["arg_judge_source"] in accepted_sources:
            existing[str(report["id"])] = float(report["arg_judge_score"])
    tool_pairs = timing_matches(actions, calls, 3.0, tool_aware=True)
    tool_correct = 0
    args_judged = 0
    args_pass = 0
    for a, c in tool_pairs:
        if c is None or str(c.get("name")) != _expected_tool(a):
            continue
        tool_correct += 1
        aid = str(a.get("id"))
        if aid in existing:
            score = existing[aid]
        else:
            if arg_judge is None:
                raise RuntimeError("OmniLiveAct scoring requires an argument judge")
            score = _judge_score_for_pair(case, a, c, calls, arg_judge)
        args_judged += 1
        if score >= 4.0:
            args_pass += 1

    n_actions = len(actions)
    return {
        "n_actions": n_actions,
        "n_calls": len(calls),
        "task_pass": pass_cases,
        "action_pass": pass_actions,
        "timing_pm2_hits": timing_hits,
        "tool_name_correct": tool_correct,
        "args_judged": args_judged,
        "args_pass_ge4": args_pass,
        "action_reports": action_reports,
    }
