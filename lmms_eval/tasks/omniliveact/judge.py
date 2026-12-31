"""LLM argument judge for OmniLiveAct (0–5 semantic score, pass >= 4).

The prompt, schema precheck, and scoring rules are ported verbatim from the
official OmniLiveAct judge (https://github.com/OpenBMB/OmniLiveAct, MIT
License). The transport uses lmms-eval's shared ``llm_judge`` providers instead
of a private HTTP client, so ``API_TYPE`` / ``OPENAI_API_KEY`` /
``OPENAI_API_BASE`` / ``MODEL_VERSION`` configure the judge consistently with
other lmms-eval tasks.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from lmms_eval.llm_judge import Request, ServerConfig, get_server
from lmms_eval.utils import resolve_cache_dir

GROUNDED_SCHEMA_PROMPT = 'You are a strict, fair, schema-aware judge for OmniLiveAct tool-call arguments. Grade ONLY argument correctness; timing and tool name are scored separately by the benchmark.\n\nCONTEXT:\n__CONTEXT__\n\nEXPECTED STEPS (GT reference):\n__EXPECTED__\n\nPREDICTED STEPS (model output; null/absent step is invalid):\n__PREDICTED__\n\nEXPECTED TOOL SCHEMA (authoritative for required keys, types, enums):\n__SCHEMAS__\n\nDETERMINISTIC SCHEMA PRECHECK (computed with benchmark executor rules; authoritative for schema validity):\n__PRECHECK__\n\nPROCEDURE (follow in order):\n\n1. SCHEMA GATE (per step, against the EXPECTED tool schema; use PRECHECK as authoritative):\n- If PRECHECK reports any schema issue (non-object args, missing required key, extra/unknown key even with null value, wrong/renamed key, wrong type, wrong enum, invalid nested item, absent step): schema_valid=false and final score <=2 (2 if remaining content mostly matches GT; 1 if mostly missing; 0 if empty). Never score schema-invalid args 4 or 5.\n- Executor type rules for reference: integer requires JSON integer literal (30 valid; 30.0 and "30" invalid); number accepts int/float; booleans require JSON bool; enum strings exact case-sensitive; arrays/objects must match shape.\n- For arrays that represent ordered sequences (e.g. drill steps), exact item set AND order are required: reordering/duplicating/adding => <=2; missing one item may be 3 only if remaining order intact.\n- Even if PRECHECK is clean, do not override GT required keys or semantic checks below.\n\n2. GROUNDED FACT CHECK against GT/context:\n- Normalize harmless surface forms before comparing: case, punctuation, whitespace, hyphen/underscore/space, singular/plural, number words vs digits, currency formatting.\n- Contextual synonym/hypernym rule: accept a synonym/hypernym/description that identifies the SAME entity, location, or event while preserving distinguishing facts. Examples: "black car" ≈ "black sedan" for the same vehicle; "at/near/by the driveway gate" for the same named gate; "fire went out" ≈ "fire extinguished"; "is drinking" ≈ "just took a sip" for the same drinking event. Do not accept a different entity, object type, attribute, or omitted distinguishing fact.\n- Exact concrete fields (numbers, counts, measurements, units, enums, booleans, directions, colors, names, brands, markers, speakers/roles, opaque IDs/codes, emails/phones/URLs, OCR text, exact subtitle/quote literals):\n  * Must denote the same value/entity. Wrong number/count/unit/direction/color/location/name/enum or changed object/attribute type (e.g. "bunny-ear hat" -> "top hat", black -> white, center-right -> center) => wrong concrete fact, score <=2.\n  * For exact subtitle/quote literal fields, case and trailing punctuation still normalize: "Experience" and "experience." both match "experience". Word-form changes/paraphrases do not: "experienced" => <=2; a descriptive sentence instead of the literal => <=3.\n- Natural-language document/title/name identifiers (not opaque codes): accept a clear variant, shorter label, or more specific name for the SAME entity/document when the distinguishing entity/topic is present (e.g. "driver profile" ≈ "jeffrey earnhardt driver profile"; "ElevateStyles.com" ≈ "Elevate Styles Website" / "Check Elevate Styles wigs" when content also names the site). Opaque IDs/codes/emails/phones/URLs/enums require normalized exact match.\n- Free-text descriptive fields (summary/message/content/title/reason/instructions):\n  * A paraphrase preserving ALL concrete facts => score 4 (never 5; 5 is only verbatim/cosmetic surface normalization).\n  * Substantive concrete facts include: who/what entities, action/event/state, object type and attributes (color/clothing/material), count/multiplicity (e.g. "another", "two"), spatial location, temporal/status qualifiers (e.g. "later", "immediately", "now"), quoted/numeric values.\n  * Omitting ONE distinguishing concrete fact => score 3. Omitting TWO OR MORE distinguishing concrete facts => score <=2. Any wrong/contradicted concrete fact or changed object type => score <=2 (even if only one fact is wrong). Most facts missing => 0-2.\n  * The final score follows the weakest required field/fact: never average away a missing or wrong field because other fields are perfect.\n  * Subjective/qualitative adjectives that do not change the concrete specification (e.g. "comfortable", "nice", "convenient" — e.g. "comfortable seating for up to eight" vs "seats up to 8 passengers") are harmless; omitting one still scores 4.\n  * Unit/value pairs must match GT: a correct physical unit conversion is NOT equivalent when GT/schema requires a different unit (e.g. "30 feet" vs "9.144 meters" => wrong concrete fact <=2 unless the schema/task explicitly requests conversion).\n  * Additional consistent specific/descriptive detail is ALLOWED and remains score 4 — do NOT reject merely because a detail is absent from GT or adds a plausible consistent specific name/role/attribute/additional consistent issue; NEVER call it unsupported/invented solely because GT does not list it. Reject extra detail only if it contradicts GT/context or changes/replaces a required concrete fact.\n  * A generic topic label that omits a specific named organization/auction/person AND the specific claim/action is missing concrete facts => score 3.\n  * Required facts may be distributed across the required free-text fields of the same call if each field is meaningful/consistent and no concrete fact is missing or contradicted.\n  * Free-text content reporting/quoted speech (schema says concise natural language/no fixed wording): preserve meaning/facts; minor grammar/ASR differences are harmless => 4. Only fields explicitly requiring an exact literal subtitle/quote/OCR enforce verbatim wording.\n- Tool mismatch: still validate args against the EXPECTED tool schema/intent; wrong-tool args that fail the expected schema are schema-invalid/wrong => score <=2.\n\n3. SCORE SCALE (single number, no ranges):\n5 = schema-valid; verbatim or harmless surface-normalized equivalent of every required value (no substantive rewording).\n4 = schema-valid; all concrete facts preserved; paraphrase/wording/order/aspect differences, harmless subjectivity, or consistent extra detail only.\n3 = schema-valid; same core event/action/entity but one substantive concrete fact omitted or partial multi-field value (no contradicted concrete fact).\n2 = schema-invalid OR a wrong concrete fact/value/enum/type/name/color/location/number/object/action/status/device/priority/level OR only partial overlap.\n1 = mostly unrelated or keyword overlap only.\n0 = empty/null, nonsensical, or unrelated.\n\ncorrect=true ONLY when schema_valid=true AND score>=4. Be deterministic; use only provided data; no ranges.\n\nCALIBRATION ANCHORS:\n- exact valid args -> 5; cosmetic case/punctuation/hyphen/space/plural/number-word normalization -> 5 (or 4 if minor rewording).\n- paraphrase preserving all concrete facts -> 4 (never 5).\n- missing one concrete location/color/multiplicity/temporal/number fact ("later", "another", "behind green podium") -> 3.\n- generic topic label omitting a specific named entity/auction/person plus the specific alleged claim -> 3.\n- prediction preserving the required GT fact plus an additional consistent issue/specific detail -> 4 (never reject as unsupported solely absent from GT).\n- wrong concrete fact (wrong color/location/object type/name/number/direction/device/priority/level/enum) -> 2.\n- extra key -> 2; missing required key -> 2 (or 1 if core absent); wrong/renamed key -> 2; wrong type (30.0/"30" for integer) -> 2; wrong enum -> 2.\n- exact subtitle "experience": "Experience"/"experience." -> 5; "experienced" -> 2; descriptive sentence -> 3.\n- paraphrase preserving facts -> 4; omitting subjective "comfortable" -> still 4; omitting "later"/"another" -> 3.\n- extra consistent specific detail (e.g. adding a consistent person\'s name) -> 4; reported speech in free-text content with minor grammar variation -> 4 if meaning preserved.\n- wrong tool args failing expected schema -> 2; empty/unrelated -> 0.\n\nReturn ONLY valid JSON:\n{"score":0,"correct":false,"schema_valid":false,"missing_required_keys":[],"extra_keys":[],"wrong_value_keys":[],"missing_fact_keys":[],"reason":"concise schema + concrete-fact rationale","per_step":[{"step":1,"tool":"...","schema_valid":false,"missing_required_keys":[],"extra_keys":[],"wrong_value_keys":[],"missing_fact_keys":[],"note":"..."}]}\n'


def _schema_type_ok(v: Any, typ: Any) -> bool:
    if typ == "string":
        return isinstance(v, str)
    if typ == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if typ == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if typ == "boolean":
        return isinstance(v, bool)
    if typ == "array":
        return isinstance(v, list)
    if typ == "object":
        return isinstance(v, dict)
    return True


def _audit_schema_value(val: Any, schema: Any, path: str, issues: List[str]) -> None:
    if not isinstance(schema, dict):
        return
    typ = schema.get("type")
    if typ and not _schema_type_ok(val, typ):
        issues.append(f"{path}: type {type(val).__name__} != {typ}")
        return
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and val not in enum_vals:
        issues.append(f"{path}: value {val!r} not in enum {enum_vals}")
    if typ == "array" and isinstance(val, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(val):
            _audit_schema_value(item, schema["items"], f"{path}[{i}]", issues)
    if typ == "object" and isinstance(val, dict):
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for k in req:
            if k not in val:
                issues.append(f"{path}.{k}: missing required key")
        for k, item in val.items():
            if k not in props:
                issues.append(f"{path}.{k}: unexpected extra key")
            else:
                _audit_schema_value(item, props[k], f"{path}.{k}", issues)


def _schema_precheck(tool_map: Dict[str, Any], expected_steps: List[Dict[str, Any]], predicted_steps: List[Dict[str, Any]]) -> List[str]:
    """Authoritative Gate-1 JSON Schema validation injected into the LLM judge prompt."""
    issues: List[str] = []
    if not predicted_steps:
        return ["no predicted steps"]
    for idx, exp in enumerate(expected_steps or []):
        tool = exp.get("tool")
        schema = tool_map.get(tool)
        if not isinstance(schema, dict):
            issues.append(f"step {idx + 1}: no schema for expected tool {tool}")
            continue
        pred = predicted_steps[idx] if idx < len(predicted_steps) else None
        if not isinstance(pred, dict) or pred.get("args") is None:
            issues.append(f"step {idx + 1}: predicted step/args missing")
            continue
        args = pred.get("args")
        if not isinstance(args, dict):
            issues.append(f"step {idx + 1}: args is not an object")
            continue
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        exp_args = exp.get("args") or {}
        for k in req:
            if k not in args:
                issues.append(f"step {idx + 1}.{k}: missing required key")
        for k in exp_args:
            if k not in args and k not in req:
                issues.append(f"step {idx + 1}.{k}: missing required key")
        for k, v in args.items():
            if k not in props:
                issues.append(f"step {idx + 1}.{k}: unexpected extra key")
            else:
                _audit_schema_value(v, props[k], f"step {idx + 1}.{k}", issues)
    return issues


DEFAULT_JUDGE_MODEL = "gpt-4.1"
DEFAULT_JUDGE_PROMPT = "grounded_schema"


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def resolve_judge_cache_path() -> Path:
    """Resolve the on-disk argument-judge cache (shared across runs)."""

    explicit = os.environ.get("OMNILIVEACT_JUDGE_CACHE", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface/"))
    return Path(resolve_cache_dir("omniliveact", base_dir=hf_home)) / "arg_judge_cache.jsonl"


class LLMArgJudge:
    """Schema-grounded 0–5 argument judge backed by lmms-eval's llm_judge."""

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        cache_path: Optional[str | Path] = None,
        pass_score: float = 4.0,
        prompt_version: str = DEFAULT_JUDGE_PROMPT,
        timeout: int = 180,
        max_tokens: int = 2048,
        num_retries: int = 5,
    ) -> None:
        self.model = str(model or os.environ.get("OMNILIVEACT_JUDGE_MODEL") or os.environ.get("JUDGE_MODEL_VERSION") or DEFAULT_JUDGE_MODEL)
        self.pass_score = float(pass_score)
        self.prompt_version = str(prompt_version)
        if not self.prompt_version.startswith("grounded_schema"):
            raise ValueError(f"unsupported OmniLiveAct judge prompt version: {self.prompt_version!r}")
        self.cache_path = Path(cache_path) if cache_path is not None else resolve_judge_cache_path()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path.is_file():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("key"):
                    self.cache[str(row["key"])] = row

        api_type = os.getenv("API_TYPE", "openai").lower()
        self.server_config = ServerConfig(
            model_name=self.model,
            temperature=0.0,
            max_tokens=int(max_tokens),
            timeout=int(timeout),
            num_retries=int(num_retries),
        )
        self.server = get_server(server_name=api_type, config=self.server_config)
        if not self.server.is_available():
            raise RuntimeError(
                f"OmniLiveAct argument judge ({api_type}:{self.model}) is unavailable. Set OPENAI_API_KEY (and OPENAI_API_BASE for a custom OpenAI-compatible endpoint) or configure the selected API_TYPE; cache path: {self.cache_path}"
            )

    def _key(self, case_id: str, action_id: str, expected_args: Any, predicted: Any, expected_tool: str, predicted_tool: str) -> str:
        return _sha(
            {
                "judge": self.model,
                "prompt": self.prompt_version,
                "case_id": case_id,
                "action_id": action_id,
                "expected_tool": expected_tool,
                "predicted_tool": predicted_tool,
                "expected_args": expected_args,
                "predicted_args": predicted,
            }
        )

    def _prompt(self, case: Any, action: Dict[str, Any], expected_steps: List[Dict[str, Any]], predicted_steps: List[Dict[str, Any]]) -> str:
        context = {
            "case_id": getattr(case, "case_id", ""),
            "instruction": getattr(case, "question_text", ""),
            "trigger_condition": action.get("trigger_condition", ""),
            "expected_tool": action.get("tool"),
            "expected_tool_plan_mode": action.get("tool_plan_mode", "single"),
            "expected_tool_result": action.get("expected_tool_result") or action.get("initial_tool_result") or "",
        }
        schemas = {}
        tool_map = {}
        for t in getattr(case, "tools", []) or []:
            fn = (t or {}).get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                tool_map[str(fn["name"])] = fn.get("parameters") or {}
        for st in expected_steps:
            name = st.get("tool")
            if name in tool_map:
                schemas[name] = tool_map[name]
        schema_text = json.dumps(schemas, ensure_ascii=False, indent=2) if schemas else "{}"
        ctx = dict(context)
        qt = getattr(case, "question_turns", None)
        if qt:
            ctx["question_turns"] = [t.get("text", "") for t in qt if isinstance(t, dict)]
        if isinstance(action.get("arg_sources"), dict):
            ctx["arg_sources"] = action.get("arg_sources")
        pre_issues = _schema_precheck(tool_map, expected_steps, predicted_steps)
        precheck = "No schema issues detected." if not pre_issues else "\n".join("- " + str(x) for x in pre_issues)
        return (
            GROUNDED_SCHEMA_PROMPT.replace("__CONTEXT__", json.dumps(ctx, ensure_ascii=False, indent=2))
            .replace("__EXPECTED__", json.dumps(expected_steps, ensure_ascii=False, indent=2))
            .replace("__PREDICTED__", json.dumps(predicted_steps, ensure_ascii=False, indent=2))
            .replace("__SCHEMAS__", schema_text)
            .replace("__PRECHECK__", precheck)
        )

    @staticmethod
    def _parse_reply(content: str) -> Dict[str, Any]:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(content or "").strip(), flags=re.I | re.S)
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                raise ValueError(f"argument judge returned non-JSON content: {str(content)[:500]}")
            obj = json.loads(text[start : end + 1])
        if not isinstance(obj, dict):
            raise ValueError(f"argument judge output is not a JSON object: {str(content)[:500]}")
        return obj

    def _call(self, prompt: str) -> Dict[str, Any]:
        response = self.server.evaluate(Request(messages=[{"role": "user", "content": prompt}], config=self.server_config))
        if not response.success:
            raise RuntimeError(f"OmniLiveAct argument judge call failed: {response.error_message or response.content}")
        obj = self._parse_reply(response.content)
        try:
            score = float(obj.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        score = round(max(0.0, min(5.0, score)), 2)
        correct = bool(score >= self.pass_score)
        return {
            "score": score,
            "score_scale": "0-5",
            "judge_correct": bool(obj.get("correct", correct)),
            "correct": correct,
            "reason": str(obj.get("reason") or ""),
            "per_step": obj.get("per_step") or [],
            "raw": str(response.content)[:4000],
        }

    def judge(self, case: Any, action: Dict[str, Any], expected_steps: List[Dict[str, Any]], predicted_steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        expected_tools_join = "->".join(str(x.get("tool") or "") for x in expected_steps)
        predicted_tools_join = "->".join(str((x or {}).get("tool") or "") for x in predicted_steps)
        key = self._key(
            getattr(case, "case_id", ""),
            str(action.get("id") or ""),
            [x.get("args") or {} for x in expected_steps],
            [(x or {}).get("args") if isinstance(x, dict) else None for x in predicted_steps],
            expected_tools_join,
            predicted_tools_join,
        )
        with self._lock:
            if key in self.cache:
                out = dict(self.cache[key])
                out.pop("key", None)
                out["cached"] = True
                return out
        prompt = self._prompt(case, action, expected_steps, predicted_steps)
        out = self._call(prompt)
        out["judge_source"] = "llm"
        out["judge_model"] = self.model
        row = {"key": key, **out}
        with self._lock:
            self.cache[key] = row
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return out
