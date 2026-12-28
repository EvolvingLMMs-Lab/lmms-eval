"""Hermetic integration checks for consumers of the shared MCQ extractor.

These exercise actual scoring functions using small synthetic documents. They
do not download data, resolve media, run models, or constitute model E2E evidence.
"""

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from lmms_eval.tasks._task_utils.mcq_extract import extract_mcq_answer
from lmms_eval.verifiers import build_verification_pipeline
from lmms_eval.verifiers.extractors import MCQExtractor

_CASES = json.loads((Path(__file__).with_name("mcq_extract") / "cases.json").read_text(encoding="utf-8"))["cases"]
_SCORING_IDS = {
    "regression_lowercase_explanation_dog",
    "regression_lowercase_because",
    "regression_closed_lowercase_tag",
    "regression_cubic_period",
    "regression_data_period",
    "regression_a_explanation",
    "container_tag_invalid_final",
    "container_mixed_box_then_tag",
    "correction_later_answer",
    "correction_last_invalid",
    "ambiguous_full_option_list",
    "ambiguous_list_with_final_answer",
    "phrase_out_of_alphabet",
    "multilingual_chinese_is",
    "multilingual_korean_colon",
    "multilingual_japanese_lower",
    "boundary_uppercase_variable_end",
    "boundary_word_right_paren",
    "article_lower_noun",
    "model_reply_option_restatement",
}
_SCORING_CASES = [case for case in _CASES if case["id"] in _SCORING_IDS]
assert {case["id"] for case in _SCORING_CASES} == _SCORING_IDS


@pytest.mark.parametrize(
    "constructor_choices,override,response,expected",
    [
        (None, None, "h", "H"),
        (["A", "B"], None, "Answer: C", ""),
        (["A", "B"], ["A", "B", "C", "D"], "Answer: C", "C"),
        (["A", "B", "C", "D"], ["A", "B"], "Answer: C", ""),
        (["a", "b"], None, "Answer: B", "B"),
        (["A", "B"], [], "h", "H"),
        (["A", "B"], ["A", "C", "F"], "I choose f.", "F"),
        (["A", "B", "C", "D"], None, "Answer: B. Final answer: E", ""),
    ],
)
def test_mcq_extractor_choice_configuration(constructor_choices: list[str] | None, override: list[str] | None, response: str, expected: str) -> None:
    """Constructor choices and per-call overrides obey the same public contract."""
    extractor = MCQExtractor(choices=constructor_choices)
    original = constructor_choices.copy() if constructor_choices is not None else None
    kwargs = {} if override is None else {"choices": override}
    assert extractor.extract(response, **kwargs) == expected
    assert extractor(response, **kwargs) == expected
    assert constructor_choices == original


def test_explicit_none_override_uses_default_alphabet() -> None:
    """Passing choices=None explicitly overrides a restricted constructor value."""
    extractor = MCQExtractor(choices=["A", "B"])
    assert extractor.extract("H") == ""
    assert extractor.extract("H", choices=None) == "H"
    assert extractor.extract("H") == ""


def test_per_call_override_does_not_persist() -> None:
    """An override for one sample must not alter the next sample's alphabet."""
    extractor = MCQExtractor(choices=["A", "B"])
    assert extractor("Answer: C", choices=["A", "B", "C"]) == "C"
    assert extractor("Answer: C") == ""
    assert extractor("Answer: b") == "B"


@pytest.mark.parametrize("case", _SCORING_CASES, ids=lambda case: case["id"])
def test_verification_pipeline_scores_extracted_answer(case: dict[str, Any]) -> None:
    """The real pipeline receives the reviewed answer and preserves provenance."""
    pipeline = build_verification_pipeline({"extractors": [{"type": "mcq", "choices": list("ABCD")}], "verifier": {"type": "mcq_match"}})
    expected = case["expected"]
    ground_truth = expected or "A"
    result = pipeline("Which option fits?", case["response"], ground_truth)
    assert result.metadata["raw_prediction"] == case["response"]
    assert result.metadata["extracted_prediction"] == expected
    assert result.is_correct is bool(expected)
    assert result.score == float(bool(expected))
    assert result.metadata["confident"] is bool(expected)
    if expected:
        other_answer = next(letter for letter in "ABCD" if letter != expected)
        incorrect = pipeline.verify("Which option fits?", case["response"], other_answer)
        assert incorrect.score == 0.0
        assert not incorrect.is_correct
        assert incorrect.metadata["confident"] is True


def test_pipeline_receives_per_sample_choices() -> None:
    """The pipeline forwards alphabet overrides to its MCQ extraction step."""
    pipeline = build_verification_pipeline({"extractors": [{"type": "mcq", "choices": list("AB")}], "verifier": {"type": "mcq_match"}})
    result = pipeline("Four-option question", "Answer: d", "D", choices=list("ABCD"))
    assert result.is_correct
    assert result.metadata["extracted_prediction"] == "D"
    assert pipeline("Two-option question", "Answer: d", "D").score == 0.0


def test_reasoning_stripping_stays_an_upstream_pipeline_step() -> None:
    """A strip-reasoning step removes conflicting explicit declarations first."""
    pipeline = build_verification_pipeline({"extractors": [{"type": "strip_reasoning"}, {"type": "mcq", "choices": list("ABCD")}], "verifier": {"type": "mcq_match"}})
    response = "<think>The answer is A. I should verify that guess.</think>\n(b)"
    result = pipeline("Which option fits?", response, "B")
    assert result.is_correct
    assert result.metadata["raw_prediction"] == response
    assert result.metadata["extracted_prediction"] == "B"


@pytest.mark.parametrize("case", _SCORING_CASES, ids=lambda case: case["id"])
@pytest.mark.parametrize("scorer_name", ["mmstar_process_results", "mmstar_process_results_ko"])
def test_mmstar_actual_scoring(case: dict[str, Any], scorer_name: str) -> None:
    """Plain and Korean MMStar score positive answers and abstentions correctly."""
    module = importlib.import_module("lmms_eval.tasks.mmstar.utils")
    scorer = getattr(module, scorer_name)
    expected = case["expected"]
    doc = {"index": 37, "answer": expected or "A", "category": "coarse perception", "l2_category": "image scene and topic"}
    result = scorer(doc, [case["response"]])
    metric_record = {"question_id": 37, "l2_category": "image scene and topic", "score": float(bool(expected))}
    assert result == {"coarse perception": metric_record, "average": metric_record}
    if expected:
        doc["answer"] = next(letter for letter in "ABCD" if letter != expected)
        assert scorer(doc, [case["response"]])["average"]["score"] == 0.0


def test_mcq_restated_option() -> None:
    options = {"A": "Team A and Team B", "B": "Team B and Team C"}
    reply = "A. Team A and Team B."
    assert extract_mcq_answer(reply) == ""
    assert extract_mcq_answer(reply, option_texts=options) == "A"
    assert extract_mcq_answer(reply, choices=["B", "C"], option_texts=options) == ""
    assert extract_mcq_answer("A. Team B and Team C.", option_texts=options) == ""
    assert extract_mcq_answer("A. Team A and Team B. Because...", option_texts=options) == ""
    assert extract_mcq_answer("A. Answer: B", option_texts={"A": "Answer: B"}) == "B"


@pytest.mark.parametrize(
    "index,answer,question,reply",
    [
        (
            657,
            "A",
            "Options: A: The wine bottle(s) is on the left of the wine glass, B: The wine bottle(s) is behind the wine glass, C: The wine bottle(s) is on the right of the wine glass, D: It is not clear from the image",
            "A. The wine bottle(s) is on the left of the wine glass",
        ),
        (
            784,
            "D",
            'Options: A: other, B: other, C: other, D: fruits = ["apple", "banana", "cherry"]\nfor x in fruits:\nif x == "banana":\ncontinue\nprint(x)',
            'D. fruits = ["apple", "banana", "cherry"]\nfor x in fruits:\nif x == "banana":\ncontinue\nprint(x)',
        ),
        (977, "B", 'Options: A: other, B: n = 5\nstring = "Hello!"\nprint(string * n), C: other, D: other', 'B. n = 5\nstring = "Hello!"\nprint(string * n)'),
        (979, "B", "Options: A: other, B: x = min(5, 10, 25)\\ny = max(5, 10, 25)\\n\\nprint(x)\\nprint(y), C: other, D: other", "B. x = min(5, 10, 25)\\ny = max(5, 10, 25)\\n\\nprint(x)\\nprint(y)"),
        (987, "A", "Options: A: Team A and Team B., B: Team A and Team C., C: Team B and Team C., D: Team A and Team D.", "A. Team A and Team B."),
        (998, "B", "Choices:\n(A) A, R, N\n(B) R, D, N\n(C) I, A, M\n(D) H, O, W", "B. R, D, N"),
        (1040, "A", "Options: A: (a+b)*(a-b), B: (a+b)*(a+b), C: (a-b)*(a-b), D: a-b", "A. (a+b)*(a-b)"),
    ],
)
def test_mmstar_restated_option(index, answer, question, reply):
    """Qwen2-VL-7B-Instruct replies from OpenVLMRecords c29391cf. Code distractors are shortened."""
    module = importlib.import_module("lmms_eval.tasks.mmstar.utils")
    doc = {"index": index, "question": question, "answer": answer, "category": "logical reasoning", "l2_category": "common reasoning"}
    assert module.mmstar_process_results(doc, [reply])["average"]["score"] == 1.0
    doc["answer"] = "C"
    assert module.mmstar_process_results(doc, [reply])["average"]["score"] == 0.0


@pytest.mark.parametrize("label", ["D.", "D:", "D)", "(D)"])
@pytest.mark.parametrize(
    "fields",
    [
        {"question": "Which?\n(A) cat\n(B) dog\n(C) bird\n(D)Team A and Team B"},
        {"question": "Options:\nA: cat\nB: dog\nC: bird\nD: Team A and Team B\n\n주어진 선택지 중 해당 옵션의 문자로 바로 답하세요."},
        {"question": "선택지: A: cat, B: dog, C: bird, D: Team A and Team B"},
        {"question": "옵션: A: cat, B: dog, C: bird, D: Team A and Team B"},
        {"question": "Choices: A: cat, B: dog, C: bird, D: Team A and Team B"},
        {"question": "Which?", "A": "cat", "B": "dog", "C": "bird", "D": "Team A and Team B"},
    ],
)
def test_mmstar_restatement_layouts(label, fields):
    module = importlib.import_module("lmms_eval.tasks.mmstar.utils")
    doc = {"index": 1, "answer": "D", "category": "logical reasoning", "l2_category": "common reasoning", **fields}
    reply = f"  {label} TEAM   A\nand Team B.  "
    for scorer in (module.mmstar_process_results, module.mmstar_process_results_ko):
        assert scorer(doc, [reply])["average"]["score"] == 1.0
    assert module.mmstar_cot_process_results(doc, [reply])["average"]["score"] == 0.0


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("A", 1.0),
        ("A. Team B", 1.0),
        ("A. B is right", 1.0),
        ("A. Team B.", 0.0),
        ("A. Team A and Team C.", 0.0),
        ("B. Team A and Team C.", 0.0),
        ("A. Team A and Team B. Extra", 0.0),
        ("A. Team A and Team B. Answer: B", 0.0),
    ],
)
def test_mmstar_only_restates_own_option(reply, expected):
    module = importlib.import_module("lmms_eval.tasks.mmstar.utils")
    doc = {"index": 987, "answer": "A", "category": "logical reasoning", "l2_category": "common reasoning", "question": "Options: A: Team A and Team B., B: Team A and Team C., C: Team B and Team C., D: Team A and Team D."}
    assert module.mmstar_process_results(doc, [reply])["average"]["score"] == expected


def test_mmstar_unparseable_options_preserve_extraction():
    module = importlib.import_module("lmms_eval.tasks.mmstar.utils")
    assert module.exact_match("A. dog", "A", {"question": "Options: A: dog, B: cat"}) == 1.0
    for question in ("", "Options: A: Team B., A: dog, C: cat", "Options: A: Team B., C: cat", "Options: A: cat, B: dog\nOptions: A: Team B., B: dog"):
        doc = {"index": 1, "answer": "A", "category": "logical reasoning", "l2_category": "common reasoning", "question": question}
        assert module.mmstar_process_results(doc, ["A. Team B."])["average"]["score"] == 0.0
        assert module.mmstar_process_results(doc, ["A. dog"])["average"]["score"] == 1.0


def test_mmstar_aggregation_weights_every_question_equally() -> None:
    """MMStar category and average scores are accuracies over questions, as in the official scorer."""
    module = importlib.import_module("lmms_eval.tasks.mmstar.utils")
    l2_categories = ["image scene and topic"] * 3 + ["image emotion"]
    docs = [{"index": index, "answer": "A", "category": "coarse perception", "l2_category": l2_category} for index, l2_category in enumerate(l2_categories)]
    results = [module.mmstar_process_results(doc, [response]) for doc, response in zip(docs, ["A", "A", "A", "B"])]
    for metric in ("coarse perception", "average"):
        assert module.mmstar_aggregate_results([result[metric] for result in results]) == 0.75


@pytest.mark.parametrize("benchmark", ["lvbench", "mlvu", "videomme"])
@pytest.mark.parametrize("case", _SCORING_CASES, ids=lambda case: case["id"])
def test_video_benchmark_four_choice_wrappers(benchmark: str, case: dict[str, Any]) -> None:
    """Existing video-task wrappers share the generic contract without media I/O."""
    module = importlib.import_module(f"lmms_eval.tasks.{benchmark}.utils")
    assert module.extract_characters_regex(case["response"]) == case["expected"]


@pytest.mark.parametrize("case", _SCORING_CASES, ids=lambda case: case["id"])
def test_lvbench_actual_boolean_score(case: dict[str, Any]) -> None:
    """LVBench's public scorer consumes the extraction result, including negatives."""
    module = importlib.import_module("lmms_eval.tasks.lvbench.utils")
    result = module.lvbench_process_results({"answer": case["expected"] or "A"}, [case["response"]])
    assert result == {"lvbench_score": bool(case["expected"])}


@pytest.mark.parametrize(
    "response,expected",
    [("I", "I"), ("The answer is n.", "N"), ("<answer>k</answer>", "K"), ("Answer: O", ""), ("The ID_B. appears in the title.", ""), ("I think the image is too blurry.", "")],
)
def test_cgbench_fourteen_choice_score(response: str, expected: str) -> None:
    """CG-Bench's A-N alphabet reaches its actual prediction and score record."""
    module = importlib.import_module("lmms_eval.tasks.cgbench.utils")
    doc = {"right_answer": expected or "A", "qid": "synthetic-score-doc", "video_uid": "not-loaded", "duration": "short", "domain": "test", "sub_category": "test"}
    result = module.cgbench_process_results(doc, [response])["cgbench_accuracy"]
    assert result["pred_answer"] == expected
    assert result["score"] == float(bool(expected))
    assert result["question_id"] == doc["qid"]


@pytest.mark.parametrize(
    "response,expected",
    [("The answer is c.", "C"), ("I choose f.", "F"), ("Answer: B", ""), ("Answer: A or F", ""), ("<think>Answer: C</think>\nThe answer is F", "F")],
)
def test_mmr_v_noncontiguous_choices(response: str, expected: str) -> None:
    """MMR-V preserves the offered letters instead of inferring them from a count."""
    module = importlib.import_module("lmms_eval.tasks.mmr_v.utils")
    doc = {"options": ["(A) first", "(C) second", "(F) third"]}
    assert module.extract_mmr_v_answer(response, module._choices(doc)) == expected


@pytest.mark.parametrize(
    "response,num_options,expected",
    [("The answer is b.", 2, 1), ("The answer is c.", 3, 2), ("I choose e.", 5, 4), ("Answer: F", 5, None), ("The shape is cubic. I think so.", 4, None)],
)
def test_kaleidoscope_lenient_fallback(response: str, num_options: int, expected: int | None) -> None:
    """Kaleidoscope maps the generic fallback letter to an index at the actual count."""
    module = importlib.import_module("lmms_eval.tasks.kaleidoscope.utils")
    assert module.extract_choice(response, num_options, prompt_type="direct", lenient=True) == expected
    assert module.extract_choice(response, num_options, prompt_type="direct", lenient=False) is None
