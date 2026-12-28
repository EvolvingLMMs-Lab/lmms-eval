from pathlib import Path

import pytest

from lmms_eval.api.metrics import exact_match_fn
from lmms_eval.api.stopping import truncate_at_stop
from lmms_eval.filters.extraction import RegexFilter
from lmms_eval.tasks.mmmu.utils import evaluate_mmmu, mmmu_process_results
from lmms_eval.tasks.seephys import seephys_evals
from lmms_eval.utils import load_yaml_config

TASKS = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks"


@pytest.mark.parametrize("tagged", [False, True])
def test_seephys_preserves_complete_answer(tagged: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(seephys_evals.config["metadata"], "quick_extract", True)
    evaluator = seephys_evals.SeephysEvaluator()
    reasoning = "The two reflections add.\n\nTheir amplitudes double."
    if tagged:
        reasoning = f"<think>{reasoning}</think>"
    reply = f"{reasoning}\n\n<answer>0.08</answer>"
    prediction = truncate_at_stop(reply, seephys_evals.config["generation_kwargs"]["until"])
    result = evaluator.Seephys_process_line({"answer": "0.08", "prediction": prediction})
    assert result["match"] == 1
    assert prediction == reply
    assert evaluator.Seephys_process_line({"answer": "0.02", "prediction": prediction})["match"] == 0


@pytest.mark.parametrize("tagged", [False, True])
def test_gsm8k_self_consistency_keeps_answer_before_next_question(tagged: bool) -> None:
    config = load_yaml_config(TASKS / "gsm8k/gsm8k-cot-self-consistency.yaml", mode="simple")
    reasoning = "Seven eggs are used, leaving nine.\n\nEach sells for two dollars."
    if tagged:
        reasoning = f"<think>{reasoning}</think>"
    answer = f"{reasoning}\n\nThe answer is 18.\n"
    prediction = truncate_at_stop(answer + "Q: How many remain?", config["generation_kwargs"]["until"])
    pattern = config["filter_list"][0]["filter"][0]["regex_pattern"]
    filtered = RegexFilter(regex_pattern=pattern).apply([[prediction]], [])[0]
    assert exact_match_fn(predictions=filtered, references=["18"])["exact_match"] == 1
    assert prediction == answer
    assert exact_match_fn(predictions=filtered, references=["9"])["exact_match"] == 0


@pytest.mark.parametrize("tagged", [False, True])
def test_mmmu_pass64_keeps_answer_before_next_question(tagged: bool) -> None:
    config = load_yaml_config(TASKS / "mmmu/mmmu_val_pass64.yaml", mode="simple")
    doc = {"id": "validation_Math_1", "question_type": "multiple-choice", "options": "['9', '18']", "answer": "B"}
    reasoning = "Option (A) counts the items.\n\nThe question asks for the total price."
    if tagged:
        reasoning = f"<think>{reasoning}</think>"
    answer = f"{reasoning}\n\nFinal answer: (B)\n"
    prediction = truncate_at_stop(answer + "Q: Choose (A) or (B).", config["generation_kwargs"]["until"])
    sample = mmmu_process_results(doc, [prediction])["mmmu_acc"]
    assert evaluate_mmmu([sample])[1]["acc"] == 1
    assert evaluate_mmmu([{**sample, "answer": "A"}])[1]["acc"] == 0
    assert prediction == answer
