"""Donut's tree edit distance, as the SynthDoG and CC-OCR KIE scorers compute it, on leaves over 2,000 characters.

Since nltk 3.10.3, ``nltk.edit_distance`` raises ValueError when an input is longer than
``nltk.metrics.distance.MAX_DISTANCE_INPUT_LEN`` (2,000), so a predicted page of that length stopped the SynthDoG scorer.
Both scorers use ``Levenshtein.distance``, the same unit-cost distance with no length limit.
"""

import json

import pytest

from lmms_eval.tasks.cc_ocr.evaluators import kie_metric
from lmms_eval.tasks.synthdog.utils import synthdog_aggregate_ted, synthdog_process_results

PAGE = "the quick brown fox jumps over the lazy dog " * 60  # 2,640 characters


def _synthdog_score(prediction, answer):
    doc = {"ground_truth": json.dumps({"gt_parse": {"text_sequence": answer}})}
    return synthdog_process_results(doc, [prediction])["tree_edit_distance"]["score"]


def test_synthdog_scores_a_page_over_2000_characters():
    assert len(PAGE) > 2000
    full = _synthdog_score(PAGE, PAGE)
    half = _synthdog_score(PAGE[: len(PAGE) // 2], PAGE)
    assert 0.0 <= half < full <= 1.0


@pytest.mark.parametrize("page", ["The Court of Chancery, Delaware", "\u9b5a\u985e SynthDoG 2024"])
def test_synthdog_gives_an_exact_transcription_full_marks(page):
    assert _synthdog_score(page, page) == 1.0
    assert _synthdog_score(page.lower(), page) < 1.0


def test_synthdog_reports_the_mean_over_pages():
    assert synthdog_aggregate_ted([{"score": 1.0}, {"score": 0.5}, {"score": 0.0}], None) == 0.5


def test_cc_ocr_kie_scores_a_field_over_2000_characters():
    answer = {"address": PAGE.strip()}
    assert kie_metric._cal_acc(answer, answer) == 1.0
    assert 0.0 <= kie_metric._cal_acc({"address": PAGE[:1000]}, answer) < 1.0


def test_cc_ocr_doc_parsing_scores_text_over_2000_characters():
    from lmms_eval.tasks.cc_ocr.evaluators import doc_parsing_metric

    formula = r"\frac{a}{b}+" * 300
    assert len(formula) > 2000
    assert doc_parsing_metric._eval_formula(formula, formula) == 1.0
    assert 0.0 < doc_parsing_metric._eval_formula(formula[:-5], formula) < 1.0
    assert doc_parsing_metric._eval_doc(formula[:-5], formula) < 1.0
