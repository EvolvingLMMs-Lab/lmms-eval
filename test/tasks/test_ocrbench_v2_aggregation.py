"""OCRBench v2 language scores average the capability means, as the official get_score.py does.

https://github.com/Yuliang-Liu/MultimodalOCR/blob/main/OCRBench_v2/eval_scripts/get_score.py
"""

import pytest

from lmms_eval.tasks.ocrbench_v2 import utils

# Two English capabilities with very different sample counts, one Chinese capability
RESULTS = [{"question_type": "text recognition en", "score": 1.0}] * 30 + [{"question_type": "text spotting en", "score": 0.0}] * 10 + [{"question_type": "full-page OCR cn", "score": 0.5}] * 4


def test_language_scores_are_capability_means():
    # text_recognition_en = 1.0 (30 samples), text_spotting_en = 0.0 (10 samples)
    assert utils.ocrbench_v2_aggregate_accuracy_en(RESULTS, None) == pytest.approx(0.5)
    assert utils.ocrbench_v2_aggregate_accuracy_cn(RESULTS, None) == pytest.approx(0.5)


def test_capabilities_without_samples_are_skipped():
    only_one = [{"question_type": "text spotting en", "score": 0.25}] * 3
    assert utils.ocrbench_v2_aggregate_accuracy_en(only_one, None) == pytest.approx(0.25)
    assert utils.ocrbench_v2_aggregate_accuracy_cn(only_one, None) == 0.0


def test_overall_weights_languages_by_sample_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # English 0.5 over 40 samples, Chinese 0.5 over 4 samples
    assert utils.ocrbench_v2_aggregate_accuracy(RESULTS, None) == pytest.approx(0.5)
