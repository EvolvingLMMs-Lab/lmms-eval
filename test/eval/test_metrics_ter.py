import pytest

from lmms_eval.api.metrics import ter
from lmms_eval.api.registry import is_higher_better


def test_ter_prefers_fewer_edits() -> None:
    exact = ter([("the red car", "the red car")])
    substitution = ter([("the red car", "the blue car")])
    assert exact < substitution
    assert is_higher_better("ter") is False


@pytest.mark.parametrize(
    ("metric", "higher_is_better"),
    [("bleu", True), ("chrf", True), ("ter", False), ("perplexity", False), ("word_perplexity", False), ("byte_perplexity", False), ("bits_per_byte", False)],
)
def test_corpus_metrics_report_their_direction(metric: str, higher_is_better: bool) -> None:
    # The results table arrow and results.json read this flag; an error rate or a perplexity is better when lower.
    assert is_higher_better(metric) is higher_is_better
