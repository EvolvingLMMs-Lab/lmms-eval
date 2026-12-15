from lmms_eval.api.metrics import ter
from lmms_eval.api.registry import is_higher_better


def test_ter_prefers_fewer_edits() -> None:
    exact = ter([("the red car", "the red car")])
    substitution = ter([("the red car", "the blue car")])
    assert exact < substitution
    assert is_higher_better("ter") is False
