import pytest

from lmms_eval.tasks.wild_vision_bench import utils


def battles(winners):
    return [{"model_a": utils.BASELINE_MODEL_NAME, "model_b": "evaluation_model", "winner": winner} for winner in winners]


@pytest.mark.parametrize(
    ("winners", "expected"),
    [
        (["model_b", "model_b", "model_b", "model_a"], 75.0),
        (["model_a", "model_a", "model_a", "model_b"], 25.0),
        # A tie counts as half a win for each side.
        (["model_b", "model_b", "tie", "model_a"], 62.5),
    ],
)
def test_elo_score_of_two_models_is_the_observed_win_rate(winners, expected):
    # With two models the unpenalized fit reproduces the observed win rate.
    # A penalized fit would pull the score towards 50.
    assert utils.wild_vision_aggregation_elo_scores(battles(winners)) == pytest.approx(expected, abs=0.01)
