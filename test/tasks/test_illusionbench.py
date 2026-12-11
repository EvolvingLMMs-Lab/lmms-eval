import pytest

from lmms_eval.tasks.illusionbench.utils import illusionbench_process_results


def _tf_doc(answer: str) -> dict:
    return {"question_type": "TF", "answer": answer, "category": "B", "question_id": "q"}


@pytest.mark.parametrize(
    ("reply", "answer", "expected"),
    [
        ("False", "False", True),
        ("True.", "True", True),
        ("true", "True", True),
        ("F", "False", True),
        ("Yes", "True", True),
        ("No.", "False", True),
        # Verbose replies where the verdict sits past the first characters.
        ("The statement is false.", "False", True),
        ("This statement is False.", "False", True),
        ("Based on the image, the statement is true.", "True", True),
        ("The statement is false.", "True", False),
        ("The statement is true.", "False", False),
        ("I cannot tell.", "True", False),
        # A verdict negated right before the word flips; main read these from the first letter or the bare word.
        ("The statement is not false.", "True", True),
        ("It is not false", "True", True),
        ("This is not true.", "False", True),
        ("The statement isn't true.", "False", True),
        ("It is not true.", "True", False),
        ("The statement is false, not true.", "False", True),
        ("There is a person holding a can.", "True", False),
        ("He is not drunk.", "False", False),
    ],
)
def test_illusionbench_tf_scoring(reply, answer, expected):
    result = illusionbench_process_results(_tf_doc(answer), [reply])["illusionbench_acc"]
    assert result["is_correct"] is expected
