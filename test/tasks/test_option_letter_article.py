import pytest

from lmms_eval.tasks.viewspatial.utils import viewspatial_process_results


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("A", "A", 1),
        ("a", "A", 1),
        ("b", "B", 1),
        ("(C)", "C", 1),
        ("A. running", "A", 1),
        ("The answer is B.", "B", 1),
        # The article "a" in a reply that names no option is not option A.
        ("There is a cat on the left", "A", 0),
        ("The man is holding a red umbrella", "A", 0),
        ("There is a cat on the left", "B", 0),
    ],
)
def test_llava_interleave_bench_mcq_acc_ignores_article(pred, gold, expected):
    # llava_interleave_bench/utils.py imports rouge at module level; rouge is not in the hermetic CPU set.
    pytest.importorskip("rouge")
    from lmms_eval.tasks.llava_interleave_bench.utils import mcq_acc

    assert mcq_acc(gold, pred) == expected


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("A", "A", 1.0),
        ("a", "A", 1.0),
        ("(B) left", "B", 1.0),
        ("The answer is C.", "C", 1.0),
        # Replies that end with the option label as written in the dataset ("A. right") still read A.
        ("The door is to the right of the shelves.\nA. right", "A. right", 1.0),
        ("The pillow is on my left. A. left", "A. left", 1.0),
        ("(A) left", "A. left", 1.0),
        ("A cat is on the left", "A. left", 0.0),
        # The article "a" in the last line is not option A.
        ("The camera faces a table", "A", 0.0),
        ("The camera faces a table", "B", 0.0),
    ],
)
def test_viewspatial_ignores_article(pred, gold, expected):
    result = viewspatial_process_results({"answer": gold}, [pred])
    assert result["overall_accuracy"]["score"] == expected
