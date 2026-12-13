import pytest
from loguru import logger

from lmms_eval.tasks.cv_bench import utils


def _results(source: str, num_correct: int, num_wrong: int) -> list[dict]:
    """Score ``num_correct`` right and ``num_wrong`` wrong replies to (A)-answer questions from one source."""
    replies = ["(A)"] * num_correct + ["(B)"] * num_wrong
    task = "Depth" if source == "Omni3D" else "Count"
    return [utils.cv_bench_process_results({"idx": index, "answer": "(A)", "type": "3D" if source == "Omni3D" else "2D", "task": task, "source": source}, [reply])["cv_bench_acc"] for index, reply in enumerate(replies)]


def test_full_benchmark_uses_the_dataset_card_formula() -> None:
    # ADE20K 3/4, COCO 2/8, Omni3D 2/4: 1/2 * ((0.75 + 0.25) / 2 + 0.5) = 0.5, while the pooled mean is 7/16.
    results = _results("ADE20K", 3, 1) + _results("COCO", 2, 6) + _results("Omni3D", 2, 2)

    assert utils.cv_bench_aggregate_results(results) == pytest.approx(0.5)


def test_2d_config_averages_ade20k_and_coco() -> None:
    # The card's 2D accuracy is the mean of the two 2D sources; the pooled mean would be 5/12.
    results = _results("ADE20K", 3, 1) + _results("COCO", 2, 6)

    assert utils.cv_bench_aggregate_results(results) == pytest.approx(0.5)


def test_3d_config_is_omni3d_accuracy() -> None:
    assert utils.cv_bench_aggregate_results(_results("Omni3D", 3, 1)) == pytest.approx(0.75)


def test_limited_run_with_one_source_does_not_crash() -> None:
    # --limit can stop before COCO and Omni3D rows; score what was evaluated.
    assert utils.cv_bench_aggregate_results(_results("ADE20K", 1, 3)) == pytest.approx(0.25)


def test_no_results_scores_zero() -> None:
    assert utils.cv_bench_aggregate_results([]) == 0


def test_unequal_source_sizes_are_weighted_by_source_not_by_question() -> None:
    # ADE20K 1/1 (1 question) and COCO 0/9 (9 questions): the card gives (1 + 0) / 2 = 0.5; the pooled mean would be 0.1.
    assert utils.cv_bench_aggregate_results(_results("ADE20K", 1, 0) + _results("COCO", 0, 9)) == pytest.approx(0.5)


def test_missing_2d_source_logs_a_warning() -> None:
    messages: list[str] = []
    handler = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        utils.cv_bench_aggregate_results(_results("ADE20K", 1, 3))
        utils.cv_bench_aggregate_results(_results("ADE20K", 1, 1) + _results("COCO", 1, 1))
        utils.cv_bench_aggregate_results(_results("Omni3D", 3, 1))
    finally:
        logger.remove(handler)

    assert len(messages) == 1
    assert "ADE20K" in messages[0]


def _is_correct(answer: str, reply: str) -> bool:
    doc = {"idx": 0, "answer": answer, "type": "3D", "task": "Depth", "source": "Omni3D"}
    return utils.cv_bench_process_results(doc, [reply])["cv_bench_acc"]["is_correct"]


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("B", "(B)"),
        ("(B)", "(B)"),
        ("B.", "(B)"),
        ("(B) door", "(B)"),
        ("The answer is (B).", "(B)"),
        ("Answer: E", "(E)"),
        ("B, the door is closer", "(B)"),
        ("B - door", "(B)"),
        ("B; door", "(B)"),
        ("B \u2013 door", "(B)"),
        ("B\u2014door", "(B)"),
        ("B door", "(B)"),
    ],
)
def test_stated_letter_is_credited(reply: str, answer: str) -> None:
    assert _is_correct(answer, reply)


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        # The first letter of an opening word is not the chosen option.
        ("Based on the image, (A) is closer.", "(B)"),  # was read as B
        ("Bed is closer to the camera.", "(B)"),  # names option A ("bed"), was read as B
        ("Door.", "(D)"),  # was read as D
        ("Chair", "(C)"),  # was read as C
    ],
)
def test_first_letter_of_a_word_is_not_an_answer(reply: str, answer: str) -> None:
    assert not _is_correct(answer, reply)
