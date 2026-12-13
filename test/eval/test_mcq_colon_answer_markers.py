"""``답변:`` (Korean) and ``答え:`` / ``正解:`` (Japanese) declare an answer, like ``정답:``, ``답:`` and ``答えは``."""

import pytest

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer, extract_mcq_answer

ABCD = list("ABCD")


@pytest.mark.parametrize(
    "response, expected",
    [
        ("최종 답변: C", "C"),
        ("답변: C", "C"),
        ("답변：B", "B"),
        ("이미지를 보면 자동차가 두 대 있습니다.\n\n최종 답변: D", "D"),
        # An unusable declaration abstains, as with the other markers.
        ("답변: 잘 모르겠습니다", ""),
        ("답변: C 또는 D", ""),
    ],
)
def test_dapbyeon_colon_declares_the_answer(response, expected):
    assert extract_final_mcq_answer(response, ABCD) == expected
    assert extract_mcq_answer(response, ABCD) == expected


def test_dapbyeon_without_a_colon_is_not_a_declaration():
    # ``답변은 다음과 같습니다`` ("the answer is as follows") introduces the answer, so
    # it must not turn into an unusable declaration that hides the standalone ``C``.
    response = "질문에 대한 답변은 다음과 같습니다.\nC"
    assert extract_final_mcq_answer(response, ABCD) == "C"
    assert extract_mcq_answer(response, ABCD) == "C"


@pytest.mark.parametrize(
    "response, expected",
    [
        ("答え: B", "B"),
        ("答え：C", "C"),
        ("最終的な答え: A", "A"),
        ("正解: B", "B"),
        ("この問題の正解：D", "D"),
        ("正解: BかC", ""),
    ],
)
def test_japanese_colon_markers_declare_the_answer(response, expected):
    assert extract_final_mcq_answer(response, ABCD) == expected
    assert extract_mcq_answer(response, ABCD) == expected


def test_seikai_without_a_colon_is_not_a_declaration():
    response = "正解は以下の通りです。\nB"
    assert extract_final_mcq_answer(response, ABCD) == "B"
    assert extract_mcq_answer(response, ABCD) == "B"


@pytest.mark.parametrize(
    "response, expected",
    [
        # ``不正解:`` ("incorrect:") labels a wrong option; it is not ``正解:`` ("correct answer:").
        ("選択肢Aは不正解: A", ""),
        ("正解: B\n不正解: A", "B"),
        ("不正解: A\n正解: B", "B"),
    ],
)
def test_fuseikai_is_not_a_declaration(response, expected):
    assert extract_final_mcq_answer(response, ABCD) == expected
    assert extract_mcq_answer(response, ABCD) == expected
