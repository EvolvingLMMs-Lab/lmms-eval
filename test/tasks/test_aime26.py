from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import datasets
import pytest

from lmms_eval.api.task import ConfigurableMessagesTask, ConfigurableTask
from lmms_eval.protocol import ChatMessages
from lmms_eval.tasks import TaskManager
from lmms_eval.tasks.aime.aime26_utils import (
    AIME26_DATASET_PATH,
    AIME26_DATASET_REVISION,
    DEFAULT_PRE_PROMPT,
    aime26_doc_to_messages,
    aime26_doc_to_target,
    aime26_doc_to_text,
    aime26_doc_to_visual,
    aime26_process_results,
    extract_aime26_answer,
    extract_last_boxed,
    normalize_aime_integer,
    normalize_gold_answer,
)
from lmms_eval.utils import load_yaml_config

AIME_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "aime"

SAMPLE_DOC = {
    "problem_idx": 7,
    "answer": 396,
    "problem": "\nFind the number of functions $\\pi$ mapping $A = \\{1,2,3,4,5,6\\}$ onto $A$.",
}


@pytest.mark.parametrize(
    ("yaml_name", "expected_task", "expected_repeats"),
    [
        ("aime26.yaml", "aime26", 1),
        ("aime26_agg8.yaml", "aime26_agg8", 8),
    ],
)
def test_aime26_yaml_loads_pinned_config_and_functions(yaml_name, expected_task, expected_repeats):
    config = load_yaml_config(yaml_path=str(AIME_DIR / yaml_name), mode="full")
    assert config["task"] == expected_task
    assert config["dataset_path"] == AIME26_DATASET_PATH
    assert config["dataset_name"] == "default"
    assert config["dataset_kwargs"]["revision"] == AIME26_DATASET_REVISION
    assert len(config["dataset_kwargs"]["revision"]) == 40
    assert config["test_split"] == "train"
    assert config.get("repeats", 1) == expected_repeats
    assert config["doc_to_visual"].__name__ == "aime26_doc_to_visual"
    assert config["doc_to_text"].__name__ == "aime26_doc_to_text"
    assert config["doc_to_messages"].__name__ == "aime26_doc_to_messages"
    assert config["doc_to_target"].__name__ == "aime26_doc_to_target"
    assert config["process_results"].__name__ == "aime26_process_results"
    assert config["lmms_eval_specific_kwargs"]["default"]["pre_prompt"] == DEFAULT_PRE_PROMPT


@pytest.mark.parametrize("task_type,expected_cls", [("simple", ConfigurableTask), ("chat", ConfigurableMessagesTask)])
def test_task_manager_loads_aime26_for_simple_and_chat_backends(task_type, expected_cls):
    fake_ds = datasets.DatasetDict(
        {
            "train": datasets.Dataset.from_dict(
                {
                    "problem_idx": [1, 7],
                    "answer": [277, 396],
                    "problem": ["Patrick walked along a road.", SAMPLE_DOC["problem"]],
                }
            )
        }
    )
    tm = TaskManager(include_path=str(AIME_DIR))
    assert "aime26" in tm.all_tasks
    assert "aime26_agg8" in tm.all_tasks

    with patch("datasets.load_dataset", return_value=fake_ds) as mock_load:
        loaded = tm.load_task_or_group(["aime26", "aime26_agg8"], task_type=task_type)

    assert mock_load.call_count == 2
    for call in mock_load.call_args_list:
        assert call.kwargs["path"] == AIME26_DATASET_PATH
        assert call.kwargs["revision"] == AIME26_DATASET_REVISION

    task = loaded["aime26"]
    assert isinstance(task, expected_cls)
    doc = task.test_docs()[1]
    assert task.doc_to_visual(doc) == []
    assert task.doc_to_target(doc) == "396"
    prompt = task.doc_to_text(doc)
    assert prompt.startswith(DEFAULT_PRE_PROMPT)
    assert prompt.endswith(SAMPLE_DOC["problem"].strip())

    if task_type == "chat":
        raw_messages = task.doc_to_messages(doc)
        parsed = ChatMessages(messages=raw_messages)
        assert parsed.extract_media() == ([], [], [])
        assert parsed.to_hf_messages() == [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        assert parsed.to_openai_messages() == [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

    single_metrics = task.process_results(doc, ["$\\boxed{0396}$"])
    assert set(single_metrics.keys()) == {"exact_match", "extracted_answers"}
    assert single_metrics["exact_match"] == 1.0
    assert task.process_results(doc, ["$\\boxed{395}$"])["exact_match"] == 0.0

    # Verify nested-list response shape produced by take_first_k on aime26_agg8.
    agg8 = loaded["aime26_agg8"]
    agg_metrics = agg8.process_results(doc, [["\\boxed{396}"] * 3 + ["\\boxed{100}"] * 5])
    assert agg_metrics["exact_match"] == 1.0
    assert agg_metrics["cov@8"] == 1.0
    assert agg_metrics["avg@8"] == pytest.approx(3 / 8)
    assert agg_metrics["maj@8"] == 0.0
    assert "exact_matches" in agg_metrics


def test_doc_to_visual_text_messages_and_target():
    assert aime26_doc_to_visual(SAMPLE_DOC) == []

    text = aime26_doc_to_text(SAMPLE_DOC)
    assert text == f"{DEFAULT_PRE_PROMPT}\n\n{SAMPLE_DOC['problem'].strip()}"

    custom = aime26_doc_to_text(SAMPLE_DOC, {"pre_prompt": "", "post_prompt": "Give only an integer."})
    assert custom == f"{SAMPLE_DOC['problem'].strip()}\n\nGive only an integer."

    messages = aime26_doc_to_messages(SAMPLE_DOC)
    parsed = ChatMessages(messages=messages)
    assert parsed.to_openai_messages()[0]["content"][0]["text"] == text

    assert aime26_doc_to_target({"answer": 42}) == "42"
    assert aime26_doc_to_target({"answer": "042"}) == "42"
    assert aime26_doc_to_target({"answer": "000"}) == "0"
    assert aime26_doc_to_target({"answer": 0}) == "0"
    assert aime26_doc_to_target({"answer": 42.0}) == "42"


@pytest.mark.parametrize(
    ("raw_gold", "expected"),
    [
        (0, "0"),
        (42, "42"),
        (999, "999"),
        (42.0, "42"),
        ("000", "0"),
        ("042", "42"),
        (" 277 ", "277"),
    ],
)
def test_normalize_gold_answer_valid(raw_gold, expected):
    assert normalize_gold_answer(raw_gold) == expected


@pytest.mark.parametrize(
    "bad_gold",
    [
        None,
        True,
        False,
        "",
        "   ",
        "abc",
        "42.5",
        "-5",
        "1000",
        -1,
        1000,
        42.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        [42],
    ],
)
def test_normalize_gold_answer_rejects_invalid(bad_gold):
    with pytest.raises(ValueError):
        normalize_gold_answer(bad_gold)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The answer is \\boxed{277}.", "277"),
        ("First \\boxed{10}, corrected to \\boxed{277}.", "277"),
        ("\\boxed{\\text{042}}", "\\text{042}"),
        ("\\boxed{\\mathbf{\\underline{277}}}", "\\mathbf{\\underline{277}}"),
        ("\\boxed{\\boxed{062}}", "\\boxed{062}"),
        ("\\fbox{062}", "062"),
        ("$\\boxed 42$", "42"),
        ("$\\boxed 10$ then \\boxed{42}", "42"),
        ("\\boxed { 42 }", " 42 "),
        ("\\boxedfoo{42}", None),
        ("\\boxed{42", None),
        ("\\boxed{10} wait \\boxed{42", None),
        ("\\boxed{\\boxed{42} + 1", None),
        ("\\boxed{10} \\boxed{\\boxed{42} + 1", None),
        ("\\boxed{}", None),
        ("\\boxed{   }", None),
        ("\\boxed{42\\\\}", "42\\\\"),
        ("\\boxed{step\\\\} and \\boxed{42}", "42"),
        ("x = 1 \\\\boxed{42}", None),
        ("x = 1 \\\\\\boxed{42}", "42"),
        ("", None),
    ],
)
def test_extract_last_boxed(text, expected):
    assert extract_last_boxed(text) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("42", "42"),
        ("042", "42"),
        ("000", "0"),
        ("0", "0"),
        ("999", "999"),
        ("+042", "42"),
        (" 42 ", "42"),
        ("$42$", "42"),
        ("$$042$$", "42"),
        ("\\[42\\]", "42"),
        ("\\(042\\)", "42"),
        ("**042**.", "42"),
        ("\\text{042}", "42"),
        ("\\mathbf{277}", "277"),
        ("\\mathrm{\\underline{062}}", "62"),
        ("\\boxed{\\text{042}}", "42"),
        ("{{042}}", "42"),
        ("\\displaystyle 042\\,", "42"),
        ("42.", "42"),
        ("42.0", "42"),
        ("42.00", "42"),
        ("n = 132", "132"),
        ("\\sqrt{N} = 243", "243"),
        ("m + n = 042", "42"),
        ("[ABC] = 42", "42"),
    ],
)
def test_normalize_aime_integer_valid(raw, expected):
    assert normalize_aime_integer(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "   ",
        "-5",
        "-42",
        "-0",
        "1000",
        "2026",
        "42.5",
        "42.01",
        ".5",
        "42..",
        "None",
        "42, 43",
        "42 or 43",
        "a = 1, b = 2",
        "\\(a = 1\\) \\(b = 42\\)",
        "\\[a = 1\\] \\[b = 42\\]",
        "x \\neq 42",
        "x \\le 42",
        "x \\approx 42",
        "we compute x = 5",
        "Step 1: x = 5",
        "not 42",
        "²",
        "٤٢",
        "forty-two",
    ],
)
def test_normalize_aime_integer_rejects_invalid(raw):
    assert normalize_aime_integer(raw) is None


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("277", "277"),
        ("042", "42"),
        ("$277$", "277"),
        ("Therefore, the answer is $\\boxed{042}$.", "42"),
        ("Wait \\boxed{17}, no actually $\\boxed{\\text{042}}$.", "42"),
        # Reasoning tag variants (closed, prefilled closing-only, and unclosed truncated).
        ("<think>Maybe \\boxed{17}? No, it is 42.</think>\nThe final answer is \\boxed{42}.", "42"),
        ("<thinking>Maybe \\boxed{17}?</thinking>\n\\boxed{42}", "42"),
        ("<thought>Maybe \\boxed{17}?</thought>\n\\boxed{42}", "42"),
        ("<reasoning>Maybe \\boxed{17}?</reasoning>\n\\boxed{42}", "42"),
        ("<THINKING>Maybe \\boxed{17}?</THINKING>\n\\boxed{42}", "42"),
        ("prefilled scratchpad \\boxed{17}</thinking>\n\\boxed{42}", "42"),
        ("<think>Let me check \\boxed{42}? Wait, impossible.</think>\nI cannot solve this.", None),
        ("<think>Still thinking... maybe \\boxed{17}...", None),
        ("<thinking>Still thinking... maybe \\boxed{17}...", None),
        ("<thought>Still thinking... maybe \\boxed{17}...", None),
        ("<reasoning>Still thinking... maybe \\boxed{17}...", None),
        ("<think>Reasoning...</think><answer>$\\boxed{062}$</answer>", "62"),
        ("<think>Reasoning...</think><answer>062</answer>", "62"),
        ("<|im_start|>thought\n\\boxed{10}<|im_start|>answer\n\\boxed{277}", "277"),
        ("<|im_start|>thought\n\\boxed{10}", None),
        # Markdown bold/italic answer phrases.
        ("Final Answer: $062$.", "62"),
        ("Final Answer: **42**", "42"),
        ("The answer is **42**.", "42"),
        ("**Final Answer**: **42**", "42"),
        ("**Final Answer:** **277**", "277"),
        ("**Final Answer: 42**", "42"),
        ("**The final answer is:** 42", "42"),
        ("**The final answer is:** **42**", "42"),
        ("**The final answer is** 42", "42"),
        ("**The final answer is: 42**", "42"),
        ("**The answer is 42.**", "42"),
        ("**The answer is 42**.", "42"),
        ("Answer: *42*", "42"),
        ("The answer is __42__.", "42"),
        ("Answer:*42*", "42"),
        ("The answer is: 000", "0"),
        ("Answer:\n277", "277"),
        ("Answer:\n\n277", "277"),
        ("The answer is an integer between 0 and 999.\nFinal Answer: 277", "277"),
        # Empty prompt-echo \boxed{} and prose mentions of \boxed must not mask a real answer phrase.
        ("Put your final answer within \\boxed{}.\nFinal Answer: 42", "42"),
        ("Put your final answer in \\boxed format.\nFinal Answer: 42", "42"),
        # Unclosed later \boxed{ must not fall back to abandoned earlier box, inner box, or phrase.
        ("\\boxed{10} wait \\boxed{42", None),
        ("\\boxed{\\boxed{42} + 1", None),
        ("\\boxed{10} \\boxed{\\boxed{42} + 1", None),
        ("Answer: 10\nActually \\boxed{42", None),
        # Unbraced \boxed <expr> must not truncate invalid expressions.
        ("$\\boxed 42$", "42"),
        ("\\(\\boxed 042\\)", "42"),
        ("The answer is \\boxed 42.", "42"),
        ("$\\boxed 42.5$", None),
        ("$\\boxed 1,000$", None),
        ("$\\boxed 42, 43$", None),
        ("$\\boxed 42!$", None),
        ("$\\boxed 42 + 1$", None),
        # Multi-span math delimiters must not fuse into one expression.
        ("\\boxed{\\(a = 1\\) \\(b = 42\\)}", None),
        ("Final Answer: \\(a = 1\\) \\(b = 42\\)", None),
        ("Final Answer: \\[a = 1\\] \\[b = 42\\]", None),
        # Escaped backslash parity in LaTeX.
        ("Line break \\\\boxed{42}", None),
        ("Line break \\\\\\boxed{42}", "42"),
        ("\\boxed{step\\\\} and \\boxed{42}", "42"),
        # Out-of-range integers consistently rejected.
        ("\\boxed{-5}", None),
        ("\\boxed{1000}", None),
        # Invalid prose / malformed replies.
        ("The answer is not 277.", None),
        ("The answer is 277 or 278.", None),
        ("The answer is 277 times larger than 1.", None),
        ("To find the answer: we compute x = 277.", None),
        ("I got stuck after computing 277.", None),
        ("\\boxed{None}", None),
        ("\\boxed{}", None),
        ("\\boxed{42", None),
        ("\\boxed{²}", None),
        ("²", None),
        ("", None),
        ("   \n\t ", None),
        (None, None),
    ],
)
def test_extract_aime26_answer(response, expected):
    assert extract_aime26_answer(response) == expected


def test_process_results_single_keys_and_malformed_inputs():
    doc = {"problem_idx": 2, "answer": 62, "problem": "Find the number."}

    correct = aime26_process_results(doc, ["62"])
    assert set(correct.keys()) == {"exact_match", "extracted_answers"}
    assert correct["exact_match"] == 1.0
    assert correct["extracted_answers"] == ["62"]

    assert aime26_process_results(doc, ["\\boxed{062}"])["exact_match"] == 1.0
    assert aime26_process_results(doc, ["\\boxed{63}"])["exact_match"] == 0.0
    assert aime26_process_results(doc, [""])["exact_match"] == 0.0
    assert aime26_process_results(doc, [None])["exact_match"] == 0.0
    assert aime26_process_results(doc, ["\\boxed{²}"])["exact_match"] == 0.0
    empty = aime26_process_results(doc, [])
    assert set(empty.keys()) == {"exact_match", "extracted_answers"}
    assert empty["exact_match"] == 0.0


def test_process_results_agg8_metrics_empty_filtering_and_tie_invariance():
    doc = {"problem_idx": 9, "answer": 29, "problem": "Find the number."}

    # Plurality correct: 3 correct (different formats), 5 distinct wrong answers.
    plurality = aime26_process_results(
        doc,
        [
            "\\boxed{029}",
            "\\boxed{10}",
            "$\\boxed{\\text{29}}$",
            "\\boxed{11}",
            "\\boxed{29}",
            "\\boxed{12}",
            "\\boxed{13}",
            "\\boxed{14}",
        ],
    )
    assert plurality["exact_match"] == 1.0
    assert plurality["cov@2"] == 1.0
    assert plurality["cov@4"] == 1.0
    assert plurality["cov@8"] == 1.0
    assert plurality["avg@2"] == pytest.approx(0.5)
    assert plurality["avg@4"] == pytest.approx(0.5)
    assert plurality["avg@8"] == pytest.approx(3 / 8)
    # 2-way tie on first 2 samples ("29" vs "10") -> expected tie credit 0.5.
    assert plurality["maj@2"] == pytest.approx(0.5)
    assert plurality["maj@4"] == 1.0
    assert plurality["maj@8"] == 1.0

    # Unparseable/empty replies are filtered out before plurality voting:
    # 5 empty + 3 correct -> maj@8 == 1.0.
    mostly_empty = aime26_process_results(doc, ["", "", "", "", "", "\\boxed{29}", "\\boxed{29}", "\\boxed{29}"])
    assert mostly_empty["exact_match"] == 0.0
    assert mostly_empty["cov@8"] == 1.0
    assert mostly_empty["avg@8"] == pytest.approx(3 / 8)
    assert mostly_empty["maj@8"] == 1.0

    # 5 wrong + 3 correct -> maj@8 == 0.0.
    wrong_plurality = aime26_process_results(doc, ["\\boxed{10}"] * 5 + ["\\boxed{29}"] * 3)
    assert wrong_plurality["maj@8"] == 0.0

    # All empty replies -> every metric 0.0, no crash.
    all_empty = aime26_process_results(doc, [""] * 8)
    assert all_empty["exact_match"] == 0.0
    assert all_empty["cov@8"] == 0.0
    assert all_empty["avg@8"] == 0.0
    assert all_empty["maj@8"] == 0.0

    # Order invariance: maj@2 and maj@4 are invariant under every permutation of the k samples.
    for pair in permutations(["\\boxed{29}", "\\boxed{10}"]):
        assert aime26_process_results(doc, list(pair))["maj@2"] == pytest.approx(0.5)

    for pair in permutations(["\\boxed{29}", ""]):
        assert aime26_process_results(doc, list(pair))["maj@2"] == 1.0

    tied_four = ["\\boxed{29}", "\\boxed{29}", "\\boxed{10}", "\\boxed{10}"]
    for perm in set(permutations(tied_four)):
        assert aime26_process_results(doc, list(perm))["maj@4"] == pytest.approx(0.5)

    four_way_tie = ["\\boxed{29}", "\\boxed{10}", "\\boxed{11}", "\\boxed{12}"]
    for perm in permutations(four_way_tie):
        assert aime26_process_results(doc, list(perm))["maj@4"] == pytest.approx(0.25)
