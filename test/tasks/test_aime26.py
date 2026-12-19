from pathlib import Path
from unittest.mock import patch

import datasets
import pytest

from lmms_eval.api.task import ConfigurableMessagesTask, ConfigurableTask
from lmms_eval.protocol import ChatMessages
from lmms_eval.tasks import TaskManager
from lmms_eval.tasks.aime import aime26_utils
from lmms_eval.utils import load_yaml_config

AIME_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "aime"
SAMPLE_DOC = {"problem_idx": 7, "answer": 396, "problem": "\nFind the number of functions $\\pi$ on $A = \\{1,2,3,4,5,6\\}$."}


@pytest.mark.parametrize(("yaml_name", "expected_task", "expected_repeats"), [("aime26.yaml", "aime26", 1), ("aime26_agg8.yaml", "aime26_agg8", 8)])
def test_aime26_yaml_configs(yaml_name, expected_task, expected_repeats):
    config = load_yaml_config(yaml_path=str(AIME_DIR / yaml_name), mode="full")
    assert config["task"] == expected_task and config["dataset_path"] == aime26_utils.AIME26_DATASET_PATH
    assert config["dataset_name"] == "default" and config["test_split"] == "train"
    assert config["dataset_kwargs"]["revision"] == aime26_utils.AIME26_DATASET_REVISION and len(config["dataset_kwargs"]["revision"]) == 40
    assert config.get("repeats", 1) == expected_repeats and config["lmms_eval_specific_kwargs"]["default"]["pre_prompt"] == aime26_utils.DEFAULT_PRE_PROMPT
    for hook in ("doc_to_visual", "doc_to_text", "doc_to_messages", "doc_to_target", "process_results"):
        assert config[hook].__name__ == f"aime26_{hook}"


@pytest.mark.parametrize(("task_type", "expected_cls"), [("simple", ConfigurableTask), ("chat", ConfigurableMessagesTask)])
def test_task_manager_loads_simple_and_chat(task_type, expected_cls):
    fake_ds = datasets.DatasetDict({"train": datasets.Dataset.from_dict({"problem_idx": [1, 7], "answer": [277, 396], "problem": ["Problem 1.", SAMPLE_DOC["problem"]]})})
    tm = TaskManager(include_path=str(AIME_DIR))
    with patch("datasets.load_dataset", return_value=fake_ds) as mock_load:
        loaded = tm.load_task_or_group(["aime26", "aime26_agg8"], task_type=task_type)

    assert mock_load.call_count == 2
    assert all(c.kwargs["path"] == aime26_utils.AIME26_DATASET_PATH and c.kwargs["revision"] == aime26_utils.AIME26_DATASET_REVISION for c in mock_load.call_args_list)

    task = loaded["aime26"]
    assert isinstance(task, expected_cls)
    doc = task.test_docs()[1]
    prompt = task.doc_to_text(doc)
    assert task.doc_to_visual(doc) == [] and task.doc_to_target(doc) == "396"
    assert prompt == f"{aime26_utils.DEFAULT_PRE_PROMPT}\n\n{SAMPLE_DOC['problem'].strip()}"

    if task_type == "chat":
        parsed = ChatMessages(messages=task.doc_to_messages(doc))
        assert parsed.extract_media() == ([], [], [])
        assert parsed.to_openai_messages() == [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

    assert task.process_results(doc, ["$\\boxed{0396}$"]) == {"exact_match": 1.0, "extracted_answers": ["396"]}
    agg = loaded["aime26_agg8"].process_results(doc, [["\\boxed{396}"] * 3 + ["\\boxed{100}"] * 5])
    assert agg["cov@8"] == 1.0 and agg["avg@8"] == pytest.approx(3 / 8) and agg["maj@8"] == 0.0


def test_doc_hooks_and_normalize_gold_answer():
    assert aime26_utils.aime26_doc_to_text(SAMPLE_DOC, {"pre_prompt": "", "post_prompt": "Integer only."}) == f"{SAMPLE_DOC['problem'].strip()}\n\nInteger only."
    for raw, expected in [(0, "0"), (42, "42"), (999, "999"), ("000", "0"), ("042", "42"), (" 277 ", "277")]:
        assert aime26_utils.normalize_gold_answer(raw) == expected
    for bad in (None, True, False, "", "-1", "1000", "42.5", -1, 1000, 42.5):
        with pytest.raises(ValueError):
            aime26_utils.normalize_gold_answer(bad)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("042", "42"),
        ("000", "0"),
        ("First \\boxed{10}, corrected to $\\boxed{\\displaystyle \\text{042}\\,}$.", "42"),
        ("\\boxed{\\mathbf{\\underline{277}}}", "277"),
        ("\\boxed{\\boxed{062}}", "62"),
        ("\\fbox{062}", "62"),
        ("$\\boxed 42$", "42"),
        ("\\boxed{m^2 + n^2 = 42}", "42"),
        ("\\boxed{a + b + ab = 70}", "70"),
        ("\\boxed{\\lfloor 10^{100} S \\rfloor = 669}", "669"),
        ("\\boxed{\\gcd(m, n) = 042}", "42"),
        ("\\boxed{42.0}", "42"),
        ("<think>Maybe \\boxed{17}?</think>\nThe final answer is \\boxed{42}.", "42"),
        ("<thinking>scratch \\boxed{17}</thinking><answer>$\\boxed{062}$</answer>", "62"),
        ("prefilled scratchpad \\boxed{17}</thinking>\n\\boxed{42}", "42"),
        ("<|im_start|>thought\n\\boxed{10}<|im_end|>\n\\boxed{42}", "42"),
        ("<|im_start|>assistant\n<|im_start|>thought\n\\boxed{10}<|im_end|>\n\\boxed{42}", "42"),
        ("<|im_start|>thought\n\\boxed{10}<|im_end|>\n<|im_start|>answer\n42<|im_end|>", "42"),
        ("**The final answer is:** **42**", "42"),
        ("**The answer is 42.**", "42"),
        ("Answer:\n\n277", "277"),
        ("Put your final answer within \\boxed{}.\nFinal Answer: $062$.", "62"),
        ("Put your final answer in \\boxed format.\nFinal Answer: 42", "42"),
    ],
)
def test_extract_aime26_answer_valid(response, expected):
    assert aime26_utils.extract_aime26_answer(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        None,
        "",
        "<think>Still thinking... maybe \\boxed{17}...",
        "<|im_start|>assistant\n<|im_start|>thought\n\\boxed{10}",
        "<think>Maybe \\boxed{42}?</think>\nI cannot solve this.",
        "Answer: 10\n\\boxed{10} wait \\boxed{42",
        "\\boxed{\\boxed{42} + 1",
        "\\boxed{-5}",
        "\\boxed{1000}",
        "\\boxed{42.5}",
        "\\boxed{\\frac{84}{2}}",
        "$\\boxed 42 + 1$",
        "\\boxed{\\(a = 1\\) \\(b = 42\\)}",
        "\\boxed{x \\neq 42}",
        "The answer is not 277.",
        "The answer is 277 or 278.",
        "To find the answer: we compute x = 277.",
        "\\boxed{None}",
        "\\boxed{}",
        "\\boxed{²}",
    ],
)
def test_extract_aime26_answer_rejects_invalid(response):
    assert aime26_utils.extract_aime26_answer(response) is None


def test_process_results_single_and_agg8():
    doc = {"problem_idx": 9, "answer": 29, "problem": "Find the number."}
    assert aime26_utils.aime26_process_results(doc, ["\\boxed{029}"]) == {"exact_match": 1.0, "extracted_answers": ["29"]}
    assert aime26_utils.aime26_process_results({"answer": 0}, ["\\boxed{000}"]) == {"exact_match": 1.0, "extracted_answers": ["0"]}
    assert aime26_utils.aime26_process_results(doc, [""]) == {"exact_match": 0.0, "extracted_answers": [""]}
    assert aime26_utils.aime26_process_results(doc, []) == {"exact_match": 0.0, "extracted_answers": []}

    # Plurality (3 correct vs 5 distinct wrong) + 2-way tie on first 2 samples.
    plurality = aime26_utils.aime26_process_results(doc, ["\\boxed{029}", "\\boxed{10}", "$\\boxed{\\text{29}}$", "\\boxed{11}", "\\boxed{29}", "\\boxed{12}", "\\boxed{13}", "\\boxed{14}"])
    assert plurality["exact_match"] == 1.0 and plurality["cov@8"] == 1.0 and plurality["avg@8"] == pytest.approx(3 / 8)
    assert plurality["maj@2"] == pytest.approx(0.5) and plurality["maj@4"] == 1.0 and plurality["maj@8"] == 1.0

    # Empty exclusion, wrong plurality, all-empty safety, and order-invariant tie credit.
    assert aime26_utils.aime26_process_results(doc, [""] * 5 + ["\\boxed{29}"] * 3)["maj@8"] == 1.0
    assert aime26_utils.aime26_process_results(doc, ["\\boxed{10}"] * 5 + ["\\boxed{29}"] * 3)["maj@8"] == 0.0
    assert aime26_utils.aime26_process_results(doc, [""] * 8)["maj@8"] == 0.0
    assert aime26_utils.aime26_process_results(doc, ["", "\\boxed{29}"])["maj@2"] == 1.0
    for samples, expected in [
        (["\\boxed{29}", "\\boxed{10}"], 0.5),
        (["\\boxed{10}", "\\boxed{29}"], 0.5),
        (["\\boxed{10}", "\\boxed{11}", "\\boxed{29}", "\\boxed{12}"], 0.25),
        (["\\boxed{29}", "\\boxed{10}", "\\boxed{11}", "\\boxed{12}"], 0.25),
    ]:
        assert aime26_utils.aime26_process_results(doc, samples)[f"maj@{len(samples)}"] == pytest.approx(expected)
