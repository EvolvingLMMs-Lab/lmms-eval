import math
from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset
from PIL import Image

from lmms_eval.baselines.comparison import compare_with_baseline, paired_key
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.slake import utils


def test_slake_process_docs_filters_language_and_adds_id():
    dataset = Dataset.from_list(
        [
            {"qid": 1, "q_lang": "en", "question": "Q?", "answer": "Yes"},
            {"qid": 2, "q_lang": "zh", "question": "问?", "answer": "是"},
        ]
    )

    processed = utils.slake_process_docs_en(dataset)

    assert len(processed) == 1
    assert processed[0]["id"] == "1"
    assert processed[0]["q_lang"] == "en"


def test_slake_doc_to_text_uses_prompts():
    doc = {"question": "What modality is used?"}

    prompt = utils.slake_doc_to_text(doc, {"pre_prompt": "Question: ", "post_prompt": "\nAnswer:"})

    assert prompt == "Question: What modality is used?\nAnswer:"


def test_slake_doc_to_visual_accepts_pil_image():
    image = Image.new("RGB", (4, 4), color="white")
    doc = {"image": image, "img_name": "unused.jpg"}

    visuals = utils.slake_doc_to_visual(doc)

    assert len(visuals) == 1
    assert visuals[0].mode == "RGB"


def test_slake_doc_to_messages_contains_image_then_text():
    image = Image.new("RGB", (4, 4), color="white")
    doc = {"image": image, "img_name": "unused.jpg", "question": "What modality is used?"}

    messages = utils.slake_doc_to_messages(doc, {"post_prompt": "\nAnswer:"})

    assert messages[0]["role"] == "user"
    assert messages[0]["content"][0]["type"] == "image"
    assert messages[0]["content"][0]["url"].mode == "RGB"
    assert messages[0]["content"][1] == {"type": "text", "text": "What modality is used?\nAnswer:"}


def test_slake_resolve_zip_member_accepts_imgs_prefix(monkeypatch, tmp_path):
    import zipfile

    archive_path = tmp_path / "imgs.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("imgs/xmlab102/source.jpg", b"demo")
    monkeypatch.setattr(utils, "_slake_image_zip_path", lambda: str(archive_path))

    assert utils._resolve_zip_member("xmlab102/source.jpg") == "imgs/xmlab102/source.jpg"


def test_slake_normalize_answer_handles_case_punctuation_and_yes_no():
    assert utils.normalize_answer(" Yes. ") == "yes"
    assert utils.normalize_answer("是的。") == "yes"
    assert utils.normalize_answer("不包含") == "no"
    assert utils.normalize_answer("不可以") == "no"
    assert utils.normalize_answer("不正常") == "no"
    assert utils.normalize_answer("Left Lung, Right") == "left lung right"
    assert utils.normalize_answer("CT (computed tomography)") == "ct"
    assert utils.normalize_answer("X-Ray") == utils.normalize_answer("xray")
    assert utils.normalize_answer("胸腔（肺部）") == "胸腔"


@pytest.mark.parametrize(
    "question, answer, reply, expected",
    [
        ("肺是异常的吗?", "是的", "异常", True),
        ("肺是异常的吗?", "是的", "正常", False),
        ("肺看起来不正常吗?", "是的", "不正常", True),
        ("脾脏是否存在异常?", "否", "正常", True),
        ("脾脏是否存在异常?", "否", "异常", False),
        ("这张图片看起来正常吗?", "不正常", "不是", True),
        ("这张图片看起来正常吗?", "不正常", "正常", False),
    ],
)
def test_slake_normal_and_abnormal_follow_the_question(question, answer, reply, expected):
    doc = {"qid": 1, "q_lang": "zh", "question": question, "answer": answer, "answer_type": "CLOSED"}

    assert utils.slake_process_results(doc, [reply])["slake_accuracy"]["is_correct"] is expected


@pytest.mark.parametrize(
    "language, target, reply, expected",
    [
        ("en", "CT", "(CT)", True),
        ("en", "CT", " (ct). ", True),
        ("zh", "肺", "（肺）。", True),
        ("zh", "肺", "（肺）", True),
        ("en", "CT", "(MRI)", False),
        ("en", "CT", "(CT) (MRI)", False),
        ("en", "CT", "()", False),
    ],
)
def test_slake_parenthesized_answers(language, target, reply, expected):
    doc = {"q_lang": language, "answer": target, "answer_type": "OPEN"}
    assert utils.slake_process_results(doc, [reply])["slake_accuracy"]["is_correct"] is expected


def test_slake_process_results_exact_match_with_metadata():
    doc = {
        "qid": 7,
        "q_lang": "en",
        "answer": "CT",
        "answer_type": "OPEN",
        "modality": "CT",
        "content_type": "Modality",
    }

    result = utils.slake_process_results(doc, ["ct"])
    record = result["slake_accuracy"]

    assert record["is_correct"] is True
    assert record["language"] == "en"
    assert record["answer_type"] == "open"
    assert record["modality"] == "ct"
    assert record["content_type"] == "modality"


def test_slake_aggregate_accuracy_and_subgroups():
    rows = [
        {"is_correct": True, "language": "en", "answer_type": "open", "modality": "ct", "content_type": "modality"},
        {"is_correct": False, "language": "zh", "answer_type": "closed", "modality": "mri", "content_type": "organ"},
        {"is_correct": True, "language": "zh", "answer_type": "closed", "modality": "mri", "content_type": "organ"},
    ]

    assert utils.slake_aggregate_accuracy(rows) == 2 / 3
    assert utils.slake_aggregate_open_accuracy(rows) == 1.0
    assert utils.slake_aggregate_closed_accuracy(rows) == 0.5
    assert utils.slake_aggregate_ct_accuracy(rows) == 1.0
    assert utils.slake_aggregate_mri_accuracy(rows) == 0.5
    assert utils.slake_aggregate_organ_accuracy(rows) == 0.5


AGGREGATIONS = {metric: getattr(utils, f"slake_aggregate_{metric.removeprefix('slake_')}") for metric in utils.SLAKE_METRICS}


def _result(qid, modality, correct, answer_type="OPEN", content_type="Organ"):
    doc = {
        "qid": qid,
        "q_lang": "en",
        "question": "Which organ is shown?",
        "answer": "liver",
        "answer_type": answer_type,
        "modality": modality,
        "content_type": content_type,
    }
    return utils.slake_process_results(doc, ["liver" if correct else "spleen"])


def _aggregate(results):
    task = SimpleNamespace(aggregation=lambda: AGGREGATIONS, higher_is_better=lambda: {m: True for m in AGGREGATIONS}, args=None)
    output = TaskOutput(task=task, task_name="slake_en", task_config={})
    for result in results:
        for metric, item in result.items():
            output.sample_metrics[(metric, "none")].append(item)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    return output


def test_every_slake_metric_has_a_subgroup_mapping():
    mapped = {metric for group in utils._SUBGROUP_METRICS.values() for metric in group.values()}
    assert mapped | {"slake_accuracy"} == set(utils.SLAKE_METRICS)


@pytest.mark.parametrize(
    "answer_type, modality, content_type, expected",
    [
        ("OPEN", "CT", "Organ", {"slake_accuracy", "slake_open_accuracy", "slake_ct_accuracy", "slake_organ_accuracy"}),
        ("CLOSED", "X-Ray", "KG", {"slake_accuracy", "slake_closed_accuracy", "slake_xray_accuracy", "slake_kg_accuracy"}),
        ("CLOSED", "MRI", "Abnormality", {"slake_accuracy", "slake_closed_accuracy", "slake_mri_accuracy", "slake_abnormality_accuracy"}),
        ("", "PET", "", {"slake_accuracy"}),
    ],
)
def test_slake_record_goes_only_to_its_own_subgroups(answer_type, modality, content_type, expected):
    result = _result(1, modality, True, answer_type, content_type)

    assert set(result) == expected
    assert all(record["score"] == 1 for record in result.values())


def test_slake_subgroup_counts_and_stderr_use_the_subgroup_rows():
    ct_scores = [1, 0, 0, 0]
    results = [_result(i, "CT", bool(score)) for i, score in enumerate(ct_scores)]
    results += [_result(10 + i, "MRI", True) for i in range(8)]

    output = _aggregate(results)

    assert output.agg_metrics["slake_accuracy,none"] == 9 / 12
    assert output.agg_metrics["slake_ct_accuracy,none"] == 1 / 4
    assert output.sample_counts["slake_ct_accuracy,none"] == 4
    assert output.sample_counts["slake_accuracy,none"] == 12
    assert output.agg_metrics["slake_ct_accuracy_stderr_clt,none"] == pytest.approx(np.std(ct_scores, ddof=1) / math.sqrt(4))
    assert output.agg_metrics["slake_accuracy_stderr_clt,none"] != "N/A"
    # no X-ray rows: no 0.0 accuracy for a subgroup that isn't there
    assert "slake_xray_accuracy,none" not in output.agg_metrics


def test_slake_baseline_pairs_only_the_subgroup_questions():
    modalities = ["CT"] * 4 + ["MRI"] * 8
    current = [{"doc_id": i, "filter": "none", **_result(i, m, i < 2)} for i, m in enumerate(modalities)]
    baseline = [{"doc_id": i, "filter": "none", **_result(i, m, i >= 4)} for i, m in enumerate(modalities)]

    result = compare_with_baseline({"slake_ct_accuracy,none": 0.5}, current, baseline)

    assert result[paired_key("slake_ct_accuracy", "n", "none")] == 4
    assert result[paired_key("slake_ct_accuracy", "mean_diff", "none")] == 0.5
    assert result[paired_key("slake_ct_accuracy", "baseline_mean", "none")] == 0.0
