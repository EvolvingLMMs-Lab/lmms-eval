import io
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import datasets
import pytest
from PIL import Image

from lmms_eval.api.task import ConfigurableTask
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.mmneedle import prepare, utils
from lmms_eval.utils import load_yaml_config


def _doc(index: int = 0, row: int = 1, col: int = 2) -> dict[str, Any]:
    return {
        "sequence_length": 1,
        "grid_rows": 4,
        "grid_cols": 4,
        "needle_captions": ["A dog on a bench."],
        "needle_locations": [{"image_index": index, "row": row, "col": col}],
    }


def test_prompt_reproduces_the_single_needle_instruction() -> None:
    assert utils.mmneedle_doc_to_text(_doc()) == (
        "Given 1 image indexed from 1 to 1, each divided into 4*4 subimages, identify the subimage that best matches the provided caption. "
        "Respond with 'index, row, column' and nothing else. For example, '1, 2, 3' indicates the subimage in the first image, second row, "
        "and third column. If no match is found, respond only with '-1'.\nCaption: A dog on a bench."
    )
    one_tile = dict(_doc(), sequence_length=10, grid_rows=1, grid_cols=1)
    assert utils.mmneedle_doc_to_text(one_tile).startswith("Given 10 images indexed from 1 to 10, each divided into 1*1 subimage,")


def test_chat_preserves_the_haystack_order_and_puts_the_caption_last(tmp_path: Path) -> None:
    paths = []
    for name, color in (("z.png", "red"), ("a.png", "blue")):
        path = tmp_path / name
        Image.new("RGB", (4, 4), color).save(path)
        paths.append(str(path))
    doc = dict(_doc(), sequence_length=10, haystack_images=paths * 5)

    (message,) = utils.mmneedle_doc_to_messages(doc)
    assert message["role"] == "user"
    *images, text = message["content"]
    assert [item["type"] for item in images] == ["image"] * 10
    assert [item["url"].getpixel((0, 0)) for item in images] == [(255, 0, 0), (0, 0, 255)] * 5
    assert text == {"type": "text", "text": utils.mmneedle_doc_to_text(doc)}


@pytest.mark.parametrize(
    "answer,existence,index,exact",
    [
        ("  ..1, 2,\n 3.. ", 100, 100, 100),
        ("1, 2, 4", 100, 100, 0),
        ("1", 100, 100, 0),
        ("1,2,3", 100, 0, 0),
        ("", 100, 0, 0),
        ("-1.", 0, 0, 0),
    ],
)
def test_positive_answer_extraction(answer: str, existence: float, index: float, exact: float) -> None:
    assert utils.mmneedle_doc_to_target(_doc()) == "1, 2, 3"
    assert utils.mmneedle_process_results(_doc(), [answer]) == {"positive_existence": existence, "positive_index": index, "positive_exact": exact}


@pytest.mark.parametrize("answer,score", [(" .-1. ", 100), ("", 0), ("None", 0), ("0, 0, 0", 0)])
def test_negative_rows_only_contribute_existence(answer: str, score: float) -> None:
    negative = _doc(-1, -1, -1)
    assert utils.mmneedle_doc_to_target(negative) == "-1"
    assert utils.mmneedle_process_results(negative, [answer]) == {"negative_existence": score}


def test_empty_and_missing_responses_keep_separate_denominators(monkeypatch: pytest.MonkeyPatch) -> None:
    task_dir = Path(utils.__file__).parent
    config = load_yaml_config(str(task_dir / "mmneedle_m1_4x4.yaml"))
    positive = _doc()
    negative = _doc(-1, -1, -1)

    def download(task: ConfigurableTask, dataset_kwargs: dict | None) -> None:
        task.dataset = datasets.DatasetDict({"test": datasets.Dataset.from_list([positive, negative])})
        task.dataset_no_image = task.dataset

    monkeypatch.setattr(ConfigurableTask, "download", download)
    task = ConfigurableTask(config=config)
    output = TaskOutput(task=task, task_config=config)
    (filters,) = task._filters
    for doc, responses in [(positive, [None]), (positive, []), (positive, [""]), (positive, ["1, 2, 3"]), (negative, [" .-1. "])]:
        request = SimpleNamespace(resps=responses, filtered_resps={})
        filters.apply([request], [doc])
        metrics = task.process_results(doc, [request.filtered_resps["none"]])
        for metric, score in metrics.items():
            output.sample_metrics[metric, "none"].append(score)
    output.calculate_aggregate_metric(bootstrap_iters=100)
    assert output.sample_counts == {"positive_existence,none": 2, "positive_index,none": 2, "positive_exact,none": 2, "negative_existence,none": 1}
    assert output.agg_metrics["positive_existence,none"] == 100
    assert output.agg_metrics["positive_index,none"] == output.agg_metrics["positive_exact,none"] == 50
    assert output.agg_metrics["negative_existence,none"] == 100
    assert output.agg_metrics["positive_exact_stderr,none"] == pytest.approx(50)
    assert output.agg_metrics["negative_existence_stderr,none"] == "N/A"


def _archive(*names: str) -> zipfile.ZipFile:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, b"jpeg")
    return zipfile.ZipFile(buffer)


def test_prepare_extracts_only_jpegs_of_the_expected_grid(tmp_path: Path) -> None:
    name = "images_stitched/4_4/COCO_val2014_stitched_1.jpg"
    archive = _archive(name)
    path = prepare.extract_jpeg(archive, name, 4, tmp_path)
    assert path == str(tmp_path / name)
    assert Path(path).read_bytes() == b"jpeg"
    assert prepare.extract_jpeg(archive, name, 4, tmp_path) == path


@pytest.mark.parametrize(
    "name",
    [
        "images_stitched/4_4/../../escape.jpg",
        "../images_stitched/4_4/a.jpg",
        "/images_stitched/4_4/a.jpg",
        "images_stitched/2_2/a.jpg",
        "images_stitched/4_4/sub/a.jpg",
        "images_stitched/4_4/a.png",
    ],
)
def test_prepare_rejects_unexpected_archive_paths(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="Unexpected image path"):
        prepare.extract_jpeg(_archive("images_stitched/4_4/other.jpg"), name, 4, tmp_path)
    assert list(tmp_path.rglob("*")) == []
