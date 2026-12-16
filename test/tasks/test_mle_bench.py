from pathlib import Path

import datasets
from PIL import Image

from lmms_eval.tasks.mle_bench import utils
from lmms_eval.utils import load_yaml_config

MLE_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "mle_bench"

# Rows in the shape JunlinHan/Multi-Level_Existence_Bench's data.jsonl serves them: `image` is a file name.
ROWS = [
    {"id": "0", "image": "0.png", "question": "Which of the following appears in this image?", "choices": ["curtain", "television", "cabinet", "mirror"], "answer": "cabinet", "answer_text": "cabinet", "sub_task": "existence_0-30"},
    {"id": "1500", "image": "1500.png", "question": "Which of the following is in the image?", "choices": ["sky", "boat", "sand", "tree"], "answer": "sky", "answer_text": "sky", "sub_task": "existence_60-100"},
]


def test_tasks_load_data_jsonl_at_the_pinned_revision():
    for name in ["mle_bench.yaml", "mle_bench_small.yaml", "mle_bench_medium.yaml", "mle_bench_large.yaml"]:
        kwargs = load_yaml_config(yaml_path=str(MLE_DIR / name), mode="simple")["dataset_kwargs"]
        assert kwargs["data_files"] == {"train": "data.jsonl"}
        assert kwargs["revision"] == utils.REVISION


def test_doc_to_visual_downloads_the_named_image(monkeypatch, tmp_path):
    png = tmp_path / "0.png"
    Image.new("L", (4, 3)).save(png)
    calls = []

    def fake_download(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs))
        return str(png)

    monkeypatch.setattr(utils, "hf_hub_download", fake_download)
    [image] = utils.mle_bench_doc_to_visual(ROWS[0])
    assert image.mode == "RGB" and image.size == (4, 3)
    assert calls == [(utils.REPO_ID, "images/0.png", {"repo_type": "dataset", "revision": utils.REVISION})]


def test_data_jsonl_rows_go_through_prompt_target_scoring_and_size_filters():
    dataset = datasets.Dataset.from_list(ROWS)
    doc = dataset[0]
    assert utils.mle_bench_doc_to_text(doc).splitlines()[:2] == ["Which of the following appears in this image?", "A. curtain"]
    assert utils.mle_bench_doc_to_target(doc) == "C"
    assert utils.mle_bench_process_results(doc, ["C"])["small"]["is_correct"] is True
    assert [row["id"] for row in utils.filter_small(dataset)] == ["0"]
    assert [row["id"] for row in utils.filter_large(dataset)] == ["1500"]


def test_size_filters_split_the_rows_by_sub_task():
    rows = ROWS + [{**ROWS[0], "id": "900", "sub_task": "existence_30-60"}]
    dataset = datasets.Dataset.from_list(rows)
    assert [row["id"] for row in utils.filter_medium(dataset)] == ["900"]
    # Every row lands in exactly one size task, so mle_bench = small + medium + large.
    sizes = [len(size_filter(dataset)) for size_filter in (utils.filter_small, utils.filter_medium, utils.filter_large)]
    assert sizes == [1, 1, 1]
