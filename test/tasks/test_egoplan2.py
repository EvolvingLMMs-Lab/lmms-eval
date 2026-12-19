from pathlib import Path

import datasets
import pytest
from PIL import Image

from lmms_eval.api.task import ConfigurableTask
from lmms_eval.caching import cache
from lmms_eval.tasks.egoplan2 import utils
from lmms_eval.utils import load_yaml_config

YAML = Path(utils.__file__).with_name("egoplan2.yaml")


def test_yaml_scores_each_current_question_once():
    config = load_yaml_config(str(YAML))
    # Changing data_files would bypass the existing offline dataset cache.
    assert "data_files" not in config["dataset_kwargs"]
    first = {"sample_id": "q1", "domain": "Hobbies", "formatted_question": "Bake?", "ground_truth": "A"}
    second = {"sample_id": "q2", "domain": "Work", "formatted_question": "File?", "ground_truth": "B"}
    # A stale copy can come first, and some questions have two stale copies.
    rows = [dict(second, domain=None), first, dict(second, domain=""), second]
    docs = config["process_docs"](datasets.Dataset.from_list(rows))
    assert list(docs) == [first, second]
    scores = [config["process_results"](doc, ["A"])["egoplan2_mcq_accuracy"] for doc in docs]
    aggregate = config["metric_list"][0]["aggregation"]
    assert aggregate(scores[:1]) == 1.0
    assert aggregate(scores) == 0.5


def test_filter_preserves_keyframes_without_decoding_stale_images():
    features = datasets.Features({"domain": datasets.Value("string"), "keyframes": datasets.Sequence(datasets.Image())})
    rows = [{"domain": None, "keyframes": [b"invalid"]}, {"domain": "Hobbies", "keyframes": [Image.new("RGB", (2, 2), "red")]}]
    docs = utils.egoplan2_process_docs(datasets.Dataset.from_list(rows, features=features))
    assert utils.egoplan2_doc_to_visual(docs[0])[0].getpixel((0, 0)) == (255, 0, 0)


def test_missing_domain_column_is_an_error():
    with pytest.raises(ValueError, match="domain"):
        utils.egoplan2_process_docs(datasets.Dataset.from_dict({"sample_id": ["q1"]}))


# Zero-shot simple task keys recorded with the default model prompt settings.
@pytest.mark.parametrize(
    "old_key",
    [
        pytest.param("requests-v2-23f059e2b29bb5bcf945f79fe1e5b24c7af402e2b051b22859c9492abfb2863e", id="v0.7.4"),
        pytest.param("requests-v2-9657c3e846bc2cc37bddb1686887cf59a5d68c20c04a6217fcdbbf475b8d357e", id="2f752521"),
    ],
)
def test_cached_prompts_from_before_filtering_are_not_reused(tmp_path, monkeypatch, old_key):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path))
    prompts = [f"question {i}" for i in range(1321)]
    old_prompts = prompts[:12] + prompts[:34] * 2 + prompts[34:68] * 2 + prompts[68:102] * 2 + prompts[102:]
    cache.save_to_cache(old_key, [{"doc_id": i, "context": text} for i, text in enumerate(old_prompts)])

    rows = datasets.Dataset.from_dict({"domain": ["Work"] * len(prompts), "formatted_question": prompts, "ground_truth": ["A"] * len(prompts)})
    monkeypatch.setattr(datasets, "load_dataset", lambda **kwargs: datasets.DatasetDict(train=rows))
    config = load_yaml_config(str(YAML))
    task = ConfigurableTask(config={**config, "num_fewshot": 0}, model_name="openai")
    # A limited hit can silently score the wrong prompts before the first out-of-range ID.
    task.build_all_requests(cache_requests=True, limit=34)
    assert [request.args[0] for request in task.instances] == prompts[:34]
    task.build_all_requests(cache_requests=True)
    assert [request.args[0] for request in task.instances] == prompts
