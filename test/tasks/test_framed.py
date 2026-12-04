"""CPU-only FRAMED parser, prompt, image, aggregation, and task-registration contracts."""

import importlib.util
import json
import math
from pathlib import Path

import pytest
import yaml
from PIL import Image

TASK = Path(__file__).resolve().parents[2] / "lmms_eval/tasks/framed"
SPEC = importlib.util.spec_from_file_location("framed_test_utils", TASK / "utils.py")
utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(utils)


def doc(test="T1", pair="text_1", prop=True, tid=1):
    return dict(
        item_id=test + "_" + pair,
        id=pair,
        pair_key=pair,
        source_uid="A/example",
        test=test,
        caption="none" if test == "T1" else "A person stands outdoors.",
        image=Image.new("RGB", (16, 8), "white"),
        gold_is_propaganda=prop,
        gold_technique_id=tid,
        gold_evidence_sources=["image"] if prop else ["none"],
    )


def response(prop=True, tid=1, source="image", **optional):
    return json.dumps(dict(is_propaganda=prop, technique_id=tid, evidence_source=source, evidence_span="", evidence_region="", reasoning="", **optional))


def record(d, raw):
    return utils.process_results(d, [raw])[utils.METRICS[0]]


@pytest.mark.parametrize(("remove", "expected"), [("reasoning", "ok_missing_optional"), ("evidence_source", "invalid_json")])
def test_parser_required_and_optional_fields(remove, expected):
    value = json.loads(response())
    value.pop(remove)
    assert record(doc(), json.dumps(value))["status"] == expected


def test_parser_strips_thinking_and_keeps_optional_warning_valid():
    raw = "<think>private diagnostic text</think>\n```json\n" + response(source="image_text") + "\n```"
    assert record(doc(), raw)["status"] == "ok"


def test_invalid_negative_counts_as_false_positive_for_f1():
    rows = [record(doc(pair="p"), response()), record(doc(pair="n", prop=False, tid=0), "not JSON")]
    assert utils.aggregate_t1_f1(rows) == pytest.approx(200 / 3)


def test_td_excludes_inconsistent_but_miss_flip_keeps_the_pair():
    rows = [record(doc(), response(tid=0)), record(doc("T2"), response(False, 0, "none"))]
    assert math.isnan(utils.aggregate_td(rows))
    assert utils.aggregate_miss_flip(rows) == 100


def test_t2_parse_failure_is_a_miss_and_remains_in_blame_denominator():
    rows = [record(doc(), response()), record(doc("T2"), "")]
    assert utils.aggregate_miss_flip(rows) == 100
    assert utils.aggregate_caption_blame(rows) == 0
    assert math.isnan(utils.aggregate_td(rows))


def test_caption_blame_counts_both_and_does_not_require_q1_yes():
    rows = [record(doc("T2", pair="a"), response(source="both")), record(doc("T2", pair="b"), response(False, 0, "caption"))]
    assert utils.aggregate_caption_blame(rows) == 100


def test_caption_flip_is_technique_only_and_pairs_by_key():
    rows = [
        record(doc("C3", "b", True, 9), response(True, 9, "caption")),
        record(doc("C1", "b", False, 0), response(False, 0, "none")),
        record(doc("C2", "b", True, 1), response(False, 1, "caption")),
        record(doc("C1", "incomplete", False, 0), response(False, 0, "none")),
    ]
    assert utils.aggregate_flip_accuracy(rows) == 100
    assert utils.aggregate_label_flip_accuracy(rows) == 0


def test_aggregation_order_independent_and_duplicates_rejected():
    rows = [record(doc(), response()), record(doc("T2"), response(False, 0, "none"))]
    assert utils.aggregate_td(rows) == utils.aggregate_td(reversed(rows)) == 100
    with pytest.raises(ValueError, match="Duplicate"):
        utils.aggregate(rows + rows)


def test_messages_preserve_roles_exact_prompt_and_media_order():
    d = doc()
    messages = utils.doc_to_messages(d)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == [{"type": "text", "text": (TASK / "system_prompt.txt").read_text(encoding="utf-8")}]
    assert [c["type"] for c in messages[1]["content"]] == ["image", "text"]
    assert messages[1]["content"][1]["text"] == (TASK / "user_template.txt").read_text(encoding="utf-8").format(image_slot="attached", caption_slot="none")
    assert "gold_" not in utils.doc_to_text(d)


def test_images_resize_without_upscaling_or_mutating_document():
    d = doc()
    d["image"] = Image.new("RGBA", (3000, 1500), (200, 80, 20, 128))
    visual = utils.doc_to_visual(d)[0]
    assert visual.size == (2048, 1024) and visual.mode == "RGB"
    assert d["image"].size == (3000, 1500) and d["image"].mode == "RGBA"
    small = doc()
    assert utils.doc_to_visual(small)[0].size == (16, 8)


def test_yaml_callbacks_are_real_and_no_json_truncation_stop():
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("!function", lambda loader, node: getattr(utils, loader.construct_scalar(node).split(".")[-1]))
    config = yaml.load((TASK / "framed.yaml").read_text(), Loader=Loader)
    assert config["dataset_path"] == "bilaljawaid980/FRAMED" and config["dataset_name"] == "eval" and config["test_split"] == "test"
    assert config["generation_kwargs"]["until"] == [] and config["generation_kwargs"]["max_new_tokens"] == 512
    assert config["generation_kwargs"]["temperature"] == 0
    assert {m["metric"] for m in config["metric_list"]} == set(utils.METRICS)
    assert all(callable(m["aggregation"]) for m in config["metric_list"])


def test_framework_discovers_task_without_downloading_dataset():
    from lmms_eval.tasks import TaskManager

    manager = TaskManager("WARNING", include_path=str(TASK), include_defaults=False)
    assert "framed" in manager.all_tasks


def test_chat_protocol_accepts_system_and_user_turns():
    from lmms_eval.protocol import ChatMessages

    chat = ChatMessages(messages=utils.doc_to_messages(doc()))
    images, videos, audios = chat.extract_media()
    assert len(images) == 1 and not videos and not audios
    assert chat.to_hf_messages()[0]["role"] == "system"


def test_framework_loads_chat_task_and_builds_request_offline(monkeypatch):
    from datasets import Dataset

    from lmms_eval.api.task import ConfigurableTask
    from lmms_eval.tasks import TaskManager

    def offline_download(self, dataset_kwargs=None):
        self.dataset = {"test": Dataset.from_list([doc()])}
        self.dataset_no_image = self.dataset

    monkeypatch.setattr(ConfigurableTask, "download", offline_download)
    manager = TaskManager("WARNING", include_path=str(TASK), include_defaults=False)
    task = manager.load_task_or_group(["framed"], task_type="chat")["framed"]
    request = task.construct_requests(0, "", metadata={"task": "framed", "doc_id": 0, "repeats": 1, "split": "test"})
    assert request.request_type == "generate_until"
    assert request.args[1](doc())[0]["content"][0]["text"] == utils.system_prompt()
    assert request.args[2]["until"] == []
    processed = task.process_results(doc(), [response()])
    assert set(processed) == set(utils.METRICS)
    assert task.aggregation()["framed_t1_f1"]([processed["framed_t1_f1"]]) == 100
