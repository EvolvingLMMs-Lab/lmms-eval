from pathlib import Path

import pytest
from datasets import Dataset
from PIL import Image

from lmms_eval import utils as config_loader
from lmms_eval.protocol import ChatMessages
from lmms_eval.tasks.tabverse import prompts, utils

TASKS = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "tabverse"


def source_table():
    columns = {
        "id": [0, 1],
        "image_id": ["first", "next"],
        "dataset": ["sqa", "sqa"],
        "query": ["Which row?", "How tall?"],
        "label": [["a", "b"], ["2"]],
        "question_category": ["Multi-Item Lookup", "Simple Lookup"],
    }
    for fmt in utils.FORMATS:
        columns[f"{fmt}_image"] = [Image.new("L", (2, 3)), Image.new("L", (4, 5))]
        columns[f"{fmt}_code"] = [f"{fmt} A", f"{fmt} B"]
    for subtask in utils.SUC_TASKS:
        columns[subtask] = ["one", "two"]
    return Dataset.from_dict(columns)


def test_suc_split_selects_image_and_preserves_ids_across_blocks():
    dataset = utils.suc_latex_image(source_table())
    assert dataset["id"][:] == [0, 1] * 10
    assert dataset["subtask"][:] == [name for name in utils.SUC_TASKS for _ in range(2)]
    assert "image" in dataset.column_names
    assert all(f"{fmt}_image" not in dataset.column_names for fmt in utils.FORMATS)
    assert utils.suc_target(dataset[1]) == "two"
    scores = utils.suc_results(dataset[1], ["two"])
    assert scores["exact_match"] == scores["table_partition_exact_match"] == 1
    assert "table_last_cell_exact_match" not in scores


def test_leaf_projects_only_requested_image_or_markup(monkeypatch):
    source = source_table()

    def templates(filename, checkout):
        return {
            "SYSTEM_PROMPT": filename,
            "TASK_PROMPT_GENERAL": "QA {query}",
            "TASK_PROMPTS_SUC": {name: name for name in utils.SUC_TASKS},
            "GEN_PROMPTS": {fmt: f"Write {fmt}" for fmt in utils.FORMATS},
            "separator": "\n",
        }

    monkeypatch.setattr(prompts, "_templates", templates)
    for yaml_path in sorted(TASKS.glob("tabverse_*.yaml")):
        config = config_loader.load_yaml_config(yaml_path=str(yaml_path))
        options = config["lmms_eval_specific_kwargs"]["default"]
        ds = config["process_docs"](source)
        row = ds[0]
        wire = ChatMessages(messages=config["doc_to_messages"](row, options)).to_openai_messages()
        assert [turn["role"] for turn in wire] == ["system", "user"]
        runners = {"image": "vlm.py", "vlm_text": "vlm_text.py", "llm_text": "llm.py"}
        runner = "gen.py" if options["family"] == "sr" else runners[options["modality"]]
        assert wire[0]["content"][0]["text"] == runner
        expected = {
            "qa": "QA Which row?",
            "suc": "table_partition",
            "sr": f"Write {options.get('target_format')}",
        }[options["family"]]
        parts = wire[1]["content"]
        if options["modality"] == "image":
            assert [p["type"] for p in parts] == ["image_url", "text"]
            assert parts[-1]["text"] == expected
            assert config["doc_to_visual"](row)[0].mode == "RGB"
            assert config["doc_to_visual"](row)[0].size == (2, 3)
        else:
            assert parts == [{"type": "text", "text": expected + "\n" + row[f"{options['source_format']}_code"]}]
            assert config["doc_to_visual"](row) == []
        assert config["generation_kwargs"]["max_new_tokens"] == (5000 if options["family"] == "sr" else 256)
        if options["family"] == "sr":
            assert row[config["doc_to_target"]] == row[f"{options['target_format']}_code"]


def test_structure_leaves_fail_at_load_without_scoring_dependencies(monkeypatch):
    real_find_spec = utils.importlib.util.find_spec
    monkeypatch.setattr(utils.importlib.util, "find_spec", lambda name, *args: None if name == "markdown" else real_find_spec(name, *args))
    with pytest.raises(ImportError, match="Markdown"):
        utils.sr_html_image(source_table())
    assert len(utils.html_image(source_table())) == 2


def test_missing_request_and_undefined_metric_denominators():
    doc = source_table()[0]
    assert utils.qa_target(doc) == "a, b"
    assert utils.qa_results(doc, ["b; a"])["exact_match"] == 1
    with pytest.raises(RuntimeError, match="request failed"):
        utils.qa_results(doc, ["[LMMS_EVAL_BUDGET_EXCEEDED]"])
    reference = "<table><tr><td>a</td></tr></table>"
    sr_doc = {"id": 1, "dataset": "sqa", "html_code": reference}
    assert utils.sr_html_results(sr_doc, ["ERROR"]) == {}
    assert utils.sr_html_results(sr_doc, ["  ERROR\n"]) == {}
    assert utils.sr_html_results(sr_doc, [" \t "]) == {}
    invalid = utils.sr_html_results(sr_doc, ["not a table"])
    assert invalid["grits_top"] == invalid["sqa_grits_top"] == 0.0
    assert invalid["sqa_grits_top_zero_pen"] == 0.0
    assert "sqa_grits_top_valid_only" not in invalid
    assert "tabfact_grits_top" not in invalid
    valid = utils.sr_html_results(sr_doc, [reference])
    assert valid["grits_top_valid_only"] == valid["sqa_grits_top_valid_only"] == 1.0
