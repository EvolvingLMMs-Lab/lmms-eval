import hashlib
import json
import os

import pytest
from datasets import config
from datasets.utils import file_utils

from lmms_eval.tasks.tabverse import prompts


@pytest.fixture
def template_checkout(tmp_path, monkeypatch):
    source = tmp_path / "src"
    source.mkdir()
    for filename, table in [("vlm.py", None), ("vlm_text.py", "table_text"), ("llm.py", "table"), ("gen.py", None)]:
        program = (
            f'SYSTEM_PROMPT = "system {filename}"\n'
            'TASK_PROMPT_GENERAL = "open {query}"\n'
            'TASK_PROMPT_BINARY = "label {query}"\n'
            'TASK_PROMPTS_SUC = {"reverse_lookup": "at {reverse_lookup_row},{reverse_lookup_col}", '
            '"cell_lookup": "find {cell_value}", "number_of_rows": "height"}\n'
            'GEN_PROMPTS = {"markdown": "produce MD"}\n'
            'raise AssertionError("The template file was executed")\n'
        )
        if table:
            program += f'user = f"{{prompt}} | {{{table}}}"\n'
        path = source / filename
        path.write_text(program, encoding="utf-8")
        monkeypatch.setitem(prompts._SHA256, filename, hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setenv("TABVERSE_PROMPT_DIR", str(tmp_path))
    yield source
    prompts._templates.cache_clear()


@pytest.mark.parametrize("dataset,prefix", [("FEVEROUS", "label"), ("tabfact", "label"), ("sqa", "open")])
def test_qa_roles_and_literal_table(template_checkout, dataset, prefix):
    doc = {"dataset": dataset, "query": "{k}?", "html_code": " {x}\n"}
    for mode, filename in prompts._RUNNERS.items():
        suffix = "" if mode == "image" else " |  {x}\n"
        assert prompts.build_prompt(doc, "qa", mode, "html") == (f"system {filename}", f"{prefix} {{k}}?{suffix}")


def test_suc_flat_fields_and_sr(template_checkout):
    doc = {"cell_value": "a{0}", "reverse_lookup_indices": "0|17"}
    for task, expected in [("reverse_lookup", "at 0,17"), ("cell_lookup", "find a{0}"), ("number_of_rows", "height")]:
        assert prompts.build_prompt(doc, "suc", "image", "latex", subtask=task) == ("system vlm.py", expected)
    assert prompts.build_prompt({}, "sr", "image", "html", target_format="markdown") == ("system gen.py", "produce MD")
    with pytest.raises(ValueError, match="requires an image"):
        prompts.build_prompt(doc, "sr", "llm_text", "html", target_format="markdown")


def test_rejects_modified_template_file(template_checkout):
    (template_checkout / "vlm.py").write_text("raise ValueError()")
    with pytest.raises(ValueError, match="checksum mismatch for vlm.py"):
        prompts.build_prompt({}, "qa", "image", "html")


def test_download_cache_serves_verified_templates_without_network(template_checkout, tmp_path, monkeypatch):
    monkeypatch.delenv("TABVERSE_PROMPT_DIR")
    monkeypatch.setattr(config, "DOWNLOADED_DATASETS_PATH", tmp_path / "downloads")
    monkeypatch.setattr(file_utils, "fsspec_head", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        file_utils,
        "fsspec_get",
        lambda url, stream, **kwargs: stream.write((template_checkout / "gen.py").read_bytes()),
    )
    request = ({}, "sr", "image", "latex")
    expected = prompts.build_prompt(*request, target_format="markdown")
    prompts._templates.cache_clear()
    monkeypatch.setattr(
        file_utils,
        "fsspec_head",
        lambda *args, **kwargs: pytest.fail("unexpected HEAD for cached templates"),
    )
    monkeypatch.setattr(
        file_utils,
        "fsspec_get",
        lambda *args, **kwargs: pytest.fail("unexpected GET for cached templates"),
    )
    assert prompts.build_prompt(*request, target_format="markdown") == expected


# Optional replay against a separately obtained authors' checkout. Expected digests
# cover each complete ordered pair (system, user) for synthetic inputs, including whitespace.
@pytest.mark.skipif(not os.environ.get("TABVERSE_PROMPT_DIR"), reason="requires the pinned TABVERSE checkout")
@pytest.mark.parametrize(
    "mode,expected",
    [
        ("image", "ef01551372802755276c2ec6ea6b04171f5ea44d1aad69922ff19c9c7a832fc4"),
        ("vlm_text", "04f22a31ea2c1967d549f5835ca39814ef0584736c21fb095ae95fd7b75fb165"),
        ("llm_text", "0910ecff4a0505ee9b8ca71b104d79ecf62ec4b8fe011db1a83f0a09f68975ea"),
        ("sr", "61da7f15853f615af72fe3c729145a4ad81b939603220d5e25a9c75488b4a801"),
    ],
)
def test_pinned_request_inventory(mode, expected):
    subtasks = (
        "table_partition",
        "table_first_cell",
        "table_last_cell",
        "size_detection",
        "number_of_rows",
        "number_of_columns",
        "cell_lookup",
        "reverse_lookup",
        "column_retrieval",
        "row_retrieval",
    )
    formats = ("html", "latex", "markdown")
    doc = {"query": "Q{x}?", "cell_value": "C{y}", "reverse_lookup_indices": "1|2", "row_idx": 3, "column_idx": 0}
    doc.update({f"{fmt}_code": f" {fmt}{{x}}\n" for fmt in formats})
    messages = []
    for fmt in formats:
        if mode == "sr":
            messages.extend(prompts.build_prompt(doc, "sr", "image", fmt, target_format=target) for target in formats)
        else:
            for dataset in ("sqa", "tabfact"):
                messages.append(prompts.build_prompt(dict(doc, dataset=dataset), "qa", mode, fmt))
            messages.extend(prompts.build_prompt(doc, "suc", mode, fmt, subtask=key) for key in subtasks)
    assert hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest() == expected
