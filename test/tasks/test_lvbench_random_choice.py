"""lvbench_random_choice shuffles the inline "(A) ..." options and keeps the gold letter on the same text.

LVBench has no `options` column, so the docs below copy the shape of real rows. No data or video is loaded.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import datasets

from lmms_eval.tasks.lvbench.utils import lvbench_doc_to_text

UTILS = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "lvbench" / "random_choice" / "utils.py"


def _load():
    spec = importlib.util.spec_from_file_location("lvbench_random_choice_utils", UTILS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.lvbench_process_docs_random_choice


def _docs(n=40):
    texts = ["red", "blue", "green", "yellow"]
    rows = []
    for i in range(n):
        question = f"What colour is object {i}?" + "".join(f"\n({chr(65 + j)}) {t}" for j, t in enumerate(texts))
        rows.append({"uid": i, "video_path": "x.mp4", "question": question, "answer": "ABCD"[i % 4]})
    return datasets.Dataset.from_list(rows)


def _parse(question):
    stem, *options = question.split("\n(")
    return stem, {o[0]: o[3:] for o in options}


def test_options_are_shuffled_and_gold_text_is_kept():
    before, after = _docs(), _load()(_docs())
    changed = 0
    for old, new in zip(before, after):
        old_stem, old_opts = _parse(old["question"])
        new_stem, new_opts = _parse(new["question"])
        assert new_stem == old_stem
        assert sorted(new_opts) == sorted(old_opts) == ["A", "B", "C", "D"]
        assert sorted(new_opts.values()) == sorted(old_opts.values())
        assert new_opts[new["answer"]] == old_opts[old["answer"]]
        changed += new["question"] != old["question"]
    assert changed > len(before) // 2


def test_shuffled_question_still_renders_in_the_prompt():
    doc = _load()(_docs(4))[0]
    assert lvbench_doc_to_text(doc).startswith(doc["question"])


def test_row_without_inline_options_is_left_unchanged():
    row = {"uid": 1, "video_path": "x.mp4", "question": "Free text only", "answer": "A"}
    assert _load()(datasets.Dataset.from_list([row]))[0] == row


def test_shuffle_does_not_depend_on_python_hash_seed():
    code = (
        "import importlib.util, json, sys, datasets; "
        "spec = importlib.util.spec_from_file_location('u', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
        "rows = [{'uid': i, 'question': 'Q?\\n(A) a\\n(B) b\\n(C) c\\n(D) d', 'answer': 'A'} for i in range(20)]; "
        "print(json.dumps(list(m.lvbench_process_docs_random_choice(datasets.Dataset.from_list(rows))['question'])))"
    )
    root = str(UTILS.parents[4])
    outputs = {subprocess.run([sys.executable, "-c", code, str(UTILS)], env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": root}, capture_output=True, text=True, check=True).stdout for seed in ("1", "2")}
    assert len(outputs) == 1
