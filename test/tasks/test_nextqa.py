import importlib.util
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, call

import nltk
import pytest

UTILS_PATH = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "nextqa" / "utils.py"
OE_DOC = {"answer": "dog", "type": "TN", "additional_ref_answer": ""}


def _load_nextqa():
    spec = importlib.util.spec_from_file_location("nextqa_utils", UTILS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def nltk_download(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    download = Mock(return_value=True)
    monkeypatch.setattr(nltk, "download", download)
    return download


@pytest.fixture
def nextqa_without_pywsd(monkeypatch):
    monkeypatch.setitem(sys.modules, "pywsd", None)
    monkeypatch.setitem(sys.modules, "pywsd.utils", None)
    return _load_nextqa()


def test_nextqa_requests_current_and_legacy_nltk_resources(nltk_download):
    _load_nextqa()

    resources = ["averaged_perceptron_tagger", "averaged_perceptron_tagger_eng", "wordnet", "punkt", "punkt_tab"]
    assert nltk_download.call_count == len(resources)
    nltk_download.assert_has_calls([call(resource, quiet=True) for resource in resources], any_order=True)


def test_nextqa_oe_explains_missing_pywsd(nextqa_without_pywsd):
    with pytest.raises(ImportError, match=r"open-ended scoring requires pywsd.*pip install pywsd.*lmms-eval\[metrics\]"):
        nextqa_without_pywsd.nextqa_process_results(OE_DOC, ["dog"])


def test_nextqa_mc_scores_without_pywsd(nextqa_without_pywsd):
    doc = {"answer": 1, "a0": "cat", "a1": "dog", "a2": "bird", "a3": "rabbit", "a4": "horse"}

    assert nextqa_without_pywsd.nextqa_mc_process_results(doc, ["Final answer: B"]) == {"exact_match": True}


@pytest.fixture(scope="module")
def cached_oe_resources():
    wn = pytest.importorskip("wn")
    pytest.importorskip("pywsd.utils")
    if not wn.config.database_path.is_file():
        pytest.skip("pywsd's Open English WordNet database is not cached")
    # Checking the lexicon opens a connection. Keep it out of the scoring process.
    probe = subprocess.run(
        [sys.executable, "-c", "import wn; print(bool(wn.lexicons(lexicon='oewn:2024')))"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    if probe.stdout.strip() != "True":
        pytest.skip("pywsd's Open English WordNet lexicon is not cached")
    try:
        nltk.word_tokenize("dog")
        nltk.pos_tag(["dog"])
        nltk.corpus.wordnet.ensure_loaded()
    except LookupError as exc:
        pytest.skip(f"NExT-QA NLTK data is not cached: {exc}")


def test_nextqa_oe_gold_reply_scores_one_with_cached_resources(cached_oe_resources):
    nextqa = _load_nextqa()
    assert nextqa.nextqa_process_results(OE_DOC, ["dog"]) == {"WUPS": {"0": 1.0, "0.9": 1.0, "qtype": "TN"}}


def test_nextqa_oe_parallel_scores_match_serial(cached_oe_resources):
    serial_utils = _load_nextqa()
    parallel_utils = _load_nextqa()  # YAML loading can execute utils.py separately for each split.
    rows = [
        ("from the drivers cabin", "from the drivers cabin", "CH"),
        ("in case food fall", "so food does not drop", "CW"),
        ("jumps out", "leaps out", "CH"),
        ("pulled it out", "pulled it out", "CH"),
    ]

    def score(utils, row):
        answer, reply, qtype = row
        return utils.nextqa_process_results({**OE_DOC, "answer": answer, "type": qtype}, [reply])

    serial = [score(serial_utils, row) for row in rows]
    start = Barrier(4, timeout=20)

    def score_in_worker(row):
        start.wait()
        return score(parallel_utils, row)

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(score_in_worker, rows)) == serial


def test_nextqa_warns_when_nltk_download_fails(nltk_download):
    from loguru import logger

    nltk_download.return_value = False
    messages = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        _load_nextqa()
    finally:
        logger.remove(sink)

    assert any("Could not download NLTK data" in str(m) and "punkt_tab" in str(m) for m in messages)
