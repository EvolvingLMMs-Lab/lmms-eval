"""VCR-Wiki scoring loads its spaCy tokenizer itself, only for the language of the task."""

import pytest

pytest.importorskip("spacy")

from lmms_eval.tasks.vcr_wiki import utils

EN_DOC = {"question_id": 0, "caption": "A caption.", "crossed_text": ["the largest city in the", "was first settled by"]}
ZH_DOC = {"question_id": 0, "caption": "标题", "crossed_text": ["第一次世界大战"]}


@pytest.fixture
def loaded(monkeypatch):
    """Blank tokenizers in place of the downloaded models; records which models get loaded."""
    names = []

    def load(name):
        names.append(name)
        return utils.spacy.blank(name[:2])

    monkeypatch.setattr(utils.spacy, "load", load)
    monkeypatch.setattr(utils.spacy.util, "is_package", lambda name: True)
    utils.load_tokenizer.cache_clear()
    yield names
    utils.load_tokenizer.cache_clear()


def _scores(output, metric):
    return [blank["score"] for blank in output[metric]]


@pytest.mark.parametrize(
    "reply, exact_match",
    [
        ("the largest city in the / was first settled by", [1.0, 1.0]),
        ("The covered text is: was first settled by", [0.0, 1.0]),
        ("unreadable", [0, 0]),
        ("I cannot read the covered text.", [0, 0]),
    ],
)
def test_english_replies_are_scored(loaded, reply, exact_match):
    output = utils.vcr_en_process_results(EN_DOC, [reply])
    assert _scores(output, "exact_match") == exact_match
    assert [score == 1 for score in _scores(output, "jaccard")] == [score == 1 for score in exact_match]


def test_chinese_replies_are_scored(loaded):
    assert _scores(utils.vcr_zh_process_results(ZH_DOC, ["第一次世界大战"]), "exact_match") == [1.0]
    assert _scores(utils.vcr_zh_process_results(ZH_DOC, ["不知道"]), "exact_match") == [0]


def test_only_the_needed_model_is_loaded_and_only_once(loaded):
    for _ in range(2):
        utils.vcr_en_process_results(EN_DOC, ["was first settled by"])
    assert loaded == ["en_core_web_sm"]


def test_missing_model_is_downloaded(loaded, monkeypatch):
    downloads = []
    monkeypatch.setattr(utils.spacy.util, "is_package", lambda name: False)
    monkeypatch.setattr(utils, "download", downloads.append)
    utils.vcr_zh_process_results(ZH_DOC, ["第一次世界大战"])
    assert downloads == ["zh_core_web_sm"]
