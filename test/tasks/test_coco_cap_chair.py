from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock, call
from zipfile import ZipFile

import nltk
import pytest

from lmms_eval.tasks._task_utils import nltk_utils
from lmms_eval.tasks.coco_cap_chair import utils


@pytest.fixture
def download(monkeypatch, tmp_path):
    monkeypatch.setattr(nltk_utils, "_CHAIR_READY", False)
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path)])
    monkeypatch.setattr(nltk, "download", Mock(return_value=True))
    # Keep scoring independent of the machine's installed corpora.
    monkeypatch.setattr(nltk.corpus, "wordnet", Mock())
    monkeypatch.setattr(utils, "wordnet", nltk.corpus.wordnet)

    def tokenize(text):
        nltk.corpus.wordnet.ensure_loaded.assert_called_once()
        return text.rstrip(".").split()

    monkeypatch.setattr(nltk, "word_tokenize", tokenize)
    monkeypatch.setattr(nltk, "pos_tag", lambda words: [(word, "NN") for word in words])
    monkeypatch.setattr(utils.WordNetLemmatizer, "lemmatize", lambda self, word, pos: word)
    return nltk.download


def test_parallel_captions_download_once(download):
    start = Barrier(2, timeout=5)
    loading, release = Event(), Event()

    def load():
        loading.set()
        assert release.wait(5)

    def score():
        start.wait()
        return utils.caption_to_words("A person.")[1]

    nltk.corpus.wordnet.ensure_loaded.side_effect = load
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(score) for _ in range(2)]
        assert loading.wait(5)
        assert not any(f.done() for f in futures)
        release.set()
        assert [f.result() for f in futures] == [["person"], ["person"]]
    assert download.call_args_list == [call(package, quiet=True, raise_on_error=True) for package in ("punkt_tab", "averaged_perceptron_tagger_eng", "wordnet")]
    nltk.corpus.wordnet.ensure_loaded.assert_called_once()


def test_warm_caption_uses_local_data(download, tmp_path):
    (tmp_path / "tokenizers/punkt_tab/english").mkdir(parents=True)
    (tmp_path / "taggers/averaged_perceptron_tagger_eng").mkdir(parents=True)
    # WordNet can be installed as a zip without an extracted directory.
    (tmp_path / "corpora").mkdir()
    with ZipFile(tmp_path / "corpora/wordnet.zip", "w") as archive:
        archive.writestr("wordnet/index.noun", "")
    doc = {"question_id": 0, "gt_object": ["person", "tennis racket", "sports ball"]}
    row = utils.coco_cap_chair_process_result(doc, ["A person holding a tennis racket."])["coco_cap_chair_i"]
    assert row["pred"] == ["person", "tennis racket"]
    assert utils.coco_cap_chair_aggregate_results_chair_i([row]) == 0.0
    download.assert_not_called()


@pytest.mark.parametrize("failure", [False, ValueError("proxy refused"), OSError("read-only directory")])
def test_failed_wordnet_download_can_retry(download, tmp_path, failure):
    (tmp_path / "tokenizers/punkt_tab/english").mkdir(parents=True)
    (tmp_path / "taggers/averaged_perceptron_tagger_eng").mkdir(parents=True)
    download.side_effect = [failure]
    with pytest.raises(LookupError, match="python -m nltk.downloader wordnet"):
        utils.caption_to_words("A person.")
    (tmp_path / "corpora/wordnet").mkdir(parents=True)
    assert utils.caption_to_words("A person.")[1] == ["person"]
    download.assert_called_once()
