from threading import Lock

import nltk

_PUNKT_DOWNLOAD_LOCK = Lock()
_CHAIR_LOCK = Lock()
_CHAIR_READY = False


def _ensure_resource(package: str, resource: str) -> None:
    try:
        nltk.data.find(resource)
    except LookupError:
        try:
            if not nltk.download(package, quiet=True, raise_on_error=True):
                raise ValueError("nltk.download returned False")
        except (OSError, ValueError) as exc:
            raise LookupError(f"NLTK data '{package}' is missing and could not be downloaded ({exc}). Install it with `python -m nltk.downloader {package}`, or point NLTK_DATA at a writable directory that already contains it.") from exc


def ensure_punkt_data() -> None:
    """Download the English Punkt data used by the installed NLTK version."""
    if hasattr(nltk.tokenize, "PunktTokenizer"):
        package = "punkt_tab"
        resource = "tokenizers/punkt_tab/english/"
    else:
        package = "punkt"
        resource = "tokenizers/punkt/english.pickle"

    with _PUNKT_DOWNLOAD_LOCK:
        _ensure_resource(package, resource)


def ensure_chair_data() -> None:
    """Fetch only missing CHAIR resources on first use (https://www.nltk.org/data.html)."""
    global _CHAIR_READY
    with _CHAIR_LOCK:
        if _CHAIR_READY:
            return
        ensure_punkt_data()
        tagger = "averaged_perceptron_tagger_eng" if hasattr(nltk.tag.PerceptronTagger, "load_from_json") else "averaged_perceptron_tagger"
        _ensure_resource(tagger, f"taggers/{tagger}/")
        _ensure_resource("wordnet", "corpora/wordnet/")
        # WordNet's lazy loader mutates itself on first access. Finish before other scoring threads enter.
        nltk.corpus.wordnet.ensure_loaded()
        _CHAIR_READY = True
