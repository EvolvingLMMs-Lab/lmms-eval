from threading import Lock

import nltk

_PUNKT_DOWNLOAD_LOCK = Lock()


def ensure_punkt_data() -> None:
    """Download the English Punkt data used by the installed NLTK version."""
    if hasattr(nltk.tokenize, "PunktTokenizer"):
        package = "punkt_tab"
        resource = "tokenizers/punkt_tab/english/"
    else:
        package = "punkt"
        resource = "tokenizers/punkt/english.pickle"

    with _PUNKT_DOWNLOAD_LOCK:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True, raise_on_error=True)
