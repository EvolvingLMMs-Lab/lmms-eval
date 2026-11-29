"""Per-answer scores for TABVERSE question answering and structural probes."""

import re

_NUMBER = re.compile(r"[+−-]?\d[\d,]*(?:\.\d+)?%?")
_FAILED = {"extraction_failed", "connection_failed"}


def _answer_text(value):
    # The released evaluator keeps everything after the first closing tag.
    return re.split("</think>", str(value or ""), maxsplit=1, flags=re.IGNORECASE)[-1].strip()


def _words(text):
    return " ".join(text.lower().split())


def _qa_text(value):
    return _words(_answer_text(value))


def _qa_failure(answer):
    return not answer or answer.startswith("error") or answer in _FAILED


def _leading_answer(answer, label):
    if not answer.startswith(label):
        return False
    suffix = answer[len(label) :]
    return not suffix or not suffix[0].isalnum()


def _contains_span(answer, label):
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(label) + r"(?![a-z0-9])", answer))


def _qa_relaxed(answer, label):
    answer = _qa_text(answer)
    label = _qa_text(label)
    if _qa_failure(answer) or not label:
        return False
    if _leading_answer(answer, label):
        return True
    if label in {"yes", "no"}:
        other = "no" if label == "yes" else "yes"
        return _contains_span(answer, label) and not _contains_span(answer, other)
    # Span extraction applies the release's answer cleanup again. This matters
    # when a model emits more than one reasoning terminator.
    answer, label = _qa_text(answer), _qa_text(label)
    if not answer or not label:
        return False
    if _NUMBER.fullmatch(label):
        return any(num.replace(",", "") == label.replace(",", "") for num in _NUMBER.findall(answer))
    return _contains_span(answer, label)


def score_qa(doc, prediction: str) -> dict:
    """Return EM and span-based relaxed accuracy for one QA request."""
    labels = doc["label"]
    labels = labels if isinstance(labels, list) else [labels]
    gold = [_qa_text(label) for label in labels if label is not None]
    answer = _qa_text(prediction)
    if doc["question_category"] == "Multi-Item Lookup":
        # Split the raw response first. Newlines delimit answers in this category.
        items = [_qa_text(item) for item in re.split(r"[,;\n]", prediction)]
        exact = sorted(filter(None, items)) == sorted(gold)
        nonempty = [label for label in gold if label]
        relaxed = not _qa_failure(answer) and bool(nonempty) and all(_qa_relaxed(answer, label) for label in nonempty)
    else:
        exact = not _qa_failure(answer) and any(_leading_answer(answer, label) for label in gold)
        relaxed = any(_qa_relaxed(prediction, label) for label in labels)
    return {"exact_match": int(exact), "relaxed_accuracy": int(relaxed)}


def _suc_text(text):
    return "|".join(_words(part) for part in str(text).split("|"))


def _suc_answer(prediction):
    response = re.sub("^answer:", "", _answer_text(prediction), flags=re.IGNORECASE)
    return _suc_text(response.replace('"', "").replace("\\", ""))


def _coordinate_recall(answer, fields):
    matches = []
    for role, value in zip(("row", "col(?:umn)?"), fields, strict=False):
        matches.append(re.search(r"\b" + role + r"\b[^0-9+−-]*" + re.escape(value) + r"\b", answer))
    if any(matches):
        return sum(match is not None for match in matches) / 2
    coordinates = _NUMBER.findall(answer)
    if len(coordinates) < 2:
        return 0.0
    return sum(gold == found for gold, found in zip(fields, coordinates, strict=False)) / 2


def _suc_contains(answer, field):
    if _NUMBER.fullmatch(field):
        return bool(re.search(r"(?<![\d,.+−-])" + re.escape(field) + r"(?![\d,.+−%-])", answer))
    return field in answer


def score_suc(doc, prediction: str, subtask: str) -> dict:
    """Compare a structural answer with its named column in the SUC split."""
    gold = _suc_text(doc[subtask])
    answer = _suc_answer(prediction)
    fields = list(filter(None, gold.split("|")))
    predicted = list(filter(None, answer.split("|")))
    failed = answer.startswith("error:") or answer in _FAILED
    exact = int(not failed and answer == gold)
    positional = relaxed = 0.0
    if fields and not failed:
        positional = sum(a == b for a, b in zip(fields, predicted, strict=False)) / len(fields)
        # Relaxed matching prepares the response separately at each extraction
        # step, including field containment within a multi-field answer.
        relaxed_answer = _suc_answer(answer)
        if subtask == "cell_lookup" and len(fields) == 2:
            relaxed = _coordinate_recall(relaxed_answer, fields)
        else:
            field_text = _suc_answer(relaxed_answer)
            relaxed = sum(_suc_contains(field_text, field) for field in fields) / len(fields)
    return {"exact_match": exact, "field_accuracy": positional, "relaxed_accuracy": relaxed}
