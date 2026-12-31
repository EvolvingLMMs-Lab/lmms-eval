"""Apply task-configured stop strings to generated answer text."""

import re

_REASONING_TAG = re.compile(r"<(/?)(think|thinking|analysis|reasoning)>")

StopStrings = str | list[str | None] | None


class DefaultUntil(list):
    """A framework-supplied delimiter, kept list-compatible for existing adapters."""


def truncate_at_stop(text: str, until: StopStrings) -> str:
    """Cut at the first stop in the answer while preserving the reasoning prefix."""
    if not until or isinstance(until, DefaultUntil):
        return text
    stops = [until] if isinstance(until, str) else [stop for stop in until if stop]
    if not stops:
        return text

    start = 0
    tag = _REASONING_TAG.search(text)
    if tag and tag[1]:
        # Some templates prefill the opening reasoning tag in the prompt.
        start = tag.end()
        tag = _REASONING_TAG.search(text, start)
    if start:
        start = len(text) - len(text[start:].lstrip())
    while tag:
        if tag[1]:
            tag = _REASONING_TAG.search(text, tag.end())
            continue
        close = f"</{tag[2]}>"
        close_at = text.find(close, tag.end())
        if close_at == -1:
            break
        end = min((position for stop in stops if (position := text.find(stop, start, tag.start())) != -1), default=-1)
        if end != -1:
            return text[:end]
        start = len(text) - len(text[close_at + len(close) :].lstrip())
        tag = _REASONING_TAG.search(text, start)
    return text[: min((position for stop in stops if (position := text.find(stop, start)) != -1), default=len(text))]
