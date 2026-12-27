import pytest

from lmms_eval.api.stopping import truncate_at_stop


@pytest.mark.parametrize(
    ("text", "until", "expected"),
    [
        ("endENDtail", ["tail", "END"], "end"),
        ("  A\n", [None, ""], "  A\n"),
        ("<analysis>END</analysis>\n\nA\n\nB", ["END", "\n\n"], "<analysis>END</analysis>\n\nA"),
        ("END</think>AENDtail", "END", "END</think>A"),
        ("AENDtail<think>END</think>", "END", "A"),
        ("<think>END</think><thinking>END</thinking>AENDtail", "END", "<think>END</think><thinking>END</thinking>A"),
    ],
)
def test_stopping_is_idempotent(text, until, expected):
    assert truncate_at_stop(text, until) == expected
    assert truncate_at_stop(expected, until) == expected


def test_default_delimiter_is_not_an_explicit_stop():
    from copy import deepcopy

    from lmms_eval.api.task import TaskConfig
    from lmms_eval.caching.response_cache import canonicalize_gen_kwargs

    config = TaskConfig(output_type="generate_until", fewshot_delimiter="END", generation_kwargs={})
    implicit = deepcopy(config.generation_kwargs)
    explicit = {**implicit, "until": ["END"]}
    assert implicit == explicit
    assert canonicalize_gen_kwargs(implicit) != canonicalize_gen_kwargs(explicit)
    assert truncate_at_stop("AENDtail", implicit["until"]) == "AENDtail"
    assert truncate_at_stop("AENDtail", explicit["until"]) == "A"
