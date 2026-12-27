from types import SimpleNamespace

import pytest

from lmms_eval.models.simple import claude as claude_mod


class _FakeMessagesAPI:
    def __init__(self, calls):
        self._calls = calls

    def create(self, **kwargs):
        self._calls.append(kwargs)
        if "temperature" in kwargs and "top_p" in kwargs:
            raise ValueError("temperature and top_p cannot both be specified for this model")
        return SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            usage=SimpleNamespace(input_tokens=10, output_tokens=2),
        )


def _make_model():
    model = claude_mod.Claude.__new__(claude_mod.Claude)
    model.model_version = "claude-sonnet-4-6"
    model.image_token = "<image>"
    model.system_prompt = ""
    model.modality = "image"
    model.max_frames_num = 10
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy": {"test": {0: {}}}}
    return model


def _make_request(gen_kwargs):
    return SimpleNamespace(
        args=(
            "What is 2+2?",
            dict(gen_kwargs),
            lambda doc: [],
            0,
            "dummy",
            "test",
        )
    )


@pytest.mark.parametrize(
    ("gen_kwargs", "expected_present", "expected_absent"),
    [
        ({}, {"temperature": 0}, "top_p"),
        ({"temperature": 0.7}, {"temperature": 0.7}, "top_p"),
        ({"top_p": 0.9}, {"top_p": 0.9}, "temperature"),
        ({"temperature": None, "top_p": 0.9}, {"top_p": 0.9}, "temperature"),
        ({"temperature": 0, "top_p": 1.0}, {"temperature": 0}, "top_p"),
    ],
)
def test_claude_never_sends_both_temperature_and_top_p(monkeypatch, gen_kwargs, expected_present, expected_absent):
    calls = []
    fake_anthropic = SimpleNamespace(Anthropic=lambda: SimpleNamespace(messages=_FakeMessagesAPI(calls)))
    monkeypatch.setattr(claude_mod, "anthropic", fake_anthropic, raising=False)
    monkeypatch.setattr(claude_mod, "NUM_SECONDS_TO_SLEEP", 0)
    monkeypatch.setattr(claude_mod, "is_budget_exceeded", lambda: False)
    monkeypatch.setattr(claude_mod, "log_usage", lambda **kwargs: None)

    model = _make_model()
    results = model.generate_until([_make_request(gen_kwargs)])

    assert len(results) == 1
    assert results[0].text == "ok"
    assert len(calls) == 1
    for key, value in expected_present.items():
        assert calls[0][key] == value
    assert expected_absent not in calls[0]
