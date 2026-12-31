import pytest

from lmms_eval.llm_judge.protocol import Request, ServerConfig
from lmms_eval.llm_judge.providers.bedrock import BedrockProvider


class FakeBedrockClient:
    def __init__(self, content_blocks, usage=None):
        self._content_blocks = content_blocks
        self._usage = usage if usage is not None else {"inputTokens": 10, "outputTokens": 5}
        self.last_kwargs = None

    def converse(self, **kwargs):
        self.last_kwargs = kwargs
        return {
            "output": {"message": {"role": "assistant", "content": self._content_blocks}},
            "usage": self._usage,
        }


def _make_provider(content_blocks, system_prompt=None):
    config = ServerConfig(
        model_name="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
        num_retries=1,
        system_prompt=system_prompt,
    )
    provider = BedrockProvider(config=config)
    provider._client = FakeBedrockClient(content_blocks)
    return provider


def test_evaluate_extracts_single_text_block():
    provider = _make_provider([{"text": "  1  "}])
    resp = provider.evaluate(Request(messages=[{"role": "user", "content": "grade this"}]))
    assert resp.content == "1"
    assert resp.usage == {"prompt_tokens": 10, "completion_tokens": 5}


def test_evaluate_skips_leading_reasoning_content_block():
    provider = _make_provider(
        [
            {"reasoningContent": {"reasoningText": {"text": "Let me think..."}}},
            {"text": " 1\n"},
        ]
    )
    resp = provider.evaluate(Request(messages=[{"role": "user", "content": "grade this"}]))
    assert resp.content == "1"


def test_evaluate_joins_multiple_text_blocks():
    provider = _make_provider(
        [
            {"reasoningContent": {"reasoningText": {"text": "step 1"}}},
            {"text": "Score: "},
            {"text": "1"},
        ]
    )
    resp = provider.evaluate(Request(messages=[{"role": "user", "content": "grade this"}]))
    assert resp.content == "Score: 1"


def test_evaluate_raises_when_no_text_blocks():
    provider = _make_provider([{"reasoningContent": {"reasoningText": {"text": "only reasoning"}}}])
    with pytest.raises(ValueError, match="no text content"):
        provider.evaluate(Request(messages=[{"role": "user", "content": "grade this"}]))


def test_evaluate_extracts_system_prompt_from_config():
    provider = _make_provider([{"text": "1"}], system_prompt="You are a strict judge.")
    resp = provider.evaluate(Request(messages=[{"role": "user", "content": "grade this"}]))
    assert resp.content == "1"
    assert provider._client.last_kwargs["system"] == [{"text": "You are a strict judge."}]
    assert provider._client.last_kwargs["messages"] == [{"role": "user", "content": [{"text": "grade this"}]}]


def test_evaluate_extracts_system_messages_from_request():
    provider = _make_provider([{"text": "1"}])
    resp = provider.evaluate(
        Request(
            messages=[
                {"role": "system", "content": "sys 1"},
                {"role": "system", "content": [{"type": "text", "text": "sys 2"}]},
                {"role": "user", "content": "grade this"},
            ]
        )
    )
    assert resp.content == "1"
    assert provider._client.last_kwargs["system"] == [{"text": "sys 1"}, {"text": "sys 2"}]
    assert provider._client.last_kwargs["messages"] == [{"role": "user", "content": [{"text": "grade this"}]}]


def test_evaluate_omits_system_when_no_system_messages():
    provider = _make_provider([{"text": "1"}])
    provider.evaluate(Request(messages=[{"role": "user", "content": "grade this"}]))
    assert "system" not in provider._client.last_kwargs
