"""The Azure judge providers must send reasoning-model parameters, like the OpenAI ones."""

import asyncio
from types import SimpleNamespace

import pytest

from lmms_eval.llm_judge.protocol import Request, ServerConfig
from lmms_eval.llm_judge.providers.async_azure_openai import AsyncAzureOpenAIProvider
from lmms_eval.llm_judge.providers.azure_openai import AzureOpenAIProvider

CASES = [
    ("gpt-5-mini", {"max_completion_tokens": 64}),
    ("o3-mini", {"max_completion_tokens": 64}),
    ("gpt-4o", {"max_tokens": 64, "temperature": 0.0}),
]


def _fake_client(sent, is_async):
    reply = SimpleNamespace(model="judge", usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content="yes"))])

    def create(**payload):
        sent.update(payload)
        return reply

    async def create_async(**payload):
        return create(**payload)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_async if is_async else create)))


def _sampling_kwargs(payload):
    return {key: payload[key] for key in ("max_tokens", "max_completion_tokens", "temperature") if key in payload}


@pytest.fixture(autouse=True)
def azure_credentials(monkeypatch):
    monkeypatch.setenv("AZURE_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_ENDPOINT", "https://example.openai.azure.com")
    # The sync provider inherits OpenAIProvider.__init__, which builds an OpenAI client too.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


@pytest.mark.parametrize("model_name, expected", CASES)
def test_azure_judge_sampling_kwargs(model_name, expected):
    sent = {}
    provider = AzureOpenAIProvider(ServerConfig(model_name=model_name, max_tokens=64, temperature=0.0))
    provider.client, provider.use_client = _fake_client(sent, is_async=False), True

    provider.evaluate(Request(messages=[{"role": "user", "content": "hi"}]))

    assert _sampling_kwargs(sent) == expected


@pytest.mark.parametrize("model_name, expected", CASES)
def test_async_azure_judge_sampling_kwargs(model_name, expected):
    sent = {}
    provider = AsyncAzureOpenAIProvider(ServerConfig(model_name=model_name, max_tokens=64, temperature=0.0))
    provider.async_client, provider.use_async_client = _fake_client(sent, is_async=True), True

    asyncio.run(provider.evaluate_async(Request(messages=[{"role": "user", "content": "hi"}])))

    assert _sampling_kwargs(sent) == expected
