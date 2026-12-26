import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from openai.types.chat import ChatCompletion

from lmms_eval.llm_judge.protocol import Request, ServerConfig
from lmms_eval.llm_judge.providers.async_openai import AsyncOpenAIProvider
from lmms_eval.llm_judge.providers.openai import OpenAIProvider
from lmms_eval.models.chat.openai import OpenAICompatible as OpenAIChat
from lmms_eval.models.model_utils.usage_metrics import (
    is_budget_exceeded,
    reset_usage_metrics,
    set_budget,
    summarize_usage_metrics,
)

USAGE = {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60, "completion_tokens_details": {"reasoning_tokens": 32}}


def _payload(usage):
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "o3-mini",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": usage,
    }


class TestOpenAIReasoningTokens(unittest.TestCase):
    def setUp(self):
        reset_usage_metrics()
        self.addCleanup(reset_usage_metrics)
        env = patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
        env.start()
        self.addCleanup(env.stop)
        self.config = ServerConfig(model_name="o3-mini", num_retries=1)
        self.request = Request(messages=[{"role": "user", "content": "hi"}])

    def _sync(self, use_client, usage):
        provider = OpenAIProvider(self.config)
        provider.use_client = use_client
        provider.client = MagicMock()
        provider.client.chat.completions.create.return_value = ChatCompletion.model_validate(_payload(usage))
        provider._make_request = MagicMock(return_value=_payload(usage))
        provider.evaluate(self.request)

    def _async(self, use_client, usage):
        provider = AsyncOpenAIProvider(self.config)
        provider.use_async_client = use_client
        provider.async_client = MagicMock()
        provider.async_client.chat.completions.create = AsyncMock(return_value=ChatCompletion.model_validate(_payload(usage)))
        provider._make_async_request = AsyncMock(return_value=_payload(usage))
        asyncio.run(provider.evaluate_async(self.request))

    def _chat_model(self, _, usage):
        model = OpenAIChat(model_version="o3-mini", api_key="test", num_concurrent=1, max_retries=1, adaptive_concurrency=False)
        model.client = MagicMock()
        model.client.chat.completions.create.return_value = ChatCompletion.model_validate(_payload(usage))
        model.task_dict = {"t": {"test": {0: {}}}}

        def doc_to_messages(doc):
            return [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]

        args = ("", doc_to_messages, {}, 0, "t", "test")
        model.generate_until([SimpleNamespace(args=args)])

    def _check(self, usage, output, reasoning):
        producers = ((self._sync, "judge"), (self._async, "judge"), (self._chat_model, "model"))
        for call, source in producers:
            for use_client in (True, False) if source == "judge" else (True,):
                with self.subTest(call=call.__name__, use_client=use_client):
                    reset_usage_metrics()
                    # One token above what the API billed, so double counting would trip it.
                    set_budget(usage["total_tokens"] + 1)
                    call(use_client, usage)
                    logged = summarize_usage_metrics()["by_source"][source]
                    self.assertEqual((logged["output_tokens"], logged["reasoning_tokens"]), (output, reasoning))
                    self.assertEqual(logged["total_tokens"], usage["total_tokens"])
                    self.assertFalse(is_budget_exceeded())

    def test_reasoning_tokens_are_counted_once(self):
        self._check(USAGE, 18, 32)

    def test_reasoning_tokens_reported_apart_are_not_subtracted(self):
        self._check({**USAGE, "total_tokens": 92}, 50, 32)

    def test_missing_details_log_zero(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        self._check(usage, 5, 0)
        self._check({**usage, "completion_tokens_details": None}, 5, 0)


if __name__ == "__main__":
    unittest.main()
