"""Exercise response delivery without an API server or an accelerator."""

import asyncio
from collections import Counter

import pytest

from lmms_eval.api.instance import Instance, TokenCounts, is_failed_request
from lmms_eval.models.chat import async_openai


def _requests(n):
    return [Instance("generate_until", (f"prompt {i}",), idx=0, metadata={"task": "sample", "doc_id": i, "repeats": 1}) for i in range(n)]


@pytest.fixture
def model(monkeypatch):
    model = async_openai.AsyncOpenAIChat.__new__(async_openai.AsyncOpenAIChat)
    model._rank = 0
    model.num_cpus = 2
    model.prefix_aware_queue = False
    model.adaptive_concurrency = False
    model.max_retries = 2
    model.retry_backoff_s = 0
    model.mcp_client = None
    monkeypatch.setattr(async_openai, "is_budget_exceeded", lambda: False)
    return model


def test_callback_receives_original_requests_before_generation_finishes(model, monkeypatch):
    requests = _requests(2)
    released = asyncio.Event()
    seen = []
    model.prefix_aware_queue = True
    model.prefix_hash_chars = 32
    monkeypatch.setattr(async_openai, "make_prefix_hash", lambda text, length: -int(text[-1]))

    async def forward(request, index):
        if index == 0:
            await asyncio.wait_for(released.wait(), timeout=2)
        return f"answer {index}", index, TokenCounts(output_tokens=index + 1)

    def ready(request, text):
        seen.append((request, text))
        released.set()

    model.maybe_forward_with_tool = forward
    results = model.generate_until_with_callback(requests, ready)
    assert seen == [(requests[1], "answer 1"), (requests[0], "answer 0")]
    assert seen[0][0] is requests[1]
    assert [item.text for item in results] == ["answer 0", "answer 1"]
    assert [item.token_counts.output_tokens for item in results] == [1, 2]

    # Subsequent plain generation must never notify the previous caller.
    assert model.generate_until(requests) == results
    assert len(seen) == 2


def test_callback_excludes_failures_and_budget_skips_and_delivers_retry_once(model, monkeypatch):
    calls = Counter()
    seen = []

    async def forward(request, index):
        calls[index] += 1
        if index == 1 or calls[index] == 1:
            raise RuntimeError("temporarily unavailable")
        return "ok", index, TokenCounts()

    model.num_cpus = 1
    model.maybe_forward_with_tool = forward
    requests = _requests(3)
    results = model.generate_until_with_callback(requests, lambda req, text: seen.append((req, text)))
    assert is_failed_request(results[1].text)
    assert results[2].text == "ok"
    assert seen == [(requests[0], "ok")]
    monkeypatch.setattr(async_openai, "is_budget_exceeded", lambda: True)
    results = model.generate_until_with_callback(requests, lambda req, text: pytest.fail("unexpected callback"))
    assert all(item.text == "[LMMS_EVAL_BUDGET_EXCEEDED]" for item in results)
    assert calls == {0: 2, 1: 2, 2: 2}


def test_callback_failure_cancels_in_flight_work_without_retry(model):
    calls = []
    cancelled = asyncio.Event()

    async def forward(request, index):
        calls.append(index)
        if index == 1:
            try:
                await asyncio.wait_for(asyncio.Event().wait(), timeout=2)
            finally:
                cancelled.set()
        return "ok", index, TokenCounts()

    def fail(request, text):
        raise ValueError("callback failed")

    model.maybe_forward_with_tool = forward
    with pytest.raises(ValueError, match="callback failed"):
        model.generate_until_with_callback(_requests(3), fail)
    assert calls == [0, 1]
    assert cancelled.is_set()
