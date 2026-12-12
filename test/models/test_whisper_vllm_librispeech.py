"""Hermetic unit tests for whisper_vllm LibriSpeech EOT-recovery helpers.

No Whisper checkpoint, no LibriSpeech download, no GPU. `vllm` is stubbed so
the CPU contract suite can import `whisper_vllm.py`.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest


def _install_vllm_stub() -> None:
    class _SamplingParams:
        def __init__(self, **kwargs):
            self.temperature = kwargs.get("temperature", 0)
            self.top_p = kwargs.get("top_p", 0)
            self.max_tokens = kwargs.get("max_tokens", 256)
            self.min_tokens = kwargs.get("min_tokens", 0)

        def clone(self):
            return copy.copy(self)

    vllm = types.ModuleType("vllm")
    vllm.LLM = object
    vllm.SamplingParams = _SamplingParams
    sys.modules["vllm"] = vllm

    if "tqdm" not in sys.modules:
        tqdm_mod = types.ModuleType("tqdm")

        def _tqdm(iterable=None, **_kwargs):
            return iterable if iterable is not None else []

        tqdm_mod.tqdm = _tqdm
        sys.modules["tqdm"] = tqdm_mod

    if "lmms_eval.api.instance" not in sys.modules:
        inst = types.ModuleType("lmms_eval.api.instance")
        inst.Instance = object
        sys.modules["lmms_eval.api.instance"] = inst
    if "lmms_eval.api.model" not in sys.modules:
        model = types.ModuleType("lmms_eval.api.model")

        class lmms:
            def __init__(self):
                self._rank = 0
                self._world_size = 1
                self.task_dict = {}

        model.lmms = lmms
        sys.modules["lmms_eval.api.model"] = model
    if "lmms_eval.api.registry" not in sys.modules:
        registry = types.ModuleType("lmms_eval.api.registry")
        registry.register_model = lambda _name: lambda cls: cls
        sys.modules["lmms_eval.api.registry"] = registry


def _load_whisper_vllm():
    _install_vllm_stub()
    path = pathlib.Path(__file__).resolve().parents[2] / "lmms_eval/models/simple/whisper_vllm.py"
    spec = importlib.util.spec_from_file_location("whisper_vllm_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


w = _load_whisper_vllm()


@pytest.mark.parametrize(
    "task, expected",
    [
        ("librispeech", True),
        ("librispeech_dev_clean", True),
        ("librispeech_dev_other", True),
        ("librispeech_test_clean", True),
        ("librispeech_test_other", True),
        ("  librispeech_test_clean  ", True),
        ("openslr_librispeech", False),
        ("open_asr_librispeech_test", False),
        ("open_asr_librispeech_dev", False),
        ("fleurs", False),
        ("fleurs_en_us", False),
        ("common_voice", False),
        ("", False),
    ],
)
def test_is_librispeech_task_soft_gate(task, expected):
    assert w._is_librispeech_task(task) is expected


@pytest.mark.parametrize(
    "head, tail, expected",
    [
        ("the cat sat", "sat on the mat", "the cat sat on the mat"),
        ("hello world", "foo bar", "hello world foo bar"),
        ("one two three", "two three four", "one two three four"),
        ("", "tail only", "tail only"),
        ("head only", "", "head only"),
        ("repeat repeat", "repeat repeat more", "repeat repeat more"),
    ],
)
def test_seam_dedup(head, tail, expected):
    assert w._seam_dedup(head, tail) == expected


def test_keep_tail_empty_rejected():
    assert w._keep_tail("", 10.0) is False
    assert w._keep_tail("   ", 10.0) is False


def test_keep_tail_short_clip_keeps_sparse_text():
    # Density gate only applies at >= _MIN_DENSITY_TAIL_S (4 s).
    assert w._keep_tail("one", 3.0) is True


def test_keep_tail_long_sparse_rejected():
    assert w._keep_tail("one", 10.0) is False


def test_keep_tail_long_dense_kept():
    text = "one two three four five six"
    assert w._keep_tail(text, 10.0) is True


def test_too_short_below_min_duration_only_empty():
    assert w._too_short("", 1.0) is True
    assert w._too_short("hello world", 1.0) is False


def test_too_short_empty_always():
    assert w._too_short("", 10.0) is True


def test_too_short_below_expected_rate():
    # floor = 0.5 * duration * 2.0 w/s = duration words. 9 words in 10 s is short.
    assert w._too_short(" ".join(["w"] * 9), 10.0) is True
    assert w._too_short(" ".join(["w"] * 10), 10.0) is False


def test_keep_retry_requires_longer_and_dense():
    old = "short hyp"
    longer = "this recovered transcript has many more words than before"
    assert w._keep_retry(old, old, 10.0) is False
    assert w._keep_retry(old, longer, 10.0) is True
    # 3 words / 20 s = 0.15 w/s < 0.5 keep floor
    assert w._keep_retry("a b", "a b c", 20.0) is False


class _Params:
    def __init__(self, temperature=0.0):
        self.temperature = temperature
        self.logprobs = None
        self.max_tokens = 256

    def clone(self):
        return copy.copy(self)


class _Engine:
    def __init__(self):
        self.calls = []

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        self.calls.append((prompt, sampling_params.temperature, request_id))
        yield SimpleNamespace(outputs=[SimpleNamespace(text="partial", token_ids=[1])])
        yield SimpleNamespace(outputs=[SimpleNamespace(text=f"final:{prompt}", token_ids=[1, 2])])


def test_disabled_calls_engine_generate_directly():
    engine = _Engine()
    used = []

    async def fallback(*args, **kwargs):
        used.append(kwargs)
        if False:
            yield None

    params = _Params()
    out = w._generate_with_fallback(engine, ["a", "b"], params, enable_fallback=False, fallback_fn=fallback)
    assert used == []
    assert [call[0] for call in engine.calls] == ["a", "b"]
    assert len({call[2] for call in engine.calls}) == 2
    assert [item.outputs[0].text for item in out] == ["final:a", "final:b"]
    assert params.temperature == 0.0
    assert params.logprobs is None


def test_librispeech_calls_merged_fallback_on_engine_generate():
    engine = _Engine()
    seen = []

    async def fallback(generate, prompt, sampling_params, request_id, vocab_size, *, long_form=False, **kwargs):
        seen.append((generate, prompt, vocab_size, long_form, request_id))
        async for item in generate(prompt, sampling_params, request_id):
            yield item

    out = w._generate_with_fallback(engine, ["clip"], _Params(), enable_fallback=True, vocab_size=51866, fallback_fn=fallback)
    assert len(seen) == 1
    assert seen[0][0].__self__ is engine
    assert seen[0][1] == "clip"
    assert seen[0][2] == 51866
    assert seen[0][3] is False
    assert out[0].outputs[0].text == "final:clip"
    assert out[0].outputs[0].token_ids == [1, 2]


def test_nonzero_temperature_skips_merged_fallback():
    engine = _Engine()
    used = []

    async def fallback(*args, **kwargs):
        used.append(1)
        if False:
            yield None

    out = w._generate_with_fallback(engine, ["p"], _Params(temperature=0.2), enable_fallback=True, fallback_fn=fallback)
    assert used == []
    assert engine.calls[0][1] == 0.2
    assert out[0].outputs[0].text == "final:p"


def test_missing_vllm_fallback_module_runs_plain_generation(monkeypatch):
    # The stubbed `vllm` has no entrypoints.speech_to_text, like every released vLLM <= 0.35.
    warnings = []
    monkeypatch.setattr(w, "_FALLBACK_MISSING_WARNED", False)
    monkeypatch.setattr(w.eval_logger, "warning", warnings.append)
    assert w._imported_fallback() is None
    engine = _Engine()
    out = w._generate_with_fallback(engine, ["a", "b"], _Params(), enable_fallback=True)
    assert [item.outputs[0].text for item in out] == ["final:a", "final:b"]
    assert [call[0] for call in engine.calls] == ["a", "b"]
    assert len(warnings) == 1 and "58274" in warnings[0]


def test_vllm_fallback_module_is_used_when_present(monkeypatch):
    name = "vllm.entrypoints.speech_to_text.base.temperature_fallback"
    parts = name.split(".")
    for depth in range(1, len(parts)):
        package = types.ModuleType(".".join(parts[:depth]))
        package.__path__ = []
        monkeypatch.setitem(sys.modules, package.__name__, package)
    module = types.ModuleType(name)

    async def generate_with_temperature_fallback(generate, prompt, sampling_params, request_id, vocab_size, *, long_form=False):
        assert long_form is False
        async for item in generate(f"{prompt}:retried", sampling_params, f"{request_id}-fallback-1"):
            yield item

    module.generate_with_temperature_fallback = generate_with_temperature_fallback
    monkeypatch.setitem(sys.modules, name, module)

    engine = _Engine()
    out = w._generate_with_fallback(engine, ["clip"], _Params(), enable_fallback=True)
    assert out[0].outputs[0].text == "final:clip:retried"
    assert engine.calls[0][2].endswith("-fallback-1")


def test_close_shuts_down_engine_once():
    inst = w.WhisperVllm.__new__(w.WhisperVllm)
    shut = []
    inst._model = SimpleNamespace(shutdown=lambda: shut.append(1))
    inst._loop = asyncio.new_event_loop()
    inst.close()
    inst.close()
    assert shut == [1]
    assert inst._loop.is_closed()


class _FakeSP:
    def __init__(self, max_tokens=256):
        self.max_tokens = max_tokens
        self.min_tokens = 0

    def clone(self):
        return copy.copy(self)


def _whisper_for_retry():
    inst = w.WhisperVllm.__new__(w.WhisperVllm)
    inst.calls = []

    def _generate(prompts, sampling_params, *, enable_fallback=False):
        inst.calls.append({"n": len(prompts), "min_tokens": sampling_params.min_tokens, "fallback": enable_fallback})
        recovered = "this recovered transcript has many more words than the original hyp"
        return [SimpleNamespace(outputs=[SimpleNamespace(text=recovered)]) for _ in prompts]

    inst._generate = _generate
    return inst


def test_retry_short_hyps_skips_when_timestamps_present():
    inst = _whisper_for_retry()
    hyps = inst._retry_short_hyps(
        transcriptions=["tiny"],
        batched_prompts=[{}],
        durations=[10.0],
        covered=[3.5],
        recover=[True],
        sampling_params=_FakeSP(),
    )
    assert hyps == ["tiny"]
    assert inst.calls == []


def test_retry_short_hyps_skips_non_librispeech():
    inst = _whisper_for_retry()
    hyps = inst._retry_short_hyps(
        transcriptions=[""],
        batched_prompts=[{}],
        durations=[10.0],
        covered=[None],
        recover=[False],
        sampling_params=_FakeSP(),
    )
    assert hyps == [""]
    assert inst.calls == []


def test_retry_short_hyps_runs_when_no_timestamps_and_too_short():
    inst = _whisper_for_retry()
    hyps = inst._retry_short_hyps(
        transcriptions=["hi"],
        batched_prompts=[{}],
        durations=[10.0],
        covered=[None],
        recover=[True],
        sampling_params=_FakeSP(),
    )
    assert inst.calls and inst.calls[0]["fallback"] is True
    assert len(hyps[0].split()) > 1
