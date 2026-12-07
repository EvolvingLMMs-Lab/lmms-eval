"""Hermetic unit tests for whisper_vllm LibriSpeech EOT-recovery helpers.

No Whisper checkpoint, no LibriSpeech download, no GPU. `vllm` is stubbed so
the CPU contract suite can import `whisper_vllm.py`.
"""

from __future__ import annotations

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


def _completion(token_ids, text="", cumulative_logprob=None):
    return SimpleNamespace(token_ids=token_ids, text=text, cumulative_logprob=cumulative_logprob)


def _output(completion):
    return SimpleNamespace(outputs=[completion])


def test_needs_fallback_empty_and_logprob():
    assert w._needs_fallback(_completion([]), w._WHISPER_VOCAB_SIZE) is True
    diverse = list(range(1000, 5000, 13))
    assert w._needs_fallback(_completion(diverse, text="a ordinary sentence"), w._WHISPER_VOCAB_SIZE) is False
    assert w._needs_fallback(_completion(diverse, text="a ordinary sentence", cumulative_logprob=-1.5 * len(diverse)), w._WHISPER_VOCAB_SIZE) is True


def test_needs_fallback_repeated_sentence_stays():
    text = "Mary had a little lamb, its fleece was white as snow. " * 2
    assert w._needs_fallback(_completion(list(range(40)), text=text), w._WHISPER_VOCAB_SIZE) is False


def test_needs_fallback_short_loop_retries():
    assert w._needs_fallback(_completion([7, 8] * 12, text="thank you. " * 12), w._WHISPER_VOCAB_SIZE) is True


def test_generate_with_fallback_omits_ladder_when_disabled():
    captured = []

    class _LLM:
        def generate(self, prompts, sampling_params, **kwargs):
            captured.append((sampling_params, kwargs))
            return ["ok"]

    params = _Params()
    out = w._generate_with_fallback(_LLM(), ["p"], params, enable_fallback=False)
    assert out == ["ok"]
    assert captured == [(params, {"use_tqdm": False})]
    assert params.temperature == 0.0
    assert params.logprobs is None


def test_generate_with_fallback_retries_only_the_failing_clip():
    calls = []
    clean = _completion(list(range(30)), text="the cat sat on the mat and then left")
    looping = _completion([7, 8] * 12, text="thank you. " * 12)

    class _LLM:
        def generate(self, prompts, sampling_params, **kwargs):
            calls.append((sampling_params.temperature, list(prompts), sampling_params.logprobs))
            if sampling_params.temperature < 0.4:
                return [_output(looping if prompt == "bad" else clean) for prompt in prompts]
            return [_output(clean) for prompt in prompts]

    params = _Params()
    out = w._generate_with_fallback(_LLM(), ["good", "bad"], params, enable_fallback=True)
    assert [step[0] for step in calls] == [0.0, 0.2, 0.4]
    assert calls[0][1] == ["good", "bad"]
    assert calls[1][1] == ["bad"]
    assert calls[2][1] == ["bad"]
    assert out[0].outputs[0] is clean
    assert out[1].outputs[0].text.startswith("the cat")
    assert params.logprobs is None


def test_generate_with_fallback_keeps_last_attempt_when_all_fail():
    temperatures = []

    class _LLM:
        def generate(self, prompts, sampling_params, **kwargs):
            temperatures.append(sampling_params.temperature)
            text = f"t{sampling_params.temperature}"
            return [_output(_completion([7, 8] * 12, text="thank you. " * 12 + text))]

    out = w._generate_with_fallback(_LLM(), ["bad"], _Params(), enable_fallback=True)
    assert temperatures == list(w._HF_TEMPERATURES)
    assert out[0].outputs[0].text.endswith("t1.0")


def test_generate_with_fallback_skips_ladder_when_temperature_already_set():
    calls = []

    class _LLM:
        def generate(self, prompts, sampling_params, **kwargs):
            calls.append(sampling_params.temperature)
            return ["ok"]

    out = w._generate_with_fallback(_LLM(), ["p"], _Params(temperature=0.2), enable_fallback=True)
    assert out == ["ok"]
    assert calls == [0.2]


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
