from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
)

from lmms_eval.models.chat.huggingface import resolve_auto_model_class


def test_vision_language_config_resolves_to_image_text_to_text():
    assert resolve_auto_model_class(AutoConfig.for_model("idefics3")) is AutoModelForImageTextToText
    assert resolve_auto_model_class(AutoConfig.for_model("qwen2_vl")) is AutoModelForImageTextToText


def test_text_only_config_resolves_to_causal_lm():
    assert resolve_auto_model_class(AutoConfig.for_model("llama")) is AutoModelForCausalLM


def test_config_without_generation_head_falls_back_to_auto_model():
    assert resolve_auto_model_class(AutoConfig.for_model("clip")) is AutoModel


def test_remote_code_config_uses_auto_map():
    config = AutoConfig.for_model("llama")

    class RemoteConfig(type(config)):
        pass

    remote = RemoteConfig()
    remote.auto_map = {"AutoConfig": "configuration_x.XConfig", "AutoModelForCausalLM": "modeling_x.XForCausalLM"}
    assert resolve_auto_model_class(remote) is AutoModelForCausalLM


def test_huggingface_stops_decoded_answers_and_keeps_token_usage():
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch
    from transformers import BatchEncoding

    from lmms_eval.api.task import TaskConfig
    from lmms_eval.models.chat.huggingface import Huggingface

    model = Huggingface.__new__(Huggingface)
    model._rank = 1
    model._device = "cpu"
    model.device_map = "cpu"
    model.batch_size_per_gpu = 2
    model.system_prompt = None
    model.use_cache = True
    model._tokenizer = SimpleNamespace(eos_token_id=0, pad_token_id=0)
    model._model = SimpleNamespace(generate=Mock(return_value=torch.tensor([[1, 2, 3, 4]] * 2)))
    model.processor = Mock(return_value=BatchEncoding({"input_ids": torch.tensor([[1]] * 2)}))
    model.processor.apply_chat_template.return_value = "prompt"
    model.processor.batch_decode.return_value = ["A\n\nB"] * 2
    model.cache_hook = Mock()
    model.task_dict = {"demo": {"test": [{}]}}
    messages = [{"role": "user", "content": [{"type": "text", "text": "prompt"}]}]
    implicit = TaskConfig(output_type="generate_until", generation_kwargs={}).generation_kwargs
    explicit = {"until": ["\n\n"]}
    requests = [SimpleNamespace(args=("prompt", lambda _: messages, params, 0, "demo", "test")) for params in (implicit, explicit)]

    results = model.generate_until(requests)

    assert [result.text for result in results] == ["A\n\nB", "A"]
    assert [result.token_counts.output_tokens for result in results] == [3, 3]
    assert [call.args[-1] for call in model.cache_hook.add_partial.call_args_list] == ["A\n\nB", "A"]
