import pytest

from lmms_eval.llm_judge.protocol import ServerConfig
from lmms_eval.llm_judge.providers.openai import build_sampling_kwargs


@pytest.mark.parametrize("model_name", ["gpt-5", "gpt-6.1-terra"])
def test_reasoning_models_send_max_completion_tokens_without_temperature(model_name):
    config = ServerConfig(model_name=model_name, max_tokens=256, temperature=0.0)

    assert build_sampling_kwargs(config) == {"max_completion_tokens": 256}
