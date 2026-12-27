"""Tool calls of a model under evaluation are data: parse them, never run them."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from lmms_eval.models.chat import async_openai


def completion(finish_reason, content=None, arguments=None):
    calls = [SimpleNamespace(id="call", function=SimpleNamespace(name="add", arguments=arguments))] if arguments is not None else None
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason, message=message)], usage=None)


def run_tool_call(arguments, *, until=None, final_answer="3"):
    """Run one request whose first response calls a tool with ``arguments``. Return what the tool received."""
    received = []
    responses = iter([completion("tool_calls", arguments=arguments), completion("stop", content=final_answer)])

    async def create(**kwargs):
        return next(responses)

    async def get_function_list():
        return []

    async def run_tool(name, args):
        received.append(args)
        return SimpleNamespace(content=[])

    model = async_openai.AsyncOpenAIChat.__new__(async_openai.AsyncOpenAIChat)
    model.__dict__.update(max_pixels=1, min_pixels=1, fps=None, nframes=1, max_frames=1, is_qwen3_vl=False, system_prompt=None, model_version="m")
    model.task_dict = {"task": {"test": [{}]}}
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    model.mcp_client = SimpleNamespace(get_function_list=get_function_list, run_tool=run_tool)
    messages = [{"role": "user", "content": [{"type": "text", "text": "1+2?"}]}]
    request = SimpleNamespace(args=("", lambda doc: messages, {"until": until}, 0, "task", "test"))
    text, _, _ = asyncio.run(model.maybe_forward_with_tool(request, 0))
    return received, text


def test_python_in_tool_arguments_is_not_run(tmp_path):
    marker = tmp_path / "marker"

    with pytest.raises(json.JSONDecodeError):
        run_tool_call(f"open({str(marker)!r}, 'w').close() or {{'a': 1}}")

    assert not marker.exists()


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [('{"a": 1, "b": 2}', {"a": 1, "b": 2}), ('{"a": true, "b": null}', {"a": True, "b": None}), ("", {})],
)
def test_json_tool_arguments_reach_the_tool(arguments, expected):
    assert run_tool_call(arguments)[0] == [expected]


def test_non_object_tool_arguments_are_rejected():
    with pytest.raises(ValueError, match="JSON object"):
        run_tool_call("[1, 2]")


@pytest.mark.parametrize("server_path", ["-cimport os", "-mhttp.server", "-"])
def test_mcp_server_path_cannot_be_a_python_option(server_path):
    pytest.importorskip("mcp")
    from lmms_eval.mcp.client import MCPClient

    with pytest.raises(ValueError, match="script path"):
        MCPClient(server_path)


def test_stop_applies_to_final_reply_after_tool_use():
    received, text = run_tool_call('{"a": "END"}', until="END", final_answer="3ENDtail")
    assert received == [{"a": "END"}]
    assert '"END"' in text
    assert text.endswith("</tool_response>3")
