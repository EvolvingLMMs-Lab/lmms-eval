"""Tool calls of a model under evaluation are data: parse them, never run them."""

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from lmms_eval.models.chat import async_openai


def completion(finish_reason, content=None, arguments=None):
    calls = [SimpleNamespace(id="call", function=SimpleNamespace(name="add", arguments=arguments))] if arguments is not None else None
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason, message=message)], usage=None)


def run_tool_call(arguments):
    """Run one request whose first response calls a tool with ``arguments``. Return what the tool received."""
    received = []
    responses = iter([completion("tool_calls", arguments=arguments), completion("stop", content="3")])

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
    request = SimpleNamespace(args=("", lambda doc: messages, {}, 0, "task", "test"))
    asyncio.run(model.maybe_forward_with_tool(request, 0))
    return received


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
    assert run_tool_call(arguments) == [expected]


def test_non_object_tool_arguments_are_rejected():
    with pytest.raises(ValueError, match="JSON object"):
        run_tool_call("[1, 2]")


@pytest.mark.parametrize("server_path", ["-cimport os", "-mhttp.server", "-"])
def test_mcp_server_path_cannot_be_a_python_option(server_path):
    pytest.importorskip("mcp")
    from lmms_eval.mcp.client import MCPClient

    with pytest.raises(ValueError, match="script path"):
        MCPClient(server_path)


def test_multi_turn_tool_calls_preserve_prior_tool_messages():
    """Each tool-call turn must keep prior role='tool' responses in messages."""
    sent_messages = []

    def make_tool_completion(call_id, name, arguments):
        calls = [SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))]
        message = SimpleNamespace(content="", tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", message=message)], usage=None)

    responses = iter(
        [
            make_tool_completion("call_1", "lookup", '{"q": "first"}'),
            make_tool_completion("call_2", "lookup", '{"q": "second"}'),
            completion("stop", content="final answer"),
        ]
    )

    async def create(**kwargs):
        sent_messages.append(copy.deepcopy(kwargs["messages"]))
        return next(responses)

    async def get_function_list():
        return []

    async def run_tool(name, args):
        return SimpleNamespace(content=[SimpleNamespace(text=f"result:{args['q']}")])

    def convert_result_to_openai_format(content):
        return [{"type": "text", "text": content.text}]

    model = async_openai.AsyncOpenAIChat.__new__(async_openai.AsyncOpenAIChat)
    model.__dict__.update(max_pixels=1, min_pixels=1, fps=None, nframes=1, max_frames=1, is_qwen3_vl=False, system_prompt=None, model_version="m")
    model.task_dict = {"task": {"test": [{}]}}
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    model.mcp_client = SimpleNamespace(
        get_function_list=get_function_list,
        run_tool=run_tool,
        convert_result_to_openai_format=convert_result_to_openai_format,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "two-step question"}]}]
    request = SimpleNamespace(args=("", lambda doc: messages, {}, 0, "task", "test"))

    asyncio.run(model.maybe_forward_with_tool(request, 0))

    assert len(sent_messages) == 3
    final_turn_messages = sent_messages[2]
    tool_msgs = [m for m in final_turn_messages if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_1", "call_2"]
    assert tool_msgs[0]["content"] == [{"type": "text", "text": "result:first"}]
    assert tool_msgs[1]["content"] == [{"type": "text", "text": "result:second"}]

    # Turn 1's tool_calls message must be followed by call_1's tool response before turn 2's assistant messages.
    first_tool_calls_idx = next(i for i, m in enumerate(final_turn_messages) if m.get("role") == "assistant" and m.get("tool_calls"))
    assert final_turn_messages[first_tool_calls_idx + 1]["role"] == "tool"
    assert final_turn_messages[first_tool_calls_idx + 1]["tool_call_id"] == "call_1"
