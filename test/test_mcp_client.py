import asyncio
import os
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("mcp")

from mcp.types import PaginatedRequestParams

from lmms_eval.mcp.client import MCPClient


def _make_v1_tool(name: str, description: str = ""):
    return SimpleNamespace(
        name=name,
        description=description,
        inputSchema={"type": "object", "properties": {}},
    )


def _patch_mcp_transport(session, *, expect_timedelta: bool = False):
    recorded_timeouts = []

    @asynccontextmanager
    async def fake_stdio_client(server):
        yield (object(), object())

    if expect_timedelta:

        class FakeClientSession:
            def __init__(self, read_stream, write_stream, read_timeout_seconds: timedelta | None = None):
                recorded_timeouts.append(read_timeout_seconds)

            async def __aenter__(self):
                return session

            async def __aexit__(self, exc_type, exc, tb):
                return False

    else:

        class FakeClientSession:
            def __init__(self, read_stream, write_stream, read_timeout_seconds: float | None = None):
                recorded_timeouts.append(read_timeout_seconds)

            async def __aenter__(self):
                return session

            async def __aexit__(self, exc_type, exc, tb):
                return False

    return (
        patch("lmms_eval.mcp.client.stdio_client", side_effect=fake_stdio_client),
        patch("lmms_eval.mcp.client.ClientSession", FakeClientSession),
        recorded_timeouts,
    )


def test_real_stdio_server_paginates_tools_and_runs_tool(tmp_path, monkeypatch):
    server_script = tmp_path / "paginated_mcp_server.py"
    server_script.write_text(
        dedent(
            """
            import asyncio
            from mcp import types
            from mcp.server.lowlevel import Server
            from mcp.server.stdio import stdio_server


            async def on_list_tools(ctx, params: types.PaginatedRequestParams | None):
                cursor = params.cursor if params is not None else None
                if cursor is None:
                    return types.ListToolsResult(
                        tools=[
                            types.Tool(
                                name="tool_page_1",
                                description="first page tool",
                                input_schema={"type": "object", "properties": {"a": {"type": "string"}}},
                            )
                        ],
                        next_cursor="page-2",
                    )
                if cursor == "page-2":
                    return types.ListToolsResult(
                        tools=[
                            types.Tool(
                                name="tool_page_2",
                                description="second page tool",
                                input_schema={"type": "object", "properties": {"b": {"type": "integer"}}},
                            )
                        ],
                        next_cursor=None,
                    )
                return types.ListToolsResult(tools=[], next_cursor=None)


            async def on_call_tool(ctx, params: types.CallToolRequestParams):
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=f"{params.name}:{params.arguments}")]
                )


            async def main():
                server = Server("test-paginated", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
                async with stdio_server() as (read_stream, write_stream):
                    await server.run(read_stream, write_stream, server.create_initialization_options())


            if __name__ == "__main__":
                asyncio.run(main())
            """
        )
    )

    monkeypatch.setenv("PATH", f"{os.path.dirname(sys.executable)}{os.pathsep}{os.environ.get('PATH', '')}")
    client = MCPClient(str(server_script), timeout=timedelta(seconds=30))

    functions = asyncio.run(client.get_function_list())
    assert [f["function"]["name"] for f in functions] == ["tool_page_1", "tool_page_2"]
    assert functions[0]["function"]["parameters"] == {"type": "object", "properties": {"a": {"type": "string"}}}
    assert functions[1]["function"]["parameters"] == {"type": "object", "properties": {"b": {"type": "integer"}}}

    call_result = asyncio.run(client.run_tool("tool_page_2", {"b": 42}))
    assert call_result.content[0].text == "tool_page_2:{'b': 42}"


def test_get_function_list_single_page():
    class SinglePageSession:
        def __init__(self):
            self.calls = []

        async def initialize(self):
            pass

        async def list_tools(self, *, params: PaginatedRequestParams | None = None):
            self.calls.append(params.cursor if params is not None else None)
            return SimpleNamespace(
                tools=[_make_v1_tool("tool_a", "desc a")],
                nextCursor=None,
            )

    session = SinglePageSession()
    p_stdio, p_session, timeouts = _patch_mcp_transport(session, expect_timedelta=False)
    with p_stdio, p_session:
        result = asyncio.run(MCPClient("dummy_server.py", timeout=timedelta(seconds=45)).get_function_list())

    assert [f["function"]["name"] for f in result] == ["tool_a"]
    assert session.calls == [None]
    assert timeouts == [45.0]


def test_get_function_list_paginates_v1_next_cursor_and_timedelta():
    class PaginatedV1Session:
        def __init__(self):
            self.calls = []

        async def initialize(self):
            pass

        async def list_tools(self, cursor=None, *, params: PaginatedRequestParams | None = None):
            effective_cursor = params.cursor if params is not None else cursor
            self.calls.append(effective_cursor)
            if effective_cursor is None:
                return SimpleNamespace(
                    tools=[_make_v1_tool("tool_1", "first")],
                    nextCursor="page-2",
                )
            if effective_cursor == "page-2":
                return SimpleNamespace(
                    tools=[_make_v1_tool("tool_2", "second")],
                    nextCursor="page-3",
                )
            return SimpleNamespace(
                tools=[_make_v1_tool("tool_3", "third")],
                nextCursor=None,
            )

    session = PaginatedV1Session()
    p_stdio, p_session, timeouts = _patch_mcp_transport(session, expect_timedelta=True)
    with p_stdio, p_session:
        result = asyncio.run(MCPClient("dummy_server.py", timeout=timedelta(seconds=30)).get_function_list())

    assert [f["function"]["name"] for f in result] == ["tool_1", "tool_2", "tool_3"]
    assert session.calls == [None, "page-2", "page-3"]
    assert timeouts == [timedelta(seconds=30)]


def test_get_function_list_stops_on_repeated_cursor():
    class LoopingSession:
        def __init__(self):
            self.calls = []

        async def initialize(self):
            pass

        async def list_tools(self, *, params: PaginatedRequestParams | None = None):
            self.calls.append(params.cursor if params is not None else None)
            return SimpleNamespace(
                tools=[_make_v1_tool(f"tool_{len(self.calls)}")],
                nextCursor="same-cursor",
            )

    session = LoopingSession()
    p_stdio, p_session, _ = _patch_mcp_transport(session, expect_timedelta=False)
    with p_stdio, p_session:
        result = asyncio.run(MCPClient("dummy_server.py").get_function_list())

    assert [f["function"]["name"] for f in result] == ["tool_1", "tool_2"]
    assert session.calls == [None, "same-cursor"]
