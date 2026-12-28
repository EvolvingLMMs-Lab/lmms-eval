import asyncio
import inspect
import sys
from datetime import timedelta
from typing import List, Union

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import AudioContent, ImageContent, PaginatedRequestParams, TextContent


class MCPClient:
    def __init__(self, server_path: str, timeout: Union[timedelta, float, int] = timedelta(seconds=600)):
        """
        Initialize the MCPClient with the path to the MCP server.
        """
        # Python reads an argument that starts with "-" as an option, so "-c<code>"
        # would run code instead of naming a server script.
        if str(server_path).startswith("-"):
            raise ValueError(f"MCP server path must be a script path, not a Python option: {server_path!r}")
        self.server_path = server_path
        self.timeout = timeout

    def _read_timeout(self) -> Union[float, timedelta, None]:
        if self.timeout is None:
            return None
        param = inspect.signature(ClientSession.__init__).parameters.get("read_timeout_seconds")
        annotation = str(param.annotation) if param is not None else ""
        if "timedelta" in annotation:
            return self.timeout if isinstance(self.timeout, timedelta) else timedelta(seconds=self.timeout)
        return self.timeout.total_seconds() if isinstance(self.timeout, timedelta) else float(self.timeout)

    async def get_function_list(self):
        """
        Connect to the MCP server and retrieve the list of available functions.
        """
        server_params = StdioServerParameters(command=sys.executable, args=[self.server_path])
        async with stdio_client(server=server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream, read_timeout_seconds=self._read_timeout()) as session:
                await session.initialize()

                tools = []
                cursor = None
                seen_cursors = set()
                while True:
                    if cursor is None:
                        result = await session.list_tools()
                    else:
                        result = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
                    tools.extend(result.tools)
                    next_cursor = getattr(result, "next_cursor", None) or getattr(result, "nextCursor", None)
                    if not next_cursor or next_cursor in seen_cursors:
                        break
                    seen_cursors.add(next_cursor)
                    cursor = next_cursor

                functions = []
                for tool in tools:
                    parameters = getattr(tool, "input_schema", None)
                    if parameters is None:
                        parameters = getattr(tool, "inputSchema", None)
                    functions.append({"type": "function", "function": {"name": tool.name, "description": tool.description or "", "parameters": parameters}})
                return functions

    async def run_tool(self, tool_name: str, tool_args: dict):
        """
        Run a specific tool with the given arguments.
        :param tool_name: Name of the tool to run.
        :param tool_args: Arguments for the tool.
        :return: Result of the tool execution.
        """
        server_params = StdioServerParameters(command=sys.executable, args=[self.server_path])
        async with stdio_client(server=server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream, read_timeout_seconds=self._read_timeout()) as session:
                await session.initialize()

                result = await session.call_tool(tool_name, tool_args)
                return result

    def convert_result_to_openai_format(self, result: Union[ImageContent, TextContent, AudioContent, List[Union[ImageContent, TextContent, AudioContent]]]) -> dict:
        """
        Convert the result from the MCP tool to OpenAI compatible format.
        :param result: Result from the MCP tool.
        :return: Converted result.
        """
        if isinstance(result, list):
            results = []
            for item in result:
                results.append(self.convert_result_to_openai_format(item))
            return results
        if isinstance(result, ImageContent):
            return [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{result.data}"}}]
        elif isinstance(result, TextContent):
            return [{"type": "text", "text": result.text}]
        elif isinstance(result, AudioContent):
            return [{"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{result.data}"}}]
        else:
            raise ValueError(f"Unsupported result type : {type(result)}")

    def get_function_list_sync(self):
        """
        Synchronous wrapper for get_function_list.
        Connect to the MCP server and retrieve the list of available functions.
        :return: List of available functions in OpenAI-compatible format.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self.get_function_list())
        finally:
            loop.close()

    def run_tool_sync(self, tool_name: str, tool_args: dict):
        """
        Synchronous wrapper for run_tool.
        Run a specific tool with the given arguments.
        :param tool_name: Name of the tool to run.
        :param tool_args: Arguments for the tool.
        :return: Result of the tool execution.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self.run_tool(tool_name, tool_args))
        finally:
            loop.close()
