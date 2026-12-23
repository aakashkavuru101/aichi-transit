"""Offline test that the MCP server registers the same tool surface as the agent."""

from __future__ import annotations

import asyncio
import inspect

from aichi_transit.agent.mcp_server import mcp
from aichi_transit.agent.tools import TOOL_DEFINITIONS


def test_mcp_server_registers_all_tools_with_descriptions():
    listed = mcp.list_tools()
    if inspect.isawaitable(listed):
        listed = asyncio.run(listed)
    names = [tool.name for tool in listed]
    expected = [definition["name"] for definition in TOOL_DEFINITIONS]
    assert sorted(names) == sorted(expected)
    assert len(names) == 9
    by_name = {tool.name: tool for tool in listed}
    for definition in TOOL_DEFINITIONS:
        assert by_name[definition["name"]].description == definition["description"]
