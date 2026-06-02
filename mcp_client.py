from __future__ import annotations
import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any
import sys
import logging
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [AGENT] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")
logging.getLogger("httpx").setLevel(logging.WARNING)      # silence HTTP noise
logging.getLogger("langgraph").setLevel(logging.WARNING)
MCP_SERVER_PATH = Path(__file__).parent / "mcp_server.py"
_active_mcp: "MCPSession | None" = None


class MCPSession:
    """Keeps one MCP subprocess alive so in-server shopping list state persists."""

    def __enter__(self) -> "MCPSession":
        self._loop = asyncio.new_event_loop()
        params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)])
        self._stdio_cm = stdio_client(params)
        read, write = self._loop.run_until_complete(self._stdio_cm.__aenter__())
        self._session_cm = ClientSession(read, write)
        self._session = self._loop.run_until_complete(self._session_cm.__aenter__())
        self._loop.run_until_complete(self._session.initialize())
        return self

    def __exit__(self, *args: object) -> None:
        self._loop.run_until_complete(self._session_cm.__aexit__(None, None, None))
        self._loop.run_until_complete(self._stdio_cm.__aexit__(None, None, None))
        self._loop.close()

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        result = self._loop.run_until_complete(self._session.call_tool(name, arguments=arguments))
        if getattr(result, "isError", False):
            return []

        return [
        json.loads(block.text)
        for block in result.content
        if getattr(block, "text", None)
        ]

    def read_resource(self, uri: str) -> Any:
        result = self._loop.run_until_complete(self._session.read_resource(uri))
        if getattr(result, "isError", False):
            return []

        return json.loads(result.contents[0].text)
        


@contextmanager
def mcp_session():
    global _active_mcp
    with MCPSession() as session:
        _active_mcp = session
        try:
            yield session
        finally:
            _active_mcp = None


def mcp_call(name: str, arguments: dict[str, Any] | None = None) -> list[dict]:
    """
    High-level wrapper for MCP calls: always returns a list of dicts.
    """
    if _active_mcp is None:
        raise RuntimeError("MCP session not active; wrap invoke in mcp_session()")
    
    result = _active_mcp.call_tool(name, arguments or {})
    
    # Ensure final normalization: must be list of dicts
    if not isinstance(result, list):
        return []
    return [r for r in result if isinstance(r, dict)]

def mcp_read_resource(uri: str) -> Any:
    if _active_mcp is None:
        raise RuntimeError("MCP session not active")
    return _active_mcp.read_resource(uri)
