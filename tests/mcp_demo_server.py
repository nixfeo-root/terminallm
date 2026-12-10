"""A tiny real MCP server (stdio) used by the tests. No network."""

import os

from mcp.server.mcpserver import MCPServer

server = MCPServer("demo")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@server.tool()
def whoami() -> str:
    """Return the value of DEMO_TOKEN as seen by the server."""
    return os.environ.get("DEMO_TOKEN", "(unset)")


@server.tool()
def explode() -> str:
    """Always fails."""
    raise ValueError("boom")


if __name__ == "__main__":
    server.run()
