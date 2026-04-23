"""
STEP 2 — MCP Server with Real Tools

Same 3 tools from tools.py — but now exposed through MCP.
Any agent or client can connect and use them.

Tools:
  - search(query)       -> web search via DuckDuckGo
  - calculate(expr)     -> safe math evaluation
  - fetch_page(url)     -> fetch webpage text
"""

import ast
import asyncio
import operator
import re

import httpx
from ddgs import DDGS
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

app = Server("real-tools-server")


# ── Tool logic (same as tools.py but without @tool decorator) ────────────────

def _do_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return f"No results found for: {query}"
        return "\n\n".join(f"{r['title']}: {r['body']}" for r in results)
    except Exception as e:
        return f"Search failed: {e}"


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}

def _eval_node(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported: {type(node)}")

def _do_calculate(expression: str) -> str:
    try:
        result = _eval_node(ast.parse(expression.strip(), mode="eval").body)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Could not calculate '{expression}': {e}"


def _do_fetch_page(url: str) -> str:
    try:
        r = httpx.get(url, headers={"User-Agent": "agent/1.0"}, timeout=10, follow_redirects=True)
        text = re.sub(r"<[^>]+>", " ", r.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:1500] + ("..." if len(text) > 1500 else "")
    except Exception as e:
        return f"Could not fetch {url}: {e}"


# ── MCP: tell clients what tools this server has ─────────────────────────────

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="search",
            description="Search the web for factual answers using DuckDuckGo.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        ),
        types.Tool(
            name="calculate",
            description="Evaluate a math expression. Supports +, -, *, /, **, %.",
            inputSchema={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"},
                },
                "required": ["expression"],
            },
        ),
        types.Tool(
            name="fetch_page",
            description="Fetch the text content of a webpage URL.",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to fetch"},
                },
                "required": ["url"],
            },
        ),
    ]


# ── MCP: run the tool when client calls it ───────────────────────────────────

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "search":
        result = _do_search(arguments["query"])
    elif name == "calculate":
        result = _do_calculate(arguments["expression"])
    elif name == "fetch_page":
        result = _do_fetch_page(arguments["url"])
    else:
        raise ValueError(f"Unknown tool: {name}")

    return [types.TextContent(type="text", text=result)]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
