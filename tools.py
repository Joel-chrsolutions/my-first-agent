"""
TOOLS.PY — Functions the LLM can choose to call.

How tool calling works:
  1. You define functions and decorate them with @tool.
  2. The @tool decorator reads the function name and docstring,
     and converts them into a JSON schema the LLM can understand.
  3. When the LLM is invoked with llm.bind_tools(ALL_TOOLS), it receives
     those schemas and can respond with a "tool_call" instead of plain text.
  4. Your code (in tool_node) detects that tool_call, runs the actual function,
     and feeds the result back to the LLM in the next iteration.

The LLM never runs the tools directly — it only requests them.
Your code is always the one that actually executes them.

The docstring of each tool is what the LLM reads to decide when to use it.
Write docstrings as instructions to the LLM, not as docs for developers.
"""

import ast
import operator
import re
import httpx
from ddgs import DDGS
from langchain_core.tools import tool


# ── Tool 1: Web Search ────────────────────────────────────────────────────────
# Uses the duckduckgo-search package which does real web search — no API key needed.
# The old DuckDuckGo instant-answer API (/api?format=json) only worked for a narrow
# set of queries and returned nothing for most questions. This one actually works.

@tool
def search(query: str) -> str:
    """Search the web for factual answers. Use for general knowledge questions, facts, definitions."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return f"No results found for: {query}"
        parts = [f"{r['title']}: {r['body']}" for r in results]
        return "\n\n".join(parts)
    except Exception as e:
        return f"Search failed: {e}"


# ── Tool 2: Calculator ────────────────────────────────────────────────────────
# Uses Python's AST parser to safely evaluate math without calling eval().
# Only allows arithmetic operators — no function calls, no imports.

_OPS = {
    ast.Add:  operator.add,
    ast.Sub:  operator.sub,
    ast.Mult: operator.mul,
    ast.Div:  operator.truediv,
    ast.Pow:  operator.pow,
    ast.USub: operator.neg,
    ast.Mod:  operator.mod,
}

def _eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"Unsupported: {type(node)}")

@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression. Supports +, -, *, /, **, %. Use for any arithmetic."""
    try:
        result = _eval(ast.parse(expression.strip(), mode="eval").body)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Could not calculate '{expression}': {e}"


# ── Tool 3: Fetch Webpage ─────────────────────────────────────────────────────
# Fetches raw HTML and strips tags with a simple regex.
# Not a full HTML parser — good enough for extracting readable text.

@tool
def fetch_page(url: str) -> str:
    """Fetch the text content of a webpage URL. Returns up to 1500 characters."""
    try:
        r = httpx.get(url, headers={"User-Agent": "agent/1.0"}, timeout=10, follow_redirects=True)
        text = re.sub(r"<[^>]+>", " ", r.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:1500] + ("..." if len(text) > 1500 else "")
    except Exception as e:
        return f"Could not fetch {url}: {e}"


# The full list passed to llm.bind_tools() and used for lookup in tool_node.
ALL_TOOLS = [search, calculate, fetch_page]
TOOL_MAP  = {t.name: t for t in ALL_TOOLS}
