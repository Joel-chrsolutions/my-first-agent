"""
MAIN.PY — Entry point. Starts the MCP server then runs the interactive agent.

Startup sequence:
  1. Connect to mcp_server.py via MCP (stdio transport)
  2. Load tools from MCP into nodes.py via init_tools()
  3. Build the LangGraph graph
  4. Start the interactive question loop

The MCP client stays alive for the entire session — one subprocess,
one connection, all questions reuse it.

Streaming and HITL work the same as before:
  graph.astream() with stream_mode="updates" yields one dict per node.
  __interrupt__ signals a HITL pause — we ask the user then resume.
"""

import asyncio
import os
import sys
import uuid

from dotenv import load_dotenv

load_dotenv()

# Suppress LangSmith — key in .env is expired, disable tracing to avoid noise
os.environ["LANGSMITH_TRACING"] = "false"

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from langgraph.types import Command
from langchain_mcp_adapters.client import MultiServerMCPClient

import nodes as nodes_module
from graph import build_graph
from state import AgentState

console = Console()

_graph     = None
_thread_id = str(uuid.uuid4())


async def _stream(inputs, config) -> str | None:
    """
    Stream the graph until it finishes or needs human input.
    Calls itself recursively when interrupt() fires (HITL).
    """
    async for chunk in _graph.astream(inputs, config=config, stream_mode="updates"):
        if "__interrupt__" in chunk:
            interrupt_obj = chunk["__interrupt__"][0]
            console.print(f"\n[yellow]Agent asks:[/yellow] {interrupt_obj.value}")
            reply = console.input("[green]You -> [/green]")
            return await _stream(Command(resume=reply), config)

        if "answer_node" in chunk:
            return chunk["answer_node"].get("final_answer")

    return None


async def run_agent(question: str) -> None:
    config = {"configurable": {"thread_id": _thread_id}}

    initial_state: AgentState = {
        "question": question,
        "next_action": "use_tool",
        "tool_to_call": None,
        "tool_input": None,
        "tool_args": None,
        "observations": [],
        "human_input": None,
        "final_answer": None,
    }

    console.print(Panel(f"[bold cyan]{question}[/bold cyan]", expand=False))

    final_answer = await _stream(initial_state, config)

    if final_answer:
        console.print(Panel(
            Markdown(final_answer),
            title="[green]Answer[/green]",
            border_style="green",
        ))
    else:
        console.print("[red]No answer produced.[/red]")


async def async_main():
    global _graph

    # ── Start MCP server and load tools ──────────────────────────────────────
    # MultiServerMCPClient starts mcp_server.py as a subprocess.
    # It stays alive for the whole session — not restarted per question.
    console.print("[dim]Connecting to MCP server...[/dim]")

    client = MultiServerMCPClient({
        "real-tools": {
            "command": "python",
            "args": ["mcp_server.py"],
            "transport": "stdio",
        },
        "github": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "transport": "stdio",
            "env": {
                **os.environ,
                "GITHUB_PERSONAL_ACCESS_TOKEN": os.getenv("GITHUB_TOKEN", ""),
            },
        },
        "filesystem": {
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-filesystem",
                "D:/Learning/my-first-agent",
            ],
            "transport": "stdio",
        },
    })

    mcp_tools = await client.get_tools()
    tool_names = ", ".join(t.name for t in mcp_tools)
    console.print(f"[dim]MCP ready — tools: {tool_names}[/dim]\n")

    # Inject tools into nodes.py then build the graph
    nodes_module.init_tools(mcp_tools)
    _graph = build_graph()

    # ── Interactive loop ──────────────────────────────────────────────────────
    console.print("[bold]Research Agent[/bold] — type a question, Ctrl+C to quit")
    console.print("[dim]This session remembers your conversation.[/dim]\n")

    try:
        while True:
            q = console.input("[green]You -> [/green]").strip()
            if q:
                await run_agent(q)
                print()
    except KeyboardInterrupt:
        console.print("\n[dim]Bye.[/dim]")


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
