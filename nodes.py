"""
NODES.PY — The individual steps the agent executes.

Tools now come from mcp_server.py via MCP instead of tools.py.
main.py calls init_tools() at startup to inject the MCP tool list.
Everything else — node logic, routing, HITL — is unchanged.
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from state import AgentState

llm = ChatAnthropic(model="claude-sonnet-4-6")

# Set by init_tools() in main.py before the graph runs.
_llm_with_tools = llm
_tool_map: dict = {}


def init_tools(mcp_tools: list) -> None:
    """Called once at startup by main.py after MCP connects."""
    global _llm_with_tools, _tool_map
    _llm_with_tools = llm.bind_tools(mcp_tools)
    _tool_map = {t.name: t for t in mcp_tools}


SYSTEM_PROMPT = """You are a research assistant. Answer questions by using tools step by step.
- Use 'calculate' for any math.
- Use 'search' for factual questions.
- When you have enough info to answer fully, stop calling tools.
- If the question is truly ambiguous, say you need clarification."""


# ── Node 1: Planner ───────────────────────────────────────────────────────────

async def planner_node(state: AgentState) -> dict:
    """
    Core decision-making node — called at the start and after every tool result.

    Builds a prompt from the original question + all observations collected so far,
    then invokes the LLM.

    Three possible outcomes:
      1. LLM returns a tool_call  → next_action = "use_tool"
      2. LLM asks for clarification → next_action = "ask_human"
      3. LLM gives a plain answer → next_action = "done"
    """
    print("\n🧠 Planner thinking...")

    user_content = ""

    if state.get("history"):
        past = "\n\n".join(state["history"][-3:])
        user_content += f"Conversation so far:\n{past}\n\n"

    user_content += f"Current question: {state['question']}\n"

    if state.get("human_input"):
        user_content += f"\nHuman clarification: {state['human_input']}\n"

    if state.get("observations"):
        obs = "\n".join(f"  [{i+1}] {o}" for i, o in enumerate(state["observations"]))
        user_content += f"\nFindings so far:\n{obs}\n\nWhat next?"
    else:
        user_content += "\nWhat's your first step?"

    response = await _llm_with_tools.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ])

    if response.tool_calls:
        call = response.tool_calls[0]
        tool_input = next(iter(call["args"].values()), "")
        print(f"   -> call tool '{call['name']}' with: {tool_input!r}")
        return {
            "next_action": "use_tool",
            "tool_to_call": call["name"],
            "tool_input": str(tool_input),
            "tool_args": call["args"],
        }

    content = response.content
    if isinstance(content, list):
        answer_text = " ".join(
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        answer_text = str(content)

    if any(w in answer_text.lower() for w in ("clarif", "please specify", "unclear", "ambiguous")):
        print("   -> needs human clarification")
        return {"next_action": "ask_human", "human_input": answer_text}

    print("   -> has final answer")
    return {"next_action": "done", "final_answer": answer_text}


# ── Node 2: Tool Executor ─────────────────────────────────────────────────────

async def tool_node(state: AgentState) -> dict:
    """
    Runs the tool chosen by planner_node via MCP and stores the result.

    Uses tool_args (full dict) for structured MCP input.
    Extracts text from MCP content blocks before storing in observations.
    """
    name = state["tool_to_call"]
    args = state.get("tool_args") or {}
    inp  = state["tool_input"]
    print(f"\n🔧 Running '{name}' via MCP -> {inp!r}")

    fn = _tool_map.get(name)
    if fn:
        try:
            raw = await fn.ainvoke(args)
            # MCP returns a list of content blocks — extract the text
            if isinstance(raw, list):
                result = "\n".join(
                    item.get("text", str(item)) if isinstance(item, dict) else str(item)
                    for item in raw
                )
            else:
                result = str(raw)
        except Exception as e:
            # Return error as observation so planner can react — never crash
            result = f"Tool '{name}' failed: {e}"
            print(f"   Error: {e}")
    else:
        result = f"Tool '{name}' not found"

    print(f"   Result: {str(result)[:100]}{'...' if len(str(result)) > 100 else ''}")

    return {
        "observations": [*state.get("observations", []), f"[{name}({inp!r})] -> {result}"],
        "tool_to_call": None,
        "tool_input": None,
        "tool_args": None,
    }


# ── Node 3: HITL (Human-in-the-Loop) ─────────────────────────────────────────

async def hitl_node(state: AgentState) -> dict:
    """
    Pauses graph execution and waits for human input.

    interrupt() saves state to checkpointer and surfaces to main.py.
    Graph resumes from this exact point when Command(resume=reply) is passed.
    """
    print(f"\n🤚 Agent needs help: {state.get('human_input', '')}")
    human_reply = interrupt("Your answer?")
    return {"human_input": str(human_reply), "next_action": "use_tool"}


# ── Node 4: Answer ────────────────────────────────────────────────────────────

async def answer_node(state: AgentState) -> dict:
    """Terminal node — echoes final_answer and appends to conversation history."""
    print("\n✅ Done.")
    final_answer = state.get("final_answer", "")
    history_entry = f"Q: {state['question']}\nA: {final_answer}"
    return {
        "final_answer": final_answer,
        "history": [history_entry],
    }
