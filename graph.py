"""
GRAPH.PY — Wires all nodes together into a runnable agent.

The graph defines:
  - Which node runs first (the entry point)
  - Which node runs after each node (edges)
  - How to decide between multiple possible next nodes (conditional edges)

Two types of edges:
  Regular edge:      A always goes to B
  Conditional edge:  A reads state, then a routing function decides where to go

Visual flow:

  START
    │
    ▼
  planner_node ──── next_action == "use_tool"   ──► tool_node ──┐
       ▲                                                          │ (always loops back)
       └──────────────────────────────────────────────────────────┘
       │
       ├──── next_action == "ask_human"  ──► hitl_node ──► (loops back)
       │
       └──── next_action == "done"       ──► answer_node ──► END

Checkpointer:
  MemorySaver stores state in memory between node executions.
  This is what makes interrupt() work — the state is saved before pausing
  so it can be restored when the graph resumes.
  For production use, swap MemorySaver with SqliteSaver or PostgresSaver.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from state import AgentState
from nodes import answer_node, hitl_node, planner_node, tool_node


def route_from_planner(state: AgentState) -> str:
    """
    Routing function called after planner_node completes.
    Reads next_action from state and returns the name of the next node to run.
    LangGraph uses this return value to look up the next node in the edges map.
    """
    action = state.get("next_action", "done")
    if action == "use_tool":
        return "tool_node"
    if action == "ask_human":
        return "hitl_node"
    return "answer_node"


def build_graph():
    """Assembles and compiles the agent graph. Returns a runnable CompiledGraph."""

    builder = StateGraph(AgentState)

    # Register every node — name must match what routing functions return
    builder.add_node("planner_node", planner_node)
    builder.add_node("tool_node",    tool_node)
    builder.add_node("hitl_node",    hitl_node)
    builder.add_node("answer_node",  answer_node)

    # Entry point — graph always begins at planner_node
    builder.add_edge(START, "planner_node")

    # Conditional edge from planner — routing function decides the next node
    builder.add_conditional_edges(
        "planner_node",
        route_from_planner,
        {
            "tool_node":   "tool_node",
            "hitl_node":   "hitl_node",
            "answer_node": "answer_node",
        },
    )

    # After tool runs, always loop back to planner for the next decision
    builder.add_edge("tool_node", "planner_node")

    # After HITL, always loop back to planner (human input is now in state)
    builder.add_edge("hitl_node", "planner_node")

    # answer_node is the terminal — graph ends here
    builder.add_edge("answer_node", END)

    # Compile with checkpointer — required for interrupt() to work
    return builder.compile(checkpointer=MemorySaver())
