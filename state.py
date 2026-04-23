"""
STATE.PY — The shared memory of the agent.

Every node reads from this state and returns a partial dict update.
LangGraph merges those partial updates back into the full state automatically.

Nodes never call each other directly — they only read and write state.
The graph decides which node runs next based on what state contains.
"""

import operator
from typing import Annotated, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # What the user asked in the CURRENT turn
    question: str

    # Routing signal set by planner_node.
    # The graph reads this after every planner run to decide where to go next.
    # Possible values: "use_tool" | "ask_human" | "done"
    next_action: str

    # Which tool to run and what to pass into it.
    # Set by planner_node, consumed by tool_node, cleared after use.
    # tool_args holds the full dict so MCP tools receive structured input.
    tool_to_call: Optional[str]
    tool_input: Optional[str]
    tool_args: Optional[dict]

    # Running log of every tool result so far IN THE CURRENT TURN.
    # Planner reads this each loop to decide what to do next.
    # Grows by one entry every time tool_node runs.
    observations: list[str]

    # Used during HITL (Human-in-the-Loop).
    # When the agent is confused, it stores its question here,
    # pauses execution, and waits for the human to fill this in.
    human_input: Optional[str]

    # The final answer written by answer_node when the agent is done.
    final_answer: Optional[str]

    # Conversation history across ALL turns in this session.
    # Each entry is "Q: ...\nA: ..." from a completed turn.
    #
    # Annotated[list, operator.add] is a LangGraph reducer:
    # instead of REPLACING this list each time a node returns it,
    # LangGraph APPENDS the returned items to the existing list.
    # This means answer_node can return {"history": ["new entry"]}
    # and it gets added without overwriting previous history.
    history: Annotated[list[str], operator.add]
