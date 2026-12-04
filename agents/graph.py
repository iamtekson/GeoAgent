# -*- coding: utf-8 -*-
"""
Graph builders for GeoAgent.

- General mode: conversational LLM ⇄ tools loop (figure A).
- Processing mode: multi-step workflow with the geoprocessing sub-graph (figure B).
"""
from typing import Any, List, Optional, Sequence

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import (
    BaseMessage,
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from ..tools import TOOLS
from ..utils.cancellation import RunCancelled
from ..utils.map_view import describe_map_view
from .states import AgentState
from .workflow import build_workflow_graph

# Cap on the conversation window sent to the LLM in general mode, to keep
# token usage bounded on long chats. System messages are always kept.
MAX_CONTEXT_MESSAGES = 20

# Rounds of tool calls one request may make in general mode. Every LLM call
# resends the conversation and all tool descriptions, so a model that keeps
# trying costs a lot; after this many rounds it must answer with what it has.
MAX_TOOL_ROUNDS = 6
STEP_LIMIT_NOTE = (
    "You have used all the tool steps allowed for one request. Don't call "
    "any more tools: answer now with what the tool results so far show, say "
    "what is still missing, and suggest a narrower next request if needed."
)
STEP_LIMIT_REPLY = (
    f"I stopped after {MAX_TOOL_ROUNDS} rounds of tool use without finishing. "
    "Try a narrower request, or ask me to continue."
)


def _tool_rounds(messages: Sequence[BaseMessage]) -> int:
    """Rounds of tool calls since the user's latest message."""
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
            rounds += 1
    return rounds


def _with_system_note(messages: List[BaseMessage], note: str) -> List[BaseMessage]:
    """Add *note* to the system message of this call only (providers reject
    system messages in the middle of a conversation)."""
    first = messages[0] if messages else None
    if isinstance(first, SystemMessage) and isinstance(first.content, str):
        return [SystemMessage(content=f"{first.content}\n\n{note}")] + list(messages[1:])
    return [SystemMessage(content=note)] + list(messages)


def _trim_context(messages: Sequence[BaseMessage]) -> List[BaseMessage]:
    """Keep system messages plus the most recent window of the conversation.

    The window always starts at a user message. Starting on a tool call or
    tool result breaks the call/result pairing providers check (Gemini:
    "function call turn comes immediately after a user turn or after a
    function response turn"). If the current request alone is longer than
    the window, it is kept whole.
    """
    system = [m for m in messages if isinstance(m, SystemMessage)]
    rest = [m for m in messages if not isinstance(m, SystemMessage)]

    if len(rest) <= MAX_CONTEXT_MESSAGES:
        return list(messages)

    cut = len(rest) - MAX_CONTEXT_MESSAGES
    user_turns = [i for i, m in enumerate(rest) if isinstance(m, HumanMessage)]
    later = [i for i in user_turns if i >= cut]
    start = later[0] if later else max((i for i in user_turns if i < cut), default=0)
    return system + rest[start:]


def _answer_open_tool_calls(messages: Sequence[BaseMessage]) -> List[BaseMessage]:
    """Give every tool call a result, so the history stays valid.

    A request stopped between the model's tool calls and running them leaves
    calls without results in the conversation, which providers reject on the
    next message. Each one gets a result saying it didn't run.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    fixed: List[BaseMessage] = []
    for message in messages:
        fixed.append(message)
        if isinstance(message, AIMessage):
            for call in getattr(message, "tool_calls", None) or []:
                if call.get("id") and call["id"] not in answered:
                    fixed.append(
                        ToolMessage(
                            content="Not run: the user stopped the request.",
                            tool_call_id=call["id"],
                        )
                    )
    return fixed


def _with_map_view(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Add the current map view to the system message of this call only.

    It isn't stored in the chat, so it's always the view at the time of the
    call (also after a zoom earlier in the same request).
    """
    view = describe_map_view()
    return _with_system_note(messages, view) if view else messages


def build_graph_app(llm) -> Any:
    """Build and compile the general-mode graph: LLM ⇄ tools until done."""

    try:
        bound_llm = llm.bind_tools(list(TOOLS.values()))
    except Exception:
        bound_llm = llm

    def llm_node(state: AgentState) -> AgentState:
        history = _answer_open_tool_calls(state["messages"])
        messages = _with_map_view(_trim_context(history))
        at_limit = _tool_rounds(history) >= MAX_TOOL_ROUNDS
        if at_limit:
            messages = _with_system_note(messages, STEP_LIMIT_NOTE)
        response = bound_llm.invoke(messages)
        if at_limit and getattr(response, "tool_calls", None):
            # Asked to answer, it still called tools: end the request here
            # (without unanswered tool calls in the history)
            text = response.content if isinstance(response.content, str) else ""
            response = AIMessage(content=text.strip() or STEP_LIMIT_REPLY)
        return {"messages": [response]}

    def tool_node(state: AgentState) -> AgentState:
        last_msg = state["messages"][-1]
        tool_messages = []
        for call in getattr(last_msg, "tool_calls", []) or []:
            try:
                tool_inst = TOOLS.get(call["name"])
                if tool_inst is None:
                    content = f"Error: Tool '{call['name']}' is not available."
                else:
                    result = tool_inst.invoke(call["args"])
                    content = result if isinstance(result, str) else str(result)
                tool_messages.append(
                    ToolMessage(content=content, tool_call_id=call["id"])
                )
            except RunCancelled:
                raise
            except Exception as e:
                tool_messages.append(
                    ToolMessage(
                        content=f"Error executing tool '{call['name']}': {str(e)}",
                        tool_call_id=call["id"],
                    )
                )
        return {"messages": tool_messages}

    def should_use_tools(state: AgentState) -> str:
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("llm")
    graph.add_conditional_edges("llm", should_use_tools, {"tools": "tools", END: END})
    # Loop back so the LLM can react to tool results (and chain more tools);
    # previously this edge went to END and the user saw raw tool output.
    graph.add_edge("tools", "llm")

    return graph.compile(checkpointer=MemorySaver())


def build_unified_graph(llm, mode: str = "general") -> Any:
    """
    Build the app for the requested mode.

    Args:
        llm: The language model instance.
        mode: 'general' (conversational + tools) or 'processing'
              (multi-step geoprocessing workflow).
    """
    if mode == "processing":
        return build_workflow_graph(llm).compile(checkpointer=MemorySaver())
    return build_graph_app(llm)


def _invoke_config(thread_id: str, callbacks: Optional[list] = None) -> dict:
    # Generous recursion limit: each workflow task spans several graph steps.
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}
    if callbacks:
        # Inherited by every LLM call inside the graph (incl. sub-graphs)
        config["callbacks"] = callbacks
    return config


async def invoke_app_async(
    app,
    thread_id: str,
    messages: List[BaseMessage],
    callbacks: Optional[list] = None,
) -> AIMessage:
    """
    Invoke the compiled app asynchronously and return the last AI message.

    Uses app.ainvoke() if available, otherwise falls back to invoke().
    *callbacks* (e.g. a TokenUsageTracker) see every LLM call of the run.
    """
    state = {"messages": messages}
    config = _invoke_config(thread_id, callbacks)
    try:
        result = await app.ainvoke(state, config=config)
    except (AttributeError, NotImplementedError):
        result = app.invoke(state, config=config)
    return result["messages"][-1]


__all__ = [
    "build_graph_app",
    "build_unified_graph",
    "invoke_app_async",
]
