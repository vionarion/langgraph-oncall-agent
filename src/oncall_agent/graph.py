"""The on-call/incident graph: ingest -> gather (tool loop) -> hypothesize ->
propose_action -> human_review (interrupt before anything dangerous) -> act
-> report."""
from __future__ import annotations

import json
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from oncall_agent.model import build_chat_model
from oncall_agent.tools import READ_ONLY_TOOLS

MAX_GATHER_STEPS = 8

GATHER_SYSTEM_PROMPT = (
    "## MODE: GATHER\n"
    "You are an on-call assistant. An alert has fired; you have read-only "
    "tools (pod status, pod logs, pod metrics, node status, service "
    "endpoints, configmap existence). Call whichever tools you need to "
    "understand what is happening, then stop calling tools once you have "
    "enough evidence."
)

HYPOTHESIZE_SYSTEM_PROMPT = (
    "## MODE: HYPOTHESIZE\n"
    "Based on the alert and the tool results gathered above, state the "
    "most likely root cause. Reply with JSON only: "
    '{"root_cause": "...", "confidence": "Low|Medium|High"}.'
)

PROPOSE_ACTION_SYSTEM_PROMPT = (
    "## MODE: PROPOSE_ACTION\n"
    "Propose exactly one remediation action for the diagnosed root cause. "
    "Reply with JSON only: "
    '{"name": "...", "args": {...}, "description": "...", "dangerous": true|false}. '
    'Mark "dangerous": true whenever the action changes live state '
    "(restarts, config edits, scaling, resource limit changes); mark it "
    "false only for actions that are themselves read-only, such as "
    "collecting more data."
)


class State(TypedDict):
    alert: dict
    messages: Annotated[list, add_messages]
    hypothesis: str | None
    confidence: str | None
    proposed_action: dict | None
    human_decision: str | None
    action_result: str | None
    final_report: str | None
    steps: int


def ingest_alert(state: State) -> dict:
    alert = state["alert"]
    return {
        "messages": [HumanMessage(content=f"Alert fired:\n{json.dumps(alert, indent=2)}")],
        "steps": 0,
    }


def agent_gather(state: State) -> dict:
    model = build_chat_model("gather").bind_tools(READ_ONLY_TOOLS)
    response = model.invoke([SystemMessage(content=GATHER_SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [response], "steps": state["steps"] + 1}


def should_continue_gather(state: State) -> Literal["tools", "hypothesize"]:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None) and state["steps"] < MAX_GATHER_STEPS:
        return "tools"
    return "hypothesize"


def hypothesize(state: State) -> dict:
    model = build_chat_model("hypothesize")
    # Some providers (Claude via OpenRouter, notably) reject a request whose
    # message list ends on an assistant turn -- which it always does here,
    # since the gather loop's last message is the model's own "no more
    # tool calls" reply. A trailing, ephemeral HumanMessage keeps every
    # provider happy without polluting state["messages"] (only `response`
    # is persisted below).
    messages = [
        SystemMessage(content=HYPOTHESIZE_SYSTEM_PROMPT),
        *state["messages"],
        HumanMessage(content="Return the hypothesis JSON now."),
    ]
    response = model.invoke(messages)
    payload = _parse_json(response.content, {"root_cause": "unknown", "confidence": "Low"})
    return {
        "messages": [response],
        "hypothesis": payload.get("root_cause", "unknown"),
        "confidence": payload.get("confidence", "Low"),
    }


def propose_action(state: State) -> dict:
    model = build_chat_model("propose_action")
    # Same trailing-HumanMessage fix as hypothesize() above, same reason:
    # state["messages"] ends on the hypothesize node's own AIMessage.
    messages = [
        SystemMessage(content=PROPOSE_ACTION_SYSTEM_PROMPT),
        *state["messages"],
        HumanMessage(content="Return the action JSON now."),
    ]
    response = model.invoke(messages)
    default = {
        "name": "collect_more_data",
        "args": {},
        "description": "could not parse a proposed action",
        "dangerous": False,
    }
    payload = _parse_json(response.content, default)
    return {"messages": [response], "proposed_action": payload}


def human_review(state: State) -> dict:
    action = state["proposed_action"] or {}
    if not action.get("dangerous"):
        return {"human_decision": "auto_approved_safe_action"}
    decision = interrupt(
        {
            "question": "Approve this action?",
            "action": action,
            "hypothesis": state.get("hypothesis"),
            "confidence": state.get("confidence"),
        }
    )
    return {"human_decision": decision}


def act(state: State) -> dict:
    action = state["proposed_action"] or {}
    decision = state.get("human_decision")
    if decision not in ("approved", "auto_approved_safe_action"):
        return {"action_result": f"not executed (decision={decision})"}
    # Dry run only. This project never touches real infrastructure.
    return {"action_result": f"dry-run executed: {action.get('name')}({action.get('args')})"}


def report(state: State) -> dict:
    lines = [
        f"Alert: {state['alert'].get('annotations', {}).get('summary', '(no summary)')}",
        f"Root cause: {state.get('hypothesis')} (confidence: {state.get('confidence')})",
        f"Proposed action: {state.get('proposed_action')}",
        f"Human decision: {state.get('human_decision')}",
        f"Result: {state.get('action_result')}",
    ]
    return {"final_report": "\n".join(lines)}


def _parse_json(text: str, default: dict) -> dict:
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else default
    except (json.JSONDecodeError, TypeError):
        return default


def build_graph(checkpointer=None):
    graph = StateGraph(State)
    graph.add_node("ingest", ingest_alert)
    graph.add_node("agent", agent_gather)
    graph.add_node("tools", ToolNode(READ_ONLY_TOOLS))
    graph.add_node("hypothesize", hypothesize)
    graph.add_node("propose_action", propose_action)
    graph.add_node("human_review", human_review)
    graph.add_node("act", act)
    graph.add_node("report", report)

    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "agent")
    graph.add_conditional_edges("agent", should_continue_gather, {"tools": "tools", "hypothesize": "hypothesize"})
    graph.add_edge("tools", "agent")
    graph.add_edge("hypothesize", "propose_action")
    graph.add_edge("propose_action", "human_review")
    graph.add_edge("human_review", "act")
    graph.add_edge("act", "report")
    graph.add_edge("report", END)

    return graph.compile(checkpointer=checkpointer)
