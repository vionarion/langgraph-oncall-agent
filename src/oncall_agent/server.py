"""A tiny always-on demo wrapper around the graph: POST an alert fixture,
get back a diagnosis/report, or a pending-approval action if the proposed
remediation is dangerous. No interactive input() -- approval is a second
HTTP call. Uses the no-key ScriptedChatModel by default (see model.py), so
this costs no API calls while idle or demoed."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel

from oncall_agent import fixtures
from oncall_agent.graph import build_graph
from oncall_agent.tools import set_active_scenario
from oncall_agent.tracing import get_callbacks

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "checkpoints.sqlite"

app = FastAPI(title="langgraph-oncall-agent demo")
_checkpointer_cm = SqliteSaver.from_conn_string(str(DB_PATH))
_checkpointer = None


def _get_checkpointer():
    global _checkpointer
    if _checkpointer is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        _checkpointer = _checkpointer_cm.__enter__()
    return _checkpointer


class ResumeRequest(BaseModel):
    decision: str  # "approved" or "rejected"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/scenarios")
def scenarios():
    return sorted(fixtures.load_all().keys())


@app.post("/incident/{scenario_id}")
def run_incident(scenario_id: str):
    try:
        scenario = fixtures.load(scenario_id)
    except KeyError:
        raise HTTPException(404, f"unknown scenario {scenario_id!r}; see /scenarios")

    set_active_scenario(scenario)
    graph = build_graph(checkpointer=_get_checkpointer())
    config = {"configurable": {"thread_id": scenario_id}, "callbacks": get_callbacks()}
    result = graph.invoke({"alert": scenario["alert"]}, config=config)

    if result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        return {"status": "pending_approval", "thread_id": scenario_id, "action": payload}
    return {"status": "done", "thread_id": scenario_id, "report": result["final_report"]}


@app.post("/incident/{scenario_id}/resume")
def resume_incident(scenario_id: str, body: ResumeRequest):
    if body.decision not in ("approved", "rejected"):
        raise HTTPException(400, "decision must be 'approved' or 'rejected'")
    scenario = fixtures.load(scenario_id)
    set_active_scenario(scenario)
    graph = build_graph(checkpointer=_get_checkpointer())
    config = {"configurable": {"thread_id": scenario_id}, "callbacks": get_callbacks()}
    result = graph.invoke(Command(resume=body.decision), config=config)
    return {"status": "done", "thread_id": scenario_id, "report": result["final_report"]}
