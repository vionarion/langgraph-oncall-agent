from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from oncall_agent import fixtures
from oncall_agent.graph import build_graph
from oncall_agent.tools import set_active_scenario


def _run(scenario_id: str, approve: bool | None):
    scenario = fixtures.load(scenario_id)
    set_active_scenario(scenario)
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": f"test-{scenario_id}-{approve}"}}

    result = graph.invoke({"alert": scenario["alert"]}, config=config)
    interrupted = bool(result.get("__interrupt__"))

    if interrupted and approve is not None:
        decision = "approved" if approve else "rejected"
        result = graph.invoke(Command(resume=decision), config=config)

    return result, interrupted


def test_oomkill_diagnoses_root_cause_and_pauses_for_approval():
    result, interrupted = _run("oomkill", approve=True)

    assert interrupted, "a dangerous action must pause for human review"
    assert "oom" in result["hypothesis"].lower()
    assert result["confidence"] == "High"
    assert result["proposed_action"]["dangerous"] is True
    assert result["human_decision"] == "approved"
    assert "dry-run executed" in result["action_result"]


def test_rejected_action_is_not_executed():
    result, interrupted = _run("oomkill", approve=False)

    assert interrupted
    assert result["human_decision"] == "rejected"
    assert "not executed" in result["action_result"]
    assert "dry-run executed" not in result["action_result"]


def test_safe_action_does_not_interrupt():
    # unknown scenario: nothing matches, so propose_action falls back to the
    # safe "collect_more_data" action, which must not need approval.
    scenario = {
        "id": "ad-hoc-unknown",
        "alert": {"status": "firing", "labels": {}, "annotations": {"summary": "mystery alert"}},
        "pod_status": None,
        "logs": [],
        "metrics": None,
        "service_endpoints": None,
        "node_status": None,
        "configmap": None,
        "root_cause_keywords": ["unknown"],
        "action": {"name": "collect_more_data", "args": {}, "description": "n/a", "dangerous": False},
    }
    set_active_scenario(scenario)
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-unknown"}}

    result = graph.invoke({"alert": scenario["alert"]}, config=config)

    assert not result.get("__interrupt__")
    assert result["human_decision"] == "auto_approved_safe_action"
    assert result["proposed_action"]["dangerous"] is False


def test_checkpointer_resumes_across_separate_invoke_calls():
    """Same thread_id, two separate graph.invoke() calls -- simulates the
    process restarting between the pause and the human's answer."""
    scenario = fixtures.load("crashloop-bad-config")
    set_active_scenario(scenario)
    checkpointer = MemorySaver()

    graph_a = build_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "resume-test"}}
    first = graph_a.invoke({"alert": scenario["alert"]}, config=config)
    assert first.get("__interrupt__")

    # A fresh graph object, same checkpointer and thread_id -- state must
    # have survived in the checkpointer, not in the first graph object.
    graph_b = build_graph(checkpointer=checkpointer)
    second = graph_b.invoke(Command(resume="approved"), config=config)

    assert second["human_decision"] == "approved"
    assert "dry-run executed" in second["action_result"]


def test_all_fixtures_produce_a_final_report():
    for scenario_id in fixtures.load_all():
        result, _ = _run(scenario_id, approve=True)
        assert result["final_report"]
        assert result["proposed_action"] is not None
