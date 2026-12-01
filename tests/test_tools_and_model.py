from __future__ import annotations

from oncall_agent import fixtures
from oncall_agent.model import match_scenario
from oncall_agent.tools import get_configmap, get_pod_logs, get_pod_status, set_active_scenario


def test_match_scenario_finds_every_fixture_from_its_own_data():
    for scenario_id, scenario in fixtures.load_all().items():
        text = "\n".join(
            [
                str(scenario.get("pod_status")),
                "\n".join(scenario.get("logs") or []),
                str(scenario.get("metrics")),
                str(scenario.get("service_endpoints")),
            ]
        )
        assert match_scenario(text) == scenario_id, f"fixture {scenario_id} did not self-match"


def test_match_scenario_returns_none_for_unrelated_text():
    assert match_scenario("everything is fine, nothing to see here") is None


def test_pod_tools_are_scoped_to_the_active_scenario():
    set_active_scenario(fixtures.load("oomkill"))

    status = get_pod_status.invoke({"pod": "memory-hog"})
    assert status["last_state"]["reason"] == "OOMKilled"

    logs = get_pod_logs.invoke({"pod": "memory-hog", "tail_lines": 20})
    assert any("oom" in line.lower() for line in logs)

    other_pod = get_pod_status.invoke({"pod": "some-other-pod"})
    assert other_pod.get("error") == "not found"


def test_get_configmap_reports_missing_configmap():
    set_active_scenario(fixtures.load("missing-configmap"))
    cm = get_configmap.invoke({"name": "notifier-settings", "namespace": "incident-lab"})
    assert cm["exists"] is False
