"""Read-only diagnostic tools bound to the LLM in the gather-data step.

Backed by static fixtures (see fixtures/__init__.py) rather than a live
cluster or the devops-mcp server: there is no Kubernetes cluster reachable
from this project, and devops-mcp only ships as a compiled binary without
source to wire up here. The tool surface (pod status, logs, metrics, node
status, service endpoints, configmaps) mirrors what a real read-only MCP
ops server would expose, so swapping the fixture lookup for an MCP client
call is a localized change (see README limitations).
"""
from __future__ import annotations

from typing import Annotated

from langchain_core.tools import tool

from oncall_agent import fixtures

_CURRENT_SCENARIO: dict | None = None


def set_active_scenario(scenario: dict) -> None:
    """Called by the graph before each run so the stub tools know which fixture to answer from."""
    global _CURRENT_SCENARIO
    _CURRENT_SCENARIO = scenario


def _scenario() -> dict:
    if _CURRENT_SCENARIO is None:
        raise RuntimeError("no active scenario; call set_active_scenario() first")
    return _CURRENT_SCENARIO


@tool
def get_pod_status(pod: Annotated[str, "pod name"]) -> dict:
    """Return the current phase, restart count and last termination state for a pod."""
    status = _scenario().get("pod_status")
    if status and status["pod"] == pod:
        return status
    return {"pod": pod, "error": "not found"}


@tool
def get_pod_logs(pod: Annotated[str, "pod name"], tail_lines: Annotated[int, "how many recent lines"] = 20) -> list[str]:
    """Return the most recent log lines for a pod."""
    logs = _scenario().get("logs") or []
    pod_status = _scenario().get("pod_status") or {}
    if pod_status.get("pod") != pod:
        return []
    return logs[-tail_lines:]


@tool
def get_pod_metrics(pod: Annotated[str, "pod name"]) -> dict:
    """Return current memory/CPU usage and limits for a pod."""
    metrics = _scenario().get("metrics")
    if metrics is None:
        return {"pod": pod, "error": "no metrics available"}
    return {"pod": pod, **metrics}


@tool
def get_node_status(node: Annotated[str, "node name"]) -> dict:
    """Return disk/resource pressure conditions for a node."""
    status = _scenario().get("node_status")
    if status is None:
        return {"node": node, "error": "not found"}
    return status


@tool
def get_service_endpoints(service: Annotated[str, "service name"]) -> dict:
    """Return the list of ready endpoints behind a Kubernetes service."""
    status = _scenario().get("service_endpoints")
    if status is None:
        return {"service": service, "error": "not found"}
    return status


@tool
def get_configmap(name: Annotated[str, "configmap name"], namespace: Annotated[str, "namespace"]) -> dict:
    """Check whether a ConfigMap exists and return its metadata (not its contents)."""
    cm = _scenario().get("configmap")
    if cm is None:
        return {"name": name, "namespace": namespace, "exists": True, "note": "no data recorded, assumed present"}
    return cm


READ_ONLY_TOOLS = [
    get_pod_status,
    get_pod_logs,
    get_pod_metrics,
    get_node_status,
    get_service_endpoints,
    get_configmap,
]


__all__ = ["READ_ONLY_TOOLS", "set_active_scenario", "fixtures"]
