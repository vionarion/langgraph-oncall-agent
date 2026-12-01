"""Synthetic read-only incident data, one record per scenario.

These are not pulled from a live cluster: they are fixtures shaped like the
output of read-only ops tools (pod logs, pod status, service endpoints, node
status, metrics). The scenario categories mirror ~/work/incident-agent's
scenarios/ (same alert shapes), reimplemented here as static data because
this project has no live Kubernetes cluster to query.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_DIR = Path(__file__).parent


def load_all() -> dict[str, dict[str, Any]]:
    scenarios: dict[str, dict[str, Any]] = {}
    for path in sorted(_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        scenarios[data["id"]] = data
    return scenarios


def load(scenario_id: str) -> dict[str, Any]:
    path = _DIR / f"{scenario_id}.json"
    return json.loads(path.read_text())
