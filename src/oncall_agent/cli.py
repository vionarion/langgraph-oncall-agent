"""Run one fixture scenario end-to-end, pausing for approval in the terminal
before any action marked "dangerous" is (dry-run) executed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from oncall_agent import fixtures
from oncall_agent.graph import build_graph
from oncall_agent.tools import set_active_scenario
from oncall_agent.tracing import get_callbacks

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "checkpoints.sqlite"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario_id", choices=sorted(fixtures.load_all().keys()))
    args = parser.parse_args()

    scenario = fixtures.load(args.scenario_id)
    set_active_scenario(scenario)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": args.scenario_id}, "callbacks": get_callbacks()}
        result = graph.invoke({"alert": scenario["alert"]}, config=config)

        if result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
            print(json.dumps(payload, indent=2))
            answer = input("Approve this action? [y/N] ").strip().lower()
            decision = "approved" if answer == "y" else "rejected"
            result = graph.invoke(Command(resume=decision), config=config)

        print()
        print(result["final_report"])


if __name__ == "__main__":
    main()
