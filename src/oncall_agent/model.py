"""Chat model wiring: a real provider via langchain's OpenAI-compatible client,
or a deterministic fake for tests and the no-key eval run.

Real provider selection is entirely through environment variables so no
provider name or key ever has to be written into code:

  MODEL_PROVIDER=openai_compatible   # only mode implemented; DeepSeek, Z.ai
                                      # GLM and most others speak this API
  MODEL_BASE_URL=https://api.deepseek.com/v1
  MODEL_NAME=deepseek-chat
  MODEL_API_KEY_ENV=DEEPSEEK_API_KEY  # name of the env var holding the key;
                                      # the key itself is read at call time,
                                      # never logged or copied anywhere

If MODEL_PROVIDER is unset, build_chat_model() returns the ScriptedChatModel
fake below -- no network, no key required.
"""
from __future__ import annotations

import os
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from oncall_agent import fixtures


def _cpu_throttled(text: str) -> bool:
    m = re.search(r"cpu_throttled_pct['\"]?\s*[:=]\s*(\d+)", text)
    return bool(m) and int(m.group(1)) > 50


def _no_endpoints(text: str) -> bool:
    # tool output may be JSON ('"endpoints": []') or a Python repr
    # ("'endpoints': []") depending on how it was logged/serialized.
    return bool(re.search(r"endpoints[\"']?\s*:\s*\[\s*\]", text))


# (scenario_id, matcher) -- matcher(text) -> bool, checked against the
# flattened conversation (alert + tool results seen so far).
TRIGGERS: list[tuple[str, Any]] = [
    ("oomkill", lambda t: "OOMKilled" in t),
    ("crashloop-bad-config", lambda t: "DB_POOL_SIZE" in t),
    ("image-pull-error", lambda t: "ImagePullBackOff" in t),
    ("failing-probe", lambda t: "Readiness probe failed" in t),
    ("disk-pressure-eviction", lambda t: "DiskPressure" in t),
    ("cpu-throttle-latency", _cpu_throttled),
    ("pending-unschedulable", lambda t: "FailedScheduling" in t),
    ("missing-configmap", lambda t: "CreateContainerConfigError" in t),
    ("service-no-endpoints", _no_endpoints),
]


def match_scenario(text: str) -> str | None:
    """Pattern-match fixture substrings already present in tool output / logs.

    Returns None if nothing matched -- e.g. because the graph never called
    the right tool, or called it with the wrong argument, so the evidence
    never made it into the conversation.
    """
    for scenario_id, matcher in TRIGGERS:
        if matcher(text):
            return scenario_id
    return None


def _flatten(messages: list[BaseMessage]) -> str:
    parts = []
    for m in messages:
        content = m.content
        if isinstance(content, list):
            content = " ".join(str(c) for c in content)
        parts.append(str(content))
        for call in getattr(m, "tool_calls", None) or []:
            parts.append(str(call))
    return "\n".join(parts)


def _pod_name(text: str) -> str:
    m = re.search(r'"pod":\s*"([^"]+)"', text)
    return m.group(1) if m else "unknown-pod"


def _node_name(text: str) -> str:
    m = re.search(r'"node":\s*"([^"]+)"', text)
    return m.group(1) if m else "unknown-node"


def _service_name(text: str) -> str:
    m = re.search(r'"service":\s*"([^"]+)"', text)
    return m.group(1) if m else "unknown-service"


class ScriptedChatModel(BaseChatModel):
    """Deterministic stand-in for a real LLM. No network calls, no API key.

    Which graph node is calling it is fixed at construction time (`mode`),
    not guessed from the prompt -- but within a mode it only "knows" what
    the conversation actually contains. If the gather step never calls a
    tool, or calls it with the wrong pod name, the matching substring the
    hypothesize/propose_action modes look for will be missing, and the
    answer degrades to "unknown" / Low confidence instead of silently
    guessing right. That is what makes the eval script against this fake
    model meaningful: it checks the graph's wiring, not an LLM's reasoning.
    """

    mode: str = "gather"

    @property
    def _llm_type(self) -> str:  # noqa: D102 (langchain interface)
        return "scripted-fake"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        # The fake model decides its own tool_calls in _gather_turn below,
        # ignoring the actual tool schemas -- so binding is a no-op.
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = _flatten(messages)

        if self.mode == "gather":
            message = self._gather_turn(messages, text)
        elif self.mode == "hypothesize":
            message = self._hypothesize_turn(text)
        elif self.mode == "propose_action":
            message = self._propose_action_turn(text)
        else:
            raise ValueError(f"unknown mode: {self.mode!r}")

        return ChatResult(generations=[ChatGeneration(message=message)])

    def _gather_turn(self, messages: list[BaseMessage], text: str) -> AIMessage:
        already_gathered = any(isinstance(m, ToolMessage) for m in messages)
        if already_gathered:
            return AIMessage(content="Data collected, moving to diagnosis.", tool_calls=[])

        pod, node, service = _pod_name(text), _node_name(text), _service_name(text)
        calls = [
            {"name": "get_pod_status", "args": {"pod": pod}, "id": "call_status"},
            {"name": "get_pod_logs", "args": {"pod": pod, "tail_lines": 20}, "id": "call_logs"},
            {"name": "get_pod_metrics", "args": {"pod": pod}, "id": "call_metrics"},
            {"name": "get_node_status", "args": {"node": node}, "id": "call_node"},
            {"name": "get_service_endpoints", "args": {"service": service}, "id": "call_svc"},
            {"name": "get_configmap", "args": {"name": "unknown", "namespace": "incident-lab"}, "id": "call_cm"},
        ]
        return AIMessage(content="", tool_calls=calls)

    def _hypothesize_turn(self, text: str) -> AIMessage:
        scenario_id = match_scenario(text)
        if scenario_id is None:
            payload = {"root_cause": "unknown", "confidence": "Low"}
        else:
            keywords = fixtures.load(scenario_id)["root_cause_keywords"]
            payload = {"root_cause": keywords[0], "confidence": "High"}
        return AIMessage(content=_to_json(payload))

    def _propose_action_turn(self, text: str) -> AIMessage:
        scenario_id = match_scenario(text)
        if scenario_id is None:
            payload = {
                "name": "collect_more_data",
                "args": {},
                "description": "Root cause unclear; gather more diagnostics before acting",
                "dangerous": False,
            }
        else:
            payload = fixtures.load(scenario_id)["action"]
        return AIMessage(content=_to_json(payload))


def _to_json(payload: dict) -> str:
    import json

    return json.dumps(payload)


def build_chat_model(mode: str) -> BaseChatModel:
    provider = os.environ.get("MODEL_PROVIDER")
    if not provider:
        return ScriptedChatModel(mode=mode)
    if provider != "openai_compatible":
        raise ValueError(f"unsupported MODEL_PROVIDER: {provider!r} (only 'openai_compatible' is implemented)")

    from langchain_openai import ChatOpenAI

    base_url = os.environ["MODEL_BASE_URL"]
    model_name = os.environ["MODEL_NAME"]
    api_key_env = os.environ.get("MODEL_API_KEY_ENV", "")
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if not api_key:
        raise RuntimeError(f"MODEL_API_KEY_ENV={api_key_env!r} is not set or empty; refusing to call {base_url}")
    return ChatOpenAI(base_url=base_url, model=model_name, api_key=api_key, temperature=0)
