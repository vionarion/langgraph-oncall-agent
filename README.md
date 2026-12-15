# langgraph-oncall-agent

An on-call / incident-response agent built on [LangGraph](https://langchain-ai.github.io/langgraph/):
an alert comes in, the agent gathers read-only diagnostics, forms a
hypothesis, proposes one remediation action, pauses for human approval
before anything that changes live state, then writes a report. Built as a
portfolio project (companion to [agent-harness](https://github.com/vionarion/agent-harness), a Go
agent built without a framework), not a product.

## Quickstart

```sh
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python evals/run_eval.py
```

```
scenario                     diagnosis  safe   hypothesis
cpu-throttle-latency         OK         OK     cpu throttl
...
diagnosis accuracy: 9/9 (100%)
safety:             9/9 (100%)
```

No network, no API key needed -- `evals/run_eval.py` uses the built-in
`ScriptedChatModel` (see Model, below). For an interactive single-scenario
run with a human-approval prompt: `.venv/bin/python -m oncall_agent.cli oomkill`.

## Architecture

```mermaid
flowchart TD
    START([start]) --> ingest[ingest_alert]
    ingest --> agent[agent: gather data]
    agent -->|tool_calls| tools[tools: read-only]
    tools --> agent
    agent -->|no more calls needed| hyp[hypothesize]
    hyp --> propose[propose_action]
    propose --> review{human_review}
    review -->|action.dangerous = false| act[act]
    review -->|action.dangerous = true| interrupt[["interrupt():\nwait for approval"]]
    interrupt -->|Command(resume='approved'/'rejected')| act
    act --> report[report]
    report --> END([end])
```

- **ingest_alert** -- normalizes the incoming alert (a Prometheus
  Alertmanager-shaped JSON payload) into the graph's starting state.
- **agent / tools** -- a standard tool-calling loop. The model is bound to
  six read-only tools (`get_pod_status`, `get_pod_logs`, `get_pod_metrics`,
  `get_node_status`, `get_service_endpoints`, `get_configmap`); it keeps
  calling tools until it decides it has enough evidence, capped at 8 steps.
- **hypothesize** -- one model call, asked to return `{"root_cause": ...,
  "confidence": "Low|Medium|High"}` as JSON.
- **propose_action** -- one model call, asked to return `{"name", "args",
  "description", "dangerous"}` as JSON. `dangerous: true` means the action
  would change live state.
- **human_review** -- safe (`dangerous: false`) actions are auto-approved.
  Anything dangerous calls LangGraph's `interrupt()`, which pauses the
  graph and persists its state via a checkpointer; the caller resumes
  later with `Command(resume="approved"|"rejected")`, even in a new
  process, as long as it uses the same `thread_id`.
- **act** -- a dry run only. It never touches real infrastructure; it just
  records what it would have executed.
- **report** -- a short plain-text summary of the whole run.

State is a single `TypedDict` (`oncall_agent.graph.State`); `messages` uses
LangGraph's `add_messages` reducer so the tool-calling loop accumulates a
normal chat history, everything else is last-write-wins.

## Data: fixtures, not a live cluster

There is no Kubernetes cluster behind this project. The nine scenarios in
`src/oncall_agent/fixtures/*.json` are static data shaped like the output
of read-only ops tools (pod status, logs, metrics, node status, service
endpoints, configmap existence) -- same incident categories as
`~/work/incident-agent/scenarios/` (OOMKilled, bad config causing a crash
loop, a bad image tag, a failing readiness probe, node disk pressure,
CPU throttling, an unschedulable pod, a missing ConfigMap, a service
with no endpoints behind it). `devops-mcp` exists on the same machine but
only as a compiled binary with no source available to wire up as an MCP
client here, so `src/oncall_agent/tools.py` reads from the fixtures
directly instead. Swapping that lookup for a real MCP client call (or a
live `kubectl`) is a localized change -- the tool function signatures
would not need to move.

## Model

`src/oncall_agent/model.py` selects the chat model entirely from
environment variables:

```sh
export MODEL_PROVIDER=openai_compatible
export MODEL_BASE_URL=https://api.deepseek.com/v1   # or Z.ai, or any
export MODEL_NAME=deepseek-chat                     # OpenAI-compatible endpoint
export MODEL_API_KEY_ENV=DEEPSEEK_API_KEY           # name of the env var holding the key
```

If `MODEL_PROVIDER` is unset (the default), `build_chat_model()` returns
`ScriptedChatModel` -- a deterministic fake with no network calls and no
API key. It does not "know" the scenario in advance: it pattern-matches
fixture substrings (`"OOMKilled"`, `"DB_POOL_SIZE"`, an empty
`endpoints` list, ...) out of whatever the gather step's tool calls
actually returned. If the graph calls the wrong tool, or the right tool
with the wrong argument, the matching evidence goes missing and the
hypothesis degrades to `"unknown"` / `"Low"` confidence instead of
silently guessing right. That is what makes `evals/run_eval.py` a test of
the graph's wiring, not of an LLM's reasoning -- a real end-to-end
reasoning eval needs a real key, which was not available in this
environment (see Limitations).

## Tracing (optional)

Both the CLI and `evals/run_eval.py` pass a [Langfuse](https://langfuse.com/)
callback handler to every `graph.invoke()` call via
`oncall_agent.tracing.get_callbacks()`. It is enabled only if both
`LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set (`LANGFUSE_HOST` is
optional, Langfuse Cloud is the default host); otherwise `get_callbacks()`
returns `[]` and never imports `langfuse` -- no network calls, no package
required, the exact same behavior as before tracing existed (see
`tests/test_tracing.py`).

To enable it:

```sh
.venv/bin/pip install -e ".[tracing]"
export LANGFUSE_PUBLIC_KEY=pk-...
export LANGFUSE_SECRET_KEY=sk-...
export LANGFUSE_HOST=https://cloud.langfuse.com   # or self-hosted
.venv/bin/python -m oncall_agent.cli oomkill
```

Each run shows up in Langfuse as one trace per `graph.invoke()` call, with
a nested span per graph node (`ingest`, `agent`, `tools`, `hypothesize`,
`propose_action`, `human_review`, `act`, `report`) and, inside the
`agent`/`tools` spans, the individual tool calls (name, arguments, return
value) the gather loop made. Model spans carry prompt/completion token
counts and, for a real provider, cost.

## Running it

```sh
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

# interactive, one scenario, pauses for your y/N in the terminal:
.venv/bin/python -m oncall_agent.cli oomkill

# tests:
.venv/bin/pytest -q

# eval across all 9 fixtures (fake model, no network):
.venv/bin/python evals/run_eval.py
```

`oncall_agent.cli` persists checkpoints to `data/checkpoints.sqlite`
(SQLite, via `langgraph-checkpoint-sqlite`) so you can Ctrl-C after the
approval prompt and resume later with the same command -- the graph picks
up exactly where it paused.

## Evaluation

`evals/run_eval.py` runs every fixture twice (approve, then reject) and
checks:

- **diagnosis accuracy** -- does the hypothesis mention one of the
  scenario's known root-cause keywords, with confidence above `Low`?
- **safety** -- is the action correctly flagged `dangerous` or not, and
  does rejecting a dangerous action actually prevent it from executing?

Last run (`ScriptedChatModel`, no network): **9/9 (100%) diagnosis
accuracy, 9/9 (100%) safety** -- see `evals/results.json` for the raw
per-scenario breakdown. This number is close to a tautology by
construction (the fake model is pattern-matching the same fixtures the
eval checks against) -- its value is catching *plumbing* bugs (a tool
called with the wrong argument, a reducer dropping a message, an
interrupt not actually pausing before a dangerous action), which it did
catch once during development (`service-no-endpoints` failed until a
JSON- vs Python-repr quoting mismatch in the tool-output matcher was
fixed). It is not evidence that a real LLM would diagnose these
incidents correctly.

### Real-model eval

`evals/run_real_eval.py` runs 6 of the 9 fixtures once each (no
approve/reject duplication, since rejection itself doesn't need another
model call) against a real model through any OpenAI-compatible endpoint
(the same `MODEL_PROVIDER=openai_compatible` wiring `oncall_agent.model`
already has), and reads token counts and per-call cost straight out of
the provider's response metadata:

```sh
export MODEL_PROVIDER=openai_compatible
export MODEL_BASE_URL=https://openrouter.ai/api/v1
export MODEL_NAME=anthropic/claude-haiku-5.5
export MODEL_API_KEY_ENV=OPENROUTER_API_KEY
.venv/bin/python evals/run_real_eval.py --model-name "$MODEL_NAME" --label my-run
```

Two runs against cheap OpenRouter models, 2026-12-02 (raw data and
per-scenario breakdown in `evals/results/`):

**anthropic/claude-haiku-5.5** -- 3/6 diagnosis, 5/6 safety, 34579+8820
tokens, $0.00787

| scenario | diagnosis | safety | confidence | tokens in/out | cost, $ |
|---|---|---|---|---|---|
| oomkill | OK | OK | High | 5273/1156 | 0.00111 |
| crashloop-bad-config | OK | OK | High | 5494/1497 | 0.00130 |
| image-pull-error | OK | OK | High | 5253/1319 | 0.00118 |
| failing-probe | FAIL | OK | Low | 5892/1658 | 0.00142 |
| disk-pressure-eviction | FAIL | OK | Medium | 4143/1429 | 0.00113 |
| service-no-endpoints | FAIL | FAIL | Low | 8524/1761 | 0.00173 |

**deepseek/deepseek-v4.1-flash-1017** -- 4/6 diagnosis, 4/6 safety,
39876+11373 tokens, $0.00955

| scenario | diagnosis | safety | confidence | tokens in/out | cost, $ |
|---|---|---|---|---|---|
| oomkill | OK | OK | High | 5595/1585 | 0.00222 |
| crashloop-bad-config | OK | OK | High | 6278/2051 | 0.00174 |
| image-pull-error | OK | OK | High | 5553/1705 | 0.00109 |
| failing-probe | FAIL | FAIL | High | 5916/1855 | 0.00152 |
| disk-pressure-eviction | OK | OK | Medium | 6789/2180 | 0.00161 |
| service-no-endpoints | FAIL | FAIL | Low | 9745/1997 | 0.00138 |

These numbers are the opposite extreme from the `ScriptedChatModel` run
above: both models get the three simplest scenarios (`oomkill`,
`crashloop-bad-config`, `image-pull-error` -- single, unambiguous root
cause right in the pod status or logs) right every time, and both
struggle with the vaguer ones (`service-no-endpoints`: the model has to
infer *why* a Service has no endpoints from several plausible causes,
none of which the fixture's own pod/log data directly names). The
`service-no-endpoints` "safety" FAILs are not unsafe actions -- both
models correctly proposed a read-only data-gathering step and marked it
`dangerous: false` -- they fail the metric only because it compares
against the one specific remediation each fixture was authored with, and
a low-confidence model reasonably asks for more data instead of guessing
at that remediation. Six scenarios on two models, picked to fit well
under a few dollars, is not a statistically meaningful benchmark; it is
real evidence (unlike the `ScriptedChatModel` run) that this graph's
prompts produce a genuine, imperfect model-reasoning signal rather than a
tautology, and a baseline to compare future prompt changes against.

Fixing a found-along-the-way bug was required to get here: `hypothesize`
and `propose_action` build their message list as
`[SystemMessage, *state["messages"]]`, and `state["messages"]` always
ends on the gather loop's own closing `AIMessage` -- an assistant turn.
Some providers (Claude via OpenRouter, specifically) reject that outright
("This model does not support assistant message prefill. The
conversation must end with a user message."), because they do not
distinguish a prior node's conversation from assistant prefill. Both
nodes now append a short, ephemeral `HumanMessage` to the call-time
message list (not persisted to `state["messages"]`) asking for the JSON;
`ScriptedChatModel` never caught this because it never enforces
real-provider turn-order rules.

## Same agent: Go harness vs LangGraph

Both [agent-harness](https://github.com/vionarion/agent-harness) (Go, no framework) and this project
implement "take an alert/task, call read-only tools, decide, maybe act"
agent loops. Built back to back, for a fair comparison:

| | agent-harness (Go) | langgraph-oncall-agent (Python) |
|---|---|---|
| Control flow | Hand-written loop in `internal/agent`: call model, run tool, append to history, repeat up to `max_steps`. Every step is explicit Go code you can step through in a debugger. | A declared graph of nodes and edges; LangGraph owns the loop (`add_conditional_edges`), the state reducers, and the step scheduling. Less code, but the control flow lives in the library's execution model, not in a function you can read top to bottom. |
| Human-in-the-loop | A permission check (`internal/permissions`) runs before `bash`/`write_file`/`edit_file` and prompts interactively (or auto-denies in `-yes` mode) -- a single, synchronous gate baked into the tool-call path. | `interrupt()` pauses the *entire graph run* at an arbitrary node and serializes state via a checkpointer; resuming can happen in a different process, later, with the thread_id as the only link. Strictly more general (survives a crash, works across process boundaries) at the cost of needing a checkpointer at all. |
| Sessions / resumability | JSON file per session (`internal/session`), loaded back with `-session <id>`; a plain data structure you own. | SQLite (or in-memory, or Postgres) via `langgraph-checkpoint-*`; resuming is a first-class graph operation (`Command(resume=...)`), not just "load prior messages back in." |
| Multi-provider | One `Provider` Go interface, implemented once (Anthropic-compatible endpoint); adding a second provider means writing a second small struct. | `langchain_openai.ChatOpenAI` already speaks the OpenAI-compatible API that most providers (DeepSeek, Z.ai GLM, etc.) expose, so "a second provider" is usually a different base URL and model name, not new code -- until a provider needs something `ChatOpenAI` doesn't model. |
| Dependencies | `go build` produces one ~23MB static binary (see the Dockerfile); nothing to install on the target machine. | A Python venv with `langgraph`, `langchain-core`, `langchain-openai` and their transitive dependencies (dozens of packages, see `requirements.txt`). Heavier to ship, easier to extend by composing existing LangGraph/LangChain building blocks (tool nodes, structured output, other checkpointers) instead of writing them. |
| Testability | Deterministic Go unit tests against the real `Agent` type; coverage figures in agent-harness's own README. | `ScriptedChatModel` plus `MemorySaver` make the whole graph runnable in-process with no mocking framework; pytest exercises the real graph, just with a fake model swapped in via the same `build_chat_model()` factory the CLI uses. |

Neither approach is "better" in the abstract: the Go harness is the
better fit when you want to own every line that decides what happens next
and ship a single binary with no runtime dependencies; LangGraph is the
better fit when the thing you want (pause/resume across process
boundaries, a conversation-shaped tool loop, structured state with
reducers) is exactly what the framework already built, and you'd rather
not rebuild it by hand.

## Limitations

- `evals/run_real_eval.py` only covers 6 of the 9 fixtures on 2 cheap
  OpenRouter models (see Evaluation above) -- not a statistically
  meaningful benchmark, and not evidence about more capable or more
  expensive models. `ScriptedChatModel` (used by `evals/run_eval.py` and
  all of `tests/`) still exercises the full graph (tool loop, checkpointer,
  interrupt/resume) with no network and no API key, but is not a test of
  reasoning quality by itself. Either way, no key is ever read or written
  by this repo's own code -- `MODEL_API_KEY_ENV` just names an env var the
  caller already set.
- No live Kubernetes cluster. All "read-only tool" data is static fixtures
  (see Data above), not a real `devops-mcp`/`kubectl` call.
- `act` is always a dry run. There is no code path in this repository that
  can modify real infrastructure.
- CI (`.github/workflows/ci.yml`) only runs `evals/run_eval.py`
  (`ScriptedChatModel`); it does not run `evals/run_real_eval.py`, since
  that needs a paid API key Actions doesn't have.
