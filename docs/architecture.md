# Architecture

![Architecture diagram](architecture.png)

The diagram is generated from the Mermaid source below. To change it, edit
`docs/architecture.mmd`, then re-render with
`mmdc -i docs/architecture.mmd -o docs/architecture.png -w 1600 -b white`
(or paste the source into https://mermaid.live).

## Components

| Module | Responsibility |
|---|---|
| `app.py` / `main.py` | Streamlit UI and CLI. Both only consume the orchestrator's event stream. |
| `agent/orchestrator.py` | The loop. Enforces iteration and retry limits, sends results and typed errors back to the model. |
| `agent/llm_client.py` | Gemini via the Google Gen AI SDK. Manual function calling: the SDK returns the call, our code executes it. |
| `agent/planner.py` | Validates the goal, the model's plan JSON and plan revisions. Invalid output is rejected, never guessed. |
| `agent/executor.py` | Validates a chosen tool call, runs it, returns data or a typed `ToolError`. |
| `agent/state.py` | Plan steps, tools used, completed and failed tasks, URLs seen in tool results. |
| `tools/*` | `web_search` (Tavily), `read_webpage` (requests + BeautifulSoup), `calculate` (AST), `generate_report`. |
| `utils/fault_injection.py` | Test-mode latch: one simulated search timeout, then disarmed. |
| `utils/logger.py` | Timestamped execution log with secret redaction. |
| `utils/presentation.py` | UI event reducer and HTML escaping (unit tested). |

## Who decides what

* **The model decides**: the plan, which tool to call next, the tool arguments, whether to retry,
  switch tools, revise the plan or finish, and the report text.
* **The code decides**: input validation, timeouts, the iteration cap, the per-tool retry cap,
  which URLs count as verified sources, and what happens when the model fails or never reports.

## Source


```mermaid
flowchart TD
    U["User goal<br/>(Streamlit app.py or CLI main.py)"] --> V["Goal validation<br/>planner.validate_goal"]
    V -- invalid --> X1["Error shown, run ends: failed"]
    V --> P["Goal understanding and planning<br/>Gemini returns JSON plan"]
    P --> VP["Plan validation<br/>planner.validate_plan"]
    VP -- invalid or LLM down --> TR
    VP --> SHOW["Plan shown to user<br/>objective, steps, tool reasons, status"]
    SHOW --> LOOP

    subgraph LOOP["Orchestrator loop (limit: MAX_AGENT_ITERATIONS)"]
        direction TB
        A["LLM agent: next_action<br/>Gemini native function calling"] --> D{"Model decision"}
        D -- "update_plan" --> RP["Replan: validate and show revised plan"]
        RP --> A
        D -- "unknown tool or none" --> NUDGE["Reject or nudge once<br/>error sent back to LLM"]
        NUDGE --> A
        D -- "research tool" --> EX["Executor validates input and runs tool"]
        EX --> OK{"Result"}
        OK -- success --> OBS["Tool result returned to LLM<br/>LLM evaluates: continue, retry,<br/>replan, other tool, or finish"]
        OBS --> A
        OK -- "ToolError (typed)" --> REC["Recovery: error_type, attempt,<br/>retries_remaining sent to LLM"]
        REC --> CAP{"Retries left for this tool?"}
        CAP -- yes --> A
        CAP -- "no: tool blocked" --> A
    end

    subgraph TOOLS["Tools"]
        T1["web_search<br/>Tavily API"]
        T2["read_webpage<br/>requests + BeautifulSoup"]
        T3["calculate<br/>restricted AST, no eval"]
        T4["generate_report<br/>Markdown + JSON"]
    end
    EX --- T1
    EX --- T2
    EX --- T3
    D -- "generate_report" --> T4
    FI["FaultInjector (test mode only)<br/>one simulated search timeout"] -.-> T1

    LOOP -- "iteration limit or LLM failure" --> TR["Trace report<br/>only captured tool summaries,<br/>failures listed honestly"]
    T4 --> R["Final report<br/>sources checked against tool results"]
    TR --> R
    R --> OUT["outputs/ report .md and .json<br/>download buttons, execution log in logs/"]
```
