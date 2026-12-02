# Design decisions

**Problem.** Turn one natural-language goal into a sourced research report without a fixed script.
I chose research because it genuinely needs several tools, current data, and recovery from messy
failures (timeouts, empty results, dead pages), which is the point of an agent.

**Architecture.** A small custom Python loop, not a framework. The loop is about 400 lines, so every
step can be explained: the model proposes one action, `Executor` runs it, the result or typed error
goes back to the model. I did not use LangGraph because the control flow is one loop with a few
branches, and a graph library would add concepts without adding capability.

**Stack.** Gemini (`google-genai`) with native function calling; Tavily for search because it returns
titles, URLs and snippets in one call; requests + BeautifulSoup for pages; Streamlit for the UI;
pytest for tests. Keys come from `.env` only.

**Why an LLM.** Goals vary, so the plan, tool choice, query wording, "is this enough evidence?" and
the report all need judgment. Nothing is scripted: the planner prompt names the tools as hints, and
the model chooses the call each turn. Calculator use is optional and the model skips it for most goals.

**Autonomous tool selection.** Each turn the model sees the goal, plan and all prior results, and
must return exactly one function call with a one-sentence reason. That reason is what the UI shows as
the planning trace; private reasoning is never requested or displayed. It can also call `update_plan`.

**Failure handling.** Every tool raises a typed `ToolError` (timeout, network, invalid input, empty
results, HTTP error, API error, validation, LLM failure). The orchestrator sends the type, attempt
number and `retries_remaining` back to the model, which retries, rephrases or switches tool. After
`MAX_TOOL_RETRIES` failures the tool is blocked and the model must change course. If the model fails or
the iteration cap is hit, a report is built only from captured tool summaries and lists what failed.
Citations not found in tool results are moved to an "unverified" list. `--demo-failure` arms a
one-shot simulated search timeout so this path can be shown on demand.

**Limitations.** The reader cannot run JavaScript or read PDFs; SSRF protection checks hostnames
only, not DNS results; only the first tool call in a turn is executed; report quality depends on
Gemini and Tavily; only the first 6000 characters of a page reach the model; no persistent memory.

**With more time.** Parallel tool calls, PDF support, claim-to-source verification in the report,
streaming model output, a result cache, cost/token tracking, and an evaluation set of goals with
scored reports.
