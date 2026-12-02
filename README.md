# Autonomous AI Research Agent

An LLM-powered, multi-tool research agent. You give it a goal in plain language; a Gemini model
drafts a plan, chooses which tool to call at each step, evaluates results, recovers from failures,
and writes a structured, sourced report in Markdown and JSON.

Built for the Xiarch Bharat AI Agentic Engineer Intern take-home assignment (via KodNest).

## 1. Problem statement

Research tasks are open-ended: the needed steps depend on the goal, sources fail, searches come back
empty, and pages time out. A fixed script cannot handle that. This project lets a model decide what to
do next while ordinary code enforces limits, validates inputs, and reports failures honestly.

## 2. Objectives

* Accept any natural-language research goal and plan it dynamically.
* Let the LLM choose tools and next actions (no hardcoded task sequence).
* Detect, classify and recover from failures; never fake a result.
* Produce a professional report with real references.
* Be testable offline and demonstrable on demand (induced failure mode).

## 3. Key features

* LLM-generated plan, shown to the user, revisable mid-run (`update_plan`).
* Four tools: web search, webpage reader, calculator, report generator.
* Gemini native function calling; the model chooses one tool per turn and gives a one-line reason.
* Typed errors fed back to the model with retry budget; per-tool retry cap and global iteration cap.
* Honest fallback: if the model fails or the iteration cap is reached, a trace report lists what failed.
* Citation check: URLs not returned by a tool are moved to an "Unverified references" list.
* Streamlit UI with live plan, tool log, error/recovery panel, and Markdown/JSON downloads.
* CLI with `--demo-failure` and `--save-transcript`.
* Secret redaction in logs; calculator uses an AST whitelist (no `eval`); basic SSRF guard in the page reader.

## 4. Technology stack

Python 3.11+ (developed on 3.13) · Google Gemini via `google-genai` · Tavily Search API ·
requests + BeautifulSoup · Streamlit · python-dotenv · pytest. Orchestration is a custom loop
(see `docs/design_decisions.md` for why LangGraph was not used).

## 5. System architecture

![Architecture](docs/architecture.png)

Details and editable Mermaid source: [`docs/architecture.md`](docs/architecture.md).

## 6. Agent execution workflow

1. Validate the goal (non-empty, at most 4000 characters).
2. Gemini returns a JSON plan (objective, information needed, steps with tool hints and reasons); it is validated and displayed.
3. Loop (at most `MAX_AGENT_ITERATIONS` turns): the model sees the goal, plan and all results and returns **one** function call.
4. `Executor` validates the arguments and runs the tool.
5. The result, or a typed error with `attempt` and `retries_remaining`, goes back to the model.
6. The model continues, retries, switches tool, calls `update_plan`, or calls `generate_report`.
7. On the iteration cap, the model is asked once for a partial report; if that fails, a trace report is built from captured tool summaries.
8. Report files are written to `outputs/`; the execution log goes to `logs/`.

## 7. Tools

| Tool | Responsibility | Validation and errors |
|---|---|---|
| `web_search` | Tavily search; returns title, URL, snippet | Query 2-400 chars, 1-5 results; timeout, network, 401/429/5xx, bad JSON, empty results |
| `read_webpage` | Fetch an http(s) page, strip scripts/styles, return text and final URL | Rejects non-http(s) and local/private hosts; timeout, HTTP errors, empty text; output truncated |
| `calculate` | Arithmetic with `+ - * / // % **` and parentheses | AST whitelist, length cap, exponent cap, division by zero; no `eval` |
| `generate_report` | Writes Markdown + JSON with all required sections | Required fields; sources not seen in tool results are flagged as unverified |

Plus `update_plan` (control action, not a research tool).

## 8. Error handling and recovery

| Failure | Detection | What the model is told | Outcome |
|---|---|---|---|
| API timeout / network error | `requests` exceptions mapped to `timeout` / `network` | type, attempt, `retries_remaining` | Retry or switch tool |
| Empty search results | `empty_results` | type + instruction | Rephrase query |
| Inaccessible page | `http_error` (4xx non-recoverable, 5xx recoverable) | type, `recoverable` flag | Choose another source |
| Invalid tool input | `invalid_input` | message | Correct the call |
| Invalid plan / model JSON | `validation` | rejected, not guessed | Planning stops honestly; for `update_plan` the model is told |
| Unknown tool name | `validation` | "Use a declared tool" | Model picks a valid one |
| Retry limit reached | counter per tool | `retries_remaining: 0`, tool blocked | Model must switch or report |
| LLM API failure | `llm_failure` after one transient retry | n/a | Trace report, status `failed` |
| Iteration limit | loop counter | final-report request | Partial report, status `incomplete` |

Failures are shown in the UI, logged, and listed in the final report under "Failed or incomplete tasks".

## 9. Project structure

```
app.py                 Streamlit UI
main.py                CLI
agent/                 orchestrator, planner, executor, llm_client, state, report_generator
tools/                 web_search, webpage_reader, calculator, report_tool
utils/                 config, error_handler, fault_injection, logger, presentation
tests/                 mocked unit tests + live integration tests
docs/                  architecture.md/.mmd/.png, design_decisions.md, compliance_checklist.md, transcripts/
scripts/               capture_transcripts.bat
logs/  outputs/        runtime output (git-ignored)
```

## 10. Prerequisites

* Windows 10/11 (macOS/Linux also work), Python 3.11 or newer (`python --version`).
* A Google Gemini API key: https://aistudio.google.com/apikey (free tier available; check current limits).
* A Tavily API key: https://tavily.com (free tier available; check current limits).
* Git (for GitHub upload).

## 11. Installation (Windows, Command Prompt or PowerShell)

```bat
cd autonomous-ai-research-agent
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

PowerShell blocks activation? Run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
macOS/Linux: `python3 -m venv venv && source venv/bin/activate`.

## 12. API key configuration

```bat
copy .env.example .env
notepad .env
```

Fill in `GEMINI_API_KEY=` and `TAVILY_API_KEY=` (no quotes, no spaces). Save. `.env` is git-ignored;
never paste keys into code, chat or screenshots. Optional limits (iterations, retries, timeouts) are
documented in `.env.example`.

## 13. Run the Streamlit app

```bat
venv\Scripts\activate
streamlit run app.py
```

Open http://localhost:8501. Enter a goal (or click an example), optionally adjust limits in the sidebar,
and press **Start agent**. Tick **Induce one web-search timeout** to demonstrate recovery.

## 14. Run the CLI

```bat
python main.py "Compare Java Spring Boot and Python Django"
python main.py "Research cybersecurity trends" --max-iterations 6
python main.py "Research cybersecurity trends" --save-transcript docs\transcripts\my_run.txt
```

Reports are saved as `outputs\report_<timestamp>.md` and `.json`.

## 15. Run the tests

```bat
pytest
```

Default runs are fully mocked: no network, no keys, no cost. The Gemini-declaration tests are skipped
automatically if `google-genai` is missing. Live tests (real Gemini + Tavily, uses API quota):

```bat
pytest -m integration
```

They skip themselves if keys are not configured.

## 16. Demonstrate the induced failure

```bat
python main.py "Compare Java Spring Boot and Python Django" --demo-failure
```

(or tick the checkbox in the Streamlit sidebar). Expected sequence in the output:

1. `TOOL web_search status=running`
2. `ERROR simulated [timeout]: ... Simulated web-search timeout (test mode). No search request was sent.`
3. `RECOVERY: You may retry this tool or choose a different one.`
4. The model calls `web_search` again; this time a real request succeeds.
5. The run continues to a report, which lists the simulated failure under "Failed or incomplete tasks".

The fault is a one-shot latch in `utils/fault_injection.py`, armed only by `--demo-failure` / the checkbox.
It sends no request and produces no data; nothing simulated is ever used as a research finding.
Whether the model chooses to retry is its own decision; the loop only guarantees it receives the error and a retry budget.

To capture all three transcripts (success, multi-tool, failure recovery) from real runs:

```bat
scripts\capture_transcripts.bat
```

## 17. Example prompts

* Research the latest developments in Artificial Intelligence.
* Compare Java Spring Boot and Python Django for building a REST API.
* Analyze the competitive landscape of NVIDIA in AI hardware.
* Research current cybersecurity trends and prepare a report.
* Find the population of India and Japan and calculate the ratio. (likely to use the calculator)

## 18. Sample outputs

Real transcripts are generated by you with `scripts\capture_transcripts.bat` and saved in
`docs/transcripts/` (they are not pre-written, on purpose). Each report has this structure:

```
# <research objective>
## Summary            ## Main findings        ## Detailed analysis
## Important observations   ## Source references   ## Unverified references
## Tools used        ## Tasks completed      ## Failed or incomplete tasks
## Limitations       ## Final conclusion
```

## 19. Limitations

* Pages needing JavaScript, logins, or PDFs cannot be read.
* SSRF guard checks hostnames/IP literals only, not DNS resolution or redirects.
* The model only sees the first 6000 characters of a page; one tool call is executed per turn.
* Report accuracy depends on search results and Gemini; claims are not automatically matched to sources.
* Only URLs are verified against tool results; the wording of findings is the model's.
* Free-tier API rate limits can cause failures (reported, not hidden).
* No memory between runs; no authentication on the Streamlit app (run locally).

## 20. Future enhancements

Parallel tool calls, PDF/JS-rendered page support, claim-level citation checking, result caching,
token/cost tracking, streaming output, a scored evaluation set, Docker packaging.

## 21. Upload to GitHub (only when you decide to)

```bat
git init
git add .
git status
```

Check that `.env`, `venv/`, `logs/*.log` and `outputs/*` do **not** appear. Then:

```bat
git commit -m "Autonomous AI research agent"
git branch -M main
git remote add origin https://github.com/<your-username>/autonomous-ai-research-agent.git
git push -u origin main
```

Create the empty repository on github.com first. If a key was ever committed, revoke it and create a new one.
