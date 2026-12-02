# Assignment compliance checklist

Status key
* **PASS (mocked)**: verified by automated tests with mocked APIs (62 tests, run offline).
* **PASS (inspect)**: verified by reading the code / rendering the artifact.
* **PENDING LIVE**: implemented, but can only be verified with real API keys. Not claimed as working.

Update the PENDING LIVE rows after you run the steps in the right-hand column.

| Requirement | Implementation | Verification | Status |
|---|---|---|---|
| A. Goal understanding via LLM, task breakdown | `agent/llm_client.py::create_plan`, `agent/planner.py` | Plan validation tests; real Gemini plan needs keys | PASS (mocked) / PENDING LIVE |
| A. Plan before acting, adapt plan | `orchestrator.run`, `update_plan` | `test_plan_revision_keeps_completed_steps` | PASS (mocked) |
| B. Visible planning trace (objective, steps, reasons, status, results) | `app.py`, `main.py`, `utils/presentation.py` | Rendered through stubbed Streamlit; CLI prints plan | PASS (inspect); view in real UI: PENDING LIVE |
| B. No private chain-of-thought exposed; no hardcoded sequence | One-line `reason` argument only; no fixed task list in code | Code inspection | PASS (inspect) |
| C1. Web search (real API, titles/URLs/snippets) | `tools/web_search.py` (Tavily) | Parsing/errors mocked; real call needs key | PASS (mocked) / PENDING LIVE |
| C2. Webpage reader (invalid URL, timeout, inaccessible) | `tools/webpage_reader.py` | `test_reader_*` | PASS (mocked) |
| C3. Calculator, validated, no `eval` | `tools/calculator.py` (AST whitelist) | `test_calculator_*` | PASS (mocked) |
| C4. Report tool, Markdown + JSON, references | `tools/report_tool.py` | `test_report_*` | PASS (mocked) |
| C. Dynamic tool selection, tools not all called | Model chooses via function calling | `test_happy_path_uses_only_the_tools_the_model_chose` (scripted); real model behaviour needs keys | PASS (mocked) / PENDING LIVE |
| D. Real LLM API, key from env | `GeminiClient`, `utils/config.py` | Code inspection; call needs key | PASS (inspect) / PENDING LIVE |
| E. Agent loop with configurable limits | `ResearchOrchestrator.run`, `.env` limits | `test_iteration_limit_*` | PASS (mocked) |
| F. Self-correction for timeouts, network, invalid API response, invalid input, empty results, bad pages, LLM failure, incomplete research | `error_handler.py`, `orchestrator._recover`, `executor.py` | `test_failure_recovery.py`, `test_agent.py` | PASS (mocked); real LLM-failure path PENDING LIVE |
| F. Honest reporting, no fake success | Trace report, unverified-reference split | `test_unrecovered_failure_is_reported_never_faked` | PASS (mocked) |
| G. Induced failure, isolated test mode, separate way to run | `utils/fault_injection.py`, `--demo-failure`, sidebar checkbox | `test_induced_failure_demo_detects_retries_and_recovers` (scripted model) | PASS (mocked); real-model demo PENDING LIVE |
| H. Final report with all required sections, MD + JSON download | `report_tool.render_markdown`, UI download buttons | `test_report_has_every_required_section_and_both_files` | PASS (mocked); buttons PENDING LIVE |
| Stack: Python, Gemini, Tavily, requests/bs4, Streamlit, dotenv, pytest | `requirements.txt` | Pinned versions not installed or checked here (no network) | PENDING LIVE (`pip install -r requirements.txt`) |
| UI items 1-12 | `app.py` | Stub-rendered; not launched in a browser here | PENDING LIVE |
| Architecture (modular layout) | See README section 9 | Inspection | PASS (inspect) |
| Architecture diagram + Mermaid source | `docs/architecture.png`, `.mmd`, `.md` | Rendered and viewed | PASS (inspect) |
| Logging (timestamp, goal, plan, tool, input, status, summary, errors, retries, recovery, final status) | `utils/logger.py`, orchestrator events | `test_logs_contain_no_secrets` | PASS (mocked) |
| 2-3 genuine transcripts | `scripts/capture_transcripts.bat` | Must come from real runs | **PENDING LIVE** (not produced; none fabricated) |
| Tests incl. separate live integration tests | `tests/`, `pytest -m integration` | 62 passed with a stand-in runner; real `pytest` not run here | PASS (mocked); run real pytest yourself |
| README with Windows steps (24 items) | `README.md` | Inspection; commands not run on Windows here | PASS (inspect) |
| One-page design decisions | `docs/design_decisions.md` (~430 words) | Inspection | PASS (inspect) |
| Security: keys in `.env`, `.gitignore`, timeouts, limits, redaction, no unsafe exec | `config.py`, `.gitignore`, `.env.example`, logger, calculator | Tests + inspection | PASS (mocked) |
| GitHub upload instructions (no push done) | README section 21 | Not pushed (per your rule) | PASS (inspect) |

## Things I could not verify
* Any real Gemini or Tavily call (no network or keys in my environment).
* Whether pinned versions in `requirements.txt` install and whether the `google-genai` calls match that exact SDK version.
* Streamlit rendering in a real browser; `pytest` itself (I used a minimal stand-in runner that supports only the features these tests use).
* That the real Gemini model chooses to retry after the simulated timeout, or uses all three research tools on the multi-tool prompt.
