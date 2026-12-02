# Execution transcripts

These files are written by the application itself (`main.py --save-transcript`) from real runs
with your API keys. They are intentionally not pre-filled: transcripts must come from actual
execution, never from hand-written text.

Generate all three on Windows (venv active, `.env` configured):

```
scripts\capture_transcripts.bat
```

| File | Shows |
|---|---|
| `01_successful_research.txt` | Plan, tool calls, report for an ordinary goal |
| `02_multiple_tools.txt` | Search, page read and calculator used in one task (the model chooses; check the file to confirm all three were used, and re-run with a different goal if not) |
| `03_induced_failure_recovery.txt` | Simulated search timeout, the model's retry, and completion |
