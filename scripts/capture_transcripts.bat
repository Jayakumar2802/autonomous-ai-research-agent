@echo off
REM Captures three REAL execution transcripts into docs\transcripts\.
REM Needs a configured .env (GEMINI_API_KEY and TAVILY_API_KEY) and an activated venv.
REM Run from the project root:  scripts\capture_transcripts.bat

if not exist docs\transcripts mkdir docs\transcripts

echo [1/3] Successful research run
python main.py "Research the latest developments in Artificial Intelligence" --save-transcript docs\transcripts\01_successful_research.txt

echo [2/3] Multiple tools in one task
python main.py "Find the current population of India and of Japan, then calculate how many times larger India's population is" --save-transcript docs\transcripts\02_multiple_tools.txt

echo [3/3] Induced failure and recovery
python main.py "Compare Java Spring Boot and Python Django" --demo-failure --save-transcript docs\transcripts\03_induced_failure_recovery.txt

echo Done. Review the files before committing them (they contain real run output).
