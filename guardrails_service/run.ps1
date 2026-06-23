# Start guardrails API on port 8000 using the project root venv.
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $PSScriptRoot
& "$Root\venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8000 --reload
