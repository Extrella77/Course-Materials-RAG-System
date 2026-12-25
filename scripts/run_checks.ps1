$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

& ".venv\Scripts\python.exe" -m ruff check .
& ".venv\Scripts\python.exe" -m pytest
