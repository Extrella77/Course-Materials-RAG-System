$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$Python = ".venv\Scripts\python.exe"
$SampleConfig = "config\sample.yaml"

& $Python -m ruff check .
& $Python -m pytest
& $Python -m pip check
& $Python -m course_rag.cli doctor --config $SampleConfig
& $Python -m course_rag.cli index --config $SampleConfig
& $Python -m course_rag.cli compare --config $SampleConfig --top-k 3

Write-Host "样例验收完成。对比报告已写入 data\outputs。"
