$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$Python = ".venv\Scripts\python.exe"
$Cli = ".venv\Scripts\course-rag.exe"
$SampleConfig = "config\sample.yaml"

& $Python -m ruff check .
& $Python -m pytest
& $Python -m pip check
& $Cli doctor --config $SampleConfig
& $Cli index --config $SampleConfig
& $Cli compare --config $SampleConfig --top-k 3

Write-Host "样例验收完成。对比报告已写入 data\outputs。"
