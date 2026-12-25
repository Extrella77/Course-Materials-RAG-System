$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

if (-not (Test-Path -LiteralPath ".venv\Scripts\python.exe")) {
    throw "未找到虚拟环境，请先执行 .\scripts\setup.ps1"
}

& ".venv\Scripts\python.exe" -m streamlit run app.py
