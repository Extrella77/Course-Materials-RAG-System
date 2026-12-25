$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

if (-not (Test-Path -LiteralPath ".venv\Scripts\streamlit.exe")) {
    throw "未找到虚拟环境，请先执行 .\scripts\setup.ps1"
}

& ".venv\Scripts\streamlit.exe" run app.py
