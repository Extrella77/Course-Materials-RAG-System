param(
    [switch]$WithAnswers
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$Python = ".venv\Scripts\python.exe"
$Dataset = "data\evaluation\real_course_questions.jsonl"
$RequiredFiles = @(
    "data\source\flume讲义.pdf",
    "data\source\kettle讲义.pdf",
    "data\source\计算机网路题库.txt",
    "data\source\计算机网络(谢希仁)答案解析[完整版].docx"
)

foreach ($RequiredFile in $RequiredFiles) {
    if (-not (Test-Path -LiteralPath $RequiredFile)) {
        throw "缺少真实课程资料：$RequiredFile"
    }
}

& $Python -m ruff check .
& $Python -m pytest
& $Python -m pip check
& $Python -m course_rag.cli doctor
& $Python -m course_rag.cli index
& $Python -m course_rag.cli compare --dataset $Dataset --top-k 3
& $Python -m course_rag.cli compare --dataset $Dataset --top-k 5

if ($WithAnswers) {
    & $Python -m course_rag.cli evaluate-answers `
        --dataset $Dataset `
        --strategy hybrid `
        --top-k 5
}

Write-Host "真实资料验收完成。报告已写入 data\outputs。"
