# Course Materials RAG System

基于 LangChain 的中文课程资料 RAG 问答系统及检索效果评估。系统在 Windows 个人电脑本地完成资料解析、Embedding、索引、检索和评估，仅在生成答案时调用阿里云百炼 Qwen4-Max。

## 已实现能力

- 导入文本型 PDF、DOCX 和 TXT。
- 中文清洗、可配置切分和稳定片段 ID；DOCX/TXT 连续段落保留上下文并显示段落范围。
- BGE 中文本地 Embedding 与 Chroma 持久化索引。
- 向量检索、BM25Plus 和 RRF 混合检索。
- Qwen4-Max 有依据回答、来源引用和资料不足拒答。
- JSONL 测试集批量评估。
- Hit Rate@K、Recall@K、MRR@K、平均和 P95 耗时。
- 有来源答案比例、资料外问题拒答率和问答总耗时验收。
- CSV、JSON 和 HTML 图表报告。
- Streamlit 中文界面和可脚本化 CLI。
- 单元测试、集成测试和离线索引复用。

## 项目状态

- [x] M1 需求与验收基线
- [x] M2 总体设计
- [x] M3 详细设计
- [x] M4 项目基础环境
- [x] M5 资料解析与知识库
- [x] M6 检索引擎
- [x] M7 RAG 问答
- [x] M8 检索效果评估
- [x] M9 用户界面与系统集成
- [x] M10 使用真实课程资料完成最终验收

## 输入与输出

输入：

- `data/source/` 下的 PDF、DOCX、TXT 课程资料。
- 用户输入的中文问题。
- JSONL 评估集，每条记录包含问题、标准答案和相关来源标注。
- `.env` 中的 Qwen 配置及 `config/default.yaml` 中的检索参数。

输出：

- 基于检索资料生成的中文答案。
- 文件名、页码或段落、原文片段和检索得分。
- 本地持久化索引。
- 问题级 CSV、汇总 CSV/JSON 和 HTML 指标图表。

## 环境要求

- Windows 10 或 Windows 11。
- Python 3.11 或 3.12，推荐 3.12。
- 首次安装依赖约占用数 GB，主要来自 PyTorch。
- 首次构建索引需要联网下载 `BAAI/bge-small-zh-v1.5`，后续可离线运行。
- 阿里云百炼 API Key 仅在生成答案时需要，检索与评估不消耗 Qwen 额度。

Windows 未开启开发者模式时，Hugging Face 可能提示无法使用符号链接。这不会阻止运行，只会增加模型缓存占用。

## 快速开始

在 PowerShell 中执行：

```powershell
git clone https://github.com/Extrella77/Course-Materials-RAG-System.git
cd Course-Materials-RAG-System
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

或者使用：

```powershell
.\scripts\setup.ps1
```

在 `.env` 中填写阿里云百炼 Key：

```dotenv
DASHSCOPE_API_KEY=你的密钥
QWEN_MODEL=qwen4-max
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

真实 `.env` 已被 Git 忽略，不会提交到仓库。

使用前还需在阿里云百炼控制台开通 `qwen4-max`。项目默认关闭模型思考模式，以降低课程 RAG 的响应时间和 Token 消耗；免费额度、有效期和是否产生费用以控制台显示为准。

## 运行示例

### 1. 准备资料

将资料放入 `data/source/`。首次体验可以复制仓库示例：

```powershell
Copy-Item data\samples\*.txt data\source\
```

### 2. 环境检查

```powershell
.\.venv\Scripts\python.exe -m course_rag.cli doctor
```

测试 Qwen 连通性会消耗少量额度，需要显式执行：

```powershell
.\.venv\Scripts\python.exe -m course_rag.cli doctor --check-api
```

### 3. 构建知识库

```powershell
.\.venv\Scripts\python.exe -m course_rag.cli index
```

文件内容和配置未变化时会直接复用现有索引。

项目为 Chroma HNSW 设置了适合小规模课程资料的高同步阈值，并在复用前检查向量数量和可查询性，避免不完整索引被继续使用。如果曾由旧版本生成损坏索引，只需删除错误信息中指出的 `data/indexes/<corpus_id>` 目录后重新建库，课程原文件不会受影响。

### 4. 提问

```powershell
.\.venv\Scripts\python.exe -m course_rag.cli query "TCP 为什么需要三次握手？" --strategy hybrid --top-k 3
```

### 5. 评估

```powershell
.\.venv\Scripts\python.exe -m course_rag.cli evaluate `
  --dataset data/evaluation/sample_questions.jsonl `
  --strategy hybrid `
  --top-k 3
```

报告写入 `data/outputs/<run_id>/`。

一键比较向量、BM25Plus 和 RRF 混合检索：

```powershell
.\.venv\Scripts\python.exe -m course_rag.cli compare `
  --dataset data/evaluation/sample_questions.jsonl `
  --top-k 3
```

该命令在同一语料、同一问题集和同一 Top-K 下运行三种策略，生成统一的对比 CSV、JSON、问题级明细和 HTML 图表。

批量验证答案来源和资料外问题拒答行为：

```powershell
.\.venv\Scripts\python.exe -m course_rag.cli evaluate-answers `
  --dataset data/evaluation/sample_questions.jsonl `
  --strategy hybrid `
  --top-k 3
```

该命令会为评估集中的每个问题执行一次完整问答，并生成
`answer_summary.json`、`answer_summary.csv`、`answer_results.csv` 和
`run_config.json`。运行前需要在本机配置有效的阿里云百炼 Key。

### 6. 启动图形界面

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

也可以执行：

```powershell
.\scripts\run_app.ps1
```

## 评估集格式

```json
{
  "id": "q001",
  "question": "TCP 为什么需要三次握手？",
  "reference_answer": "确认双方收发能力并同步初始序列号。",
  "relevant_sources": [
    {
      "file_name": "computer_networks.txt",
      "keywords": ["三次握手", "初始序列号"]
    }
  ],
  "is_answerable": true,
  "tags": ["TCP"]
}
```

PDF 优先标注页码；DOCX 和 TXT 可以使用关键词或最终片段 ID。

## 测试

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest
```

当前自动化测试覆盖配置、加载器、切分、索引、三种检索、Prompt、引用、拒答、
检索指标、回答验收指标和报告。

从仓库示例资料执行完整的离线样例验收：

```powershell
.\scripts\validate_sample.ps1
```

该脚本依次运行代码规范、自动化测试、依赖检查、环境检查、样例建库和三种检索对比，不需要阿里云百炼 API Key。

使用四份真实资料执行最终验收：

```powershell
.\scripts\validate_real.ps1
```

如需同时调用 Qwen 验证答案来源和资料外拒答：

```powershell
.\scripts\validate_real.ps1 -WithAnswers
```

真实评估集位于 `data/evaluation/real_course_questions.jsonl`，包含 20 个可回答问题和 5 个资料外问题。课程原文件保留在本机，不提交 GitHub；脚本会检查四个预期文件是否存在。

## 验收标准

| 指标 | 通过线 |
| --- | ---: |
| 可回答评估问题 | 不少于 20 个 |
| Hit Rate@3 | 不低于 0.80 |
| MRR@5 | 不低于 0.65 |
| 有来源答案比例 | 100% |
| 资料外问题拒答率 | 不低于 0.80 |
| 平均本地检索耗时 | 不超过 2 秒 |

2026 年 12 月 26 日真实资料最终验收结果：Hybrid Hit Rate@3 为 0.85、MRR@5 为 0.799、有来源答案比例 100%、资料外问题拒答率 100%，全部达到通过线。完整过程、资料指纹和三种检索对比见 [最终验收报告](docs/05-validation-report.md)。

## 文档

- [需求与验收基线](docs/01-requirements-baseline.md)
- [总体设计](docs/02-overall-design.md)
- [详细设计](docs/03-detailed-design.md)
- [项目里程碑](docs/04-milestones.md)
- [最终验收报告](docs/05-validation-report.md)
