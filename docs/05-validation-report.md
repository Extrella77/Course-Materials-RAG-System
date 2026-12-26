# 真实课程资料最终验收报告

## 1. 验收结论

本项目于 2026 年 12 月 26 日使用四份真实课程资料完成 M10 最终验收。资料解析、知识库构建、三种检索、Qwen4-Max 问答、来源引用、资料外问题拒答、报告导出和自动化测试均通过。

| 验收项 | 通过线 | 实际结果 | 结论 |
| --- | ---: | ---: | --- |
| 可回答评估问题 | 不少于 20 个 | 20 个 | 通过 |
| Hybrid Hit Rate@3 | 不低于 0.80 | 0.850 | 通过 |
| Hybrid MRR@5 | 不低于 0.65 | 0.799 | 通过 |
| 有来源答案比例 | 100% | 100% | 通过 |
| 资料外问题拒答率 | 不低于 0.80 | 100% | 通过 |
| 平均本地检索耗时 | 不超过 2 秒 | 9.77 ms（Hybrid@5） | 通过 |

## 2. 运行环境

- Windows 本地运行，不使用付费服务器。
- Python 3.12.10。
- LangChain 1.7.1、Chroma 1.5.9、sentence-transformers 3.4.1。
- 本地 Embedding：`BAAI/bge-small-zh-v1.5`，CPU。
- 生成模型：阿里云百炼 `qwen4-max`，关闭思考模式。
- API Key 仅保存在本机 `.env`，未提交 GitHub。

## 3. 真实资料与索引

课程原文件因版权和体积原因保留在本机 `data/source/`，Git 仓库只提交评估集、代码和复现脚本。以下 SHA-256 可用于确认复现时采用相同资料：

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `flume讲义.pdf` | 793714 | `400532500287b648829e2a9800117fd2eeb2b5dc8945c82156d2076a6069d8b5` |
| `kettle讲义.pdf` | 419146 | `4af9a72d704517bd4168379dceb2d209d87c818757a8064f19b6cd15686845b3` |
| `计算机网路题库.txt` | 27929 | `ed1ee356df6d1e2222943e67db470d7b562e3650b3ea46b16522cce1af946e70` |
| `计算机网络(谢希仁)答案解析[完整版].docx` | 177016 | `f77b93918a4824e9117f0aa9471dfa759c47b5df767e4afbbd5cad64e82772b0` |

- 语料 ID：`aa1b45dcc5b19a17`。
- 索引格式版本：3。
- 切分参数：`chunk_size=400`、`chunk_overlap=80`。
- 最终片段数：394。
- DOCX/TXT 连续段落保留上下文，引用显示原始段落范围。
- Chroma HNSW 同步阈值为 100000，并在复用前校验片段数、向量数和最小查询。

## 4. 评估集

评估集为 `data/evaluation/real_course_questions.jsonl`：

- 可回答问题 20 个，覆盖 Flume、Kettle、数据仓库、ETL、TCP/IP、数据链路层、ARP、子网、RTT 和 VPN。
- 资料外问题 5 个，覆盖编程、生物、历史、物理和文学。
- PDF 使用人工核对的页码标注；DOCX/TXT 使用文件名和关键词标注。
- 每个问题包含参考答案、相关来源、可回答标记和主题标签。

## 5. 检索效果

### 5.1 Top-3

| 策略 | Hit Rate@3 | Recall@3 | MRR@3 | 平均耗时 | P95 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vector | 0.900 | 0.900 | 0.783 | 7.35 ms | 8.88 ms |
| BM25Plus | 0.850 | 0.850 | 0.758 | 1.73 ms | 2.39 ms |
| Hybrid RRF | 0.850 | 0.850 | 0.767 | 9.36 ms | 11.36 ms |

### 5.2 Top-5

| 策略 | Hit Rate@5 | Recall@5 | MRR@5 | 平均耗时 | P95 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vector | 0.950 | 0.950 | 0.793 | 7.40 ms | 8.48 ms |
| BM25Plus | 0.950 | 0.950 | 0.781 | 1.78 ms | 2.76 ms |
| Hybrid RRF | 1.000 | 1.000 | 0.799 | 9.77 ms | 11.67 ms |

Top-3 用于验证严格的前排命中能力；最终问答采用 Hybrid Top-5，在本次评估集中取得 100% 命中率和召回率，同时检索耗时远低于 2 秒通过线。

## 6. Qwen 问答与拒答验收

使用 Hybrid Top-5 对全部 25 个问题执行完整 RAG 问答：

| 指标 | 结果 |
| --- | ---: |
| 可回答问题正常回答率 | 100%（20/20） |
| 有来源答案比例 | 100%（20/20） |
| 资料外问题拒答率 | 100%（5/5） |
| 平均端到端问答耗时 | 2870.07 ms |

人工抽查确认回答与资料一致。TCP 三次握手问题能够命中 DOCX 第 1361–1372 段，回答双方准备状态、初始序列号协商及避免两次握手状态不一致；子网掩码问题能够完整回答网络号与主机号区分、网络地址计算等作用。五个资料外问题均输出“根据现有课程资料无法确定”。

拒答检测使用不含末尾标点的固定短语作为标记，避免模型在短语后直接补充说明时被误判为正常回答。

## 7. 自动化检查

- Ruff 静态检查通过。
- 48 项单元和集成测试通过。
- `pip check` 无依赖冲突。
- 本地索引可在独立进程复用并完成查询。
- CSV、JSON 和 HTML 报告均成功生成到 `data/outputs/<run_id>/`。
- 真实资料、索引和输出报告均由 `.gitignore` 排除，防止提交课程原件、模型缓存、运行产物和 API Key。

## 8. 复现步骤

准备与上述名称一致的四份资料并放入 `data/source/`，完成环境安装后执行：

```powershell
.\scripts\validate_real.ps1
```

该命令运行 Ruff、pytest、依赖检查、环境检查、索引构建以及 Top-3/Top-5 三策略对比，不调用 Qwen。

如需复现完整答案验收并允许消耗少量 Qwen Token：

```powershell
.\scripts\validate_real.ps1 -WithAnswers
```

也可以逐项执行：

```powershell
.\.venv\Scripts\python.exe -m course_rag.cli index
.\.venv\Scripts\python.exe -m course_rag.cli compare `
  --dataset data\evaluation\real_course_questions.jsonl --top-k 3
.\.venv\Scripts\python.exe -m course_rag.cli compare `
  --dataset data\evaluation\real_course_questions.jsonl --top-k 5
.\.venv\Scripts\python.exe -m course_rag.cli evaluate-answers `
  --dataset data\evaluation\real_course_questions.jsonl `
  --strategy hybrid --top-k 5
```

## 9. 最终状态

M1–M10 全部完成。项目具备总体设计、详细设计、可运行代码、真实资料评估集、自动化测试、指标报告和本地复现脚本，满足本次实训的交付与验收要求。
