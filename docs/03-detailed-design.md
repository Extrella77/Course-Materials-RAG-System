# 课程资料 RAG 问答系统详细设计

## 1. 实现原则

业务逻辑放在可测试的 Python 模块中，Streamlit 和 CLI 只负责输入输出。外部依赖通过接口封装；评估代码直接调用检索接口。每次问答和评估均返回结构化对象。

## 2. 项目目录

```text
Course-Materials-RAG-System/
├─ app.py
├─ pyproject.toml
├─ requirements.txt
├─ .env.example
├─ config/
│  ├─ default.yaml
│  └─ experiments.yaml
├─ docs/
├─ data/
│  ├─ samples/
│  └─ evaluation/
├─ src/course_rag/
│  ├─ cli.py
│  ├─ config.py
│  ├─ models.py
│  ├─ exceptions.py
│  ├─ loaders/
│  ├─ indexing/
│  ├─ retrieval/
│  ├─ generation/
│  ├─ evaluation/
│  └─ ui/
└─ tests/
   ├─ unit/
   ├─ integration/
   └─ fixtures/
```

## 3. 配置设计

### 3.1 环境变量

| 变量 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `DASHSCOPE_API_KEY` | 问答时 | 无 | 阿里云百炼 API Key |
| `QWEN_MODEL` | 否 | `qwen4-max` | 可用模型名称 |
| `QWEN_BASE_URL` | 否 | 百炼北京地域兼容地址 | OpenAI 兼容 API 地址 |
| `COURSE_RAG_LOG_LEVEL` | 否 | `INFO` | 日志级别 |
| `HF_HOME` | 否 | 用户缓存目录 | 模型缓存 |

### 3.2 YAML 配置

```yaml
paths:
  source_dir: data/source
  index_dir: data/indexes
  output_dir: data/outputs
documents:
  allowed_extensions: [".pdf", ".docx", ".txt"]
  max_file_size_mb: 50
chunking:
  chunk_size: 400
  chunk_overlap: 80
embedding:
  model_name: BAAI/bge-small-zh-v1.5
  normalize_embeddings: true
  device: cpu
retrieval:
  strategy: hybrid
  top_k: 3
  candidate_k: 10
  rrf_k: 60
generation:
  temperature: 0.0
  max_tokens: 800
  request_timeout_seconds: 60
```

Chroma 集合使用 `hnsw:sync_threshold=100000`。索引格式版本和同步阈值参与语料 ID 计算，配置变化时不会误复用旧索引；复用前还会校验片段数量、向量数量并执行一次最小查询。

## 4. 核心数据模型

数据模型使用 Pydantic 定义。

### 4.1 `Chunk`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `chunk_id` | `str` | 稳定唯一 ID |
| `text` | `str` | 片段文本 |
| `file_name` | `str` | 来源文件名 |
| `file_hash` | `str` | 文件 SHA-256 |
| `source_type` | `str` | pdf、docx、txt |
| `page` | `int | None` | PDF 页码，从 1 开始 |
| `paragraph` | `int | None` | DOCX/TXT 段落编号 |
| `chunk_index` | `int` | 文件内切片序号 |
| `char_start` | `int | None` | 原文本起始位置 |
| `metadata` | `dict` | 扩展元数据 |

### 4.2 `RetrievalResult`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `chunk` | `Chunk` | 命中片段 |
| `score` | `float` | 最终得分 |
| `rank` | `int` | 最终排名 |
| `strategy` | `str` | vector、bm25、hybrid |
| `vector_rank` | `int | None` | 向量排名 |
| `bm25_rank` | `int | None` | BM25 排名 |
| `raw_scores` | `dict` | 各路原始得分 |

### 4.3 `QAResponse`

包含问题、答案、是否可回答、引用、检索结果、检索耗时、生成耗时、总耗时、模型名称和错误信息。

### 4.4 `EvaluationItem`

包含 ID、问题、标准答案、相关来源、是否可回答和标签。

## 5. 文档加载

统一接口：

```python
class DocumentLoader(Protocol):
    def supports(self, path: Path) -> bool: ...
    def load(self, path: Path) -> list[SourceUnit]: ...
```

`SourceUnit` 是切分前的最小来源单元，保存文本、文件信息、页码或段落号。

### 5.1 PDF

- pypdf 按页提取文本，页码从 1 开始。
- 空页记录警告；全文件无文本时提示扫描 PDF 不受支持。

### 5.2 DOCX

- python-docx 按段落读取并跳过空段落。
- 保存原始段落序号，不解析浮动文本框和嵌入对象。

### 5.3 TXT

- 依次尝试 UTF-8、UTF-8-SIG、GB18030。
- 按自然段生成来源单元，全部解码失败时返回明确错误。

## 6. 清洗与切分

- 统一换行符，合并连续空格，压缩多余空行，去掉首尾空白。
- 不做繁简转换，避免改变原文。
- 使用 LangChain `RecursiveCharacterTextSplitter` 和中文优先分隔符。
- PDF 切片在单页来源单元内完成，不跨页合并。
- DOCX/TXT 按同一文件连续处理，避免题目、“答：”与答案正文因段落边界断开。
- DOCX/TXT 片段记录 `paragraph_start` 与 `paragraph_end`，引用显示原始段落范围。

`chunk_id`：

```text
sha256(file_hash + source_locator + chunk_index + chunk_size + overlap + text)
```

## 7. 索引

排序后的文件哈希、Embedding 模型和切片配置共同生成 `corpus_id`。

```text
data/indexes/<corpus_id>/
├─ manifest.json
├─ chunks.jsonl
└─ chroma/
```

清单保存 schema 版本、语料 ID、创建时间、文件哈希、切片配置、Embedding 模型、片段数量和应用版本。BM25Plus 在运行时从已校验的 `chunks.jsonl` 确定性重建，避免加载不可信的 pickle 文件。

## 8. 检索

统一接口：

```python
class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]: ...
```

### 8.1 向量检索

- 从 Chroma 请求 `candidate_k` 条候选。
- 将距离转换为高分优先表示。
- 按 `chunk_id` 去重并返回前 `top_k`。

### 8.2 BM25

- 文档与查询使用同一 jieba 分词函数。
- 保存原始得分和排名。
- 所有得分为零时返回空结果，不返回任意片段。

### 8.3 混合检索

1. 分别获取两路候选。
2. 以 `chunk_id` 合并。
3. 使用 RRF 计算融合得分。
4. 同分时按最佳单路排名和 `chunk_id` 排序，保证确定性。
5. 返回前 `top_k`。

## 9. Qwen4-Max 生成

`python -m course_rag.cli doctor` 检查 Key、模型、接口和最小请求，并区分认证、模型未开通、额度、限流、网络和模型名称错误。生成端通过 LangChain `ChatOpenAI` 调用阿里云百炼兼容接口，并设置 `enable_thinking=false`，减少课程 RAG 的延迟和 Token 消耗。

核心 Prompt：

```text
你是课程资料问答助手。只使用“资料片段”中的信息回答。
如果资料不足，回答“根据现有课程资料无法确定”。
不得编造资料名称、页码、定义、数据或结论。
使用简洁中文回答，引用标记采用 [1]、[2]。
```

上下文示例：

```text
[1] 文件：计算机网络.pdf；页码：42
片段：……
```

来源列表由系统根据实际上下文生成，即使模型未输出标记也随响应返回。

## 10. 问答服务

```python
def answer(request: QARequest) -> QAResponse:
    validate_question(request.question)
    results = retriever.retrieve(request.question, request.top_k)
    if not evidence_policy.is_sufficient(results):
        return refusal_response(results)
    generation = generator.generate(request.question, results)
    return build_response(generation, results)
```

第一版证据规则为：至少存在一个有效得分的结果。阈值按检索策略独立配置，并通过真实评估集校准。

## 11. 评估

### 11.1 数据校验

- ID 唯一、问题非空。
- 可回答问题至少有一个相关来源。
- 页码大于 0。
- 相关来源至少提供页码、关键词或片段 ID 之一。

### 11.2 相关性匹配顺序

1. 片段 ID 精确匹配。
2. 规范化文件名和页码匹配。
3. 规范化文件名和关键词阈值匹配。

### 11.3 指标公式

```text
HitRate@K = Σ hit(q, K) / |Q|
MRR@K = Σ reciprocal_rank(q, K) / |Q|
Recall@K = Σ retrieved_relevant(q, K) / total_relevant(q) / |Q|
```

资料外问题不进入检索命中指标，单独计算拒答率。

### 11.4 回答验收

`evaluate-answers` 对评估集中的全部问题执行完整问答。可回答问题用于统计正常回答率和
来源覆盖率；`is_answerable=false` 的资料外问题用于统计拒答率。每条明细保存标准答案、
实际答案、是否可回答、引用来源、检索耗时、生成耗时、总耗时和模型名称，便于人工复核。

```text
AnswerableResponseRate = 正常回答的可回答问题数 / 可回答问题数
SourceCoverageRate = 正常回答且有系统引用的问题数 / 可回答问题数
RefusalRate = 正确拒答的资料外问题数 / 资料外问题数
```

### 11.5 运行产物

```text
data/outputs/<run_id>/
├─ run_config.json
├─ item_results.csv
├─ summary.csv
├─ summary.json
└─ metrics.html
```

`compare` 命令会额外生成 `comparison_summary.csv`、`comparison_summary.json`、`comparison_item_results.csv` 和 `metrics_comparison.html`。

回答验收生成：

```text
data/outputs/<answer_run_id>/
├─ run_config.json
├─ answer_results.csv
├─ answer_summary.csv
└─ answer_summary.json
```

## 12. 页面与 CLI

Streamlit 提供资料管理、RAG 问答、检索评估三个页面。侧边栏显示当前语料、Qwen 状态、检索策略和 Top-K。

CLI：

```text
course-rag doctor
course-rag index --source data/source
course-rag query "问题" --strategy hybrid --top-k 3
course-rag evaluate --dataset data/evaluation/questions.jsonl
course-rag compare --dataset data/evaluation/questions.jsonl
course-rag evaluate-answers --dataset data/evaluation/questions.jsonl
```

命令失败返回非零退出码，并支持 JSON 输出。

## 13. 异常设计

| 异常 | 用户提示 |
| --- | --- |
| 格式不支持 | 仅支持 PDF、DOCX、TXT |
| 扫描 PDF | 未检测到可提取文字，本期不支持 OCR |
| TXT 解码失败 | 请转换为 UTF-8 或 GB18030 |
| 索引不存在 | 请先构建知识库 |
| 索引配置不匹配 | 配置已变化，请重建索引 |
| API Key 缺失 | 配置 Key 后再使用生成回答 |
| API 余额不足 | 检索仍可用，请补充额度后重试 |
| 网络错误 | 检索仍可用，请检查网络后重试 |
| 评估数据无效 | 显示行号和字段错误 |

## 14. 测试设计

### 14.1 单元测试

- 三种加载器的正常和异常路径。
- 中文清洗和切分边界。
- 文件哈希、语料 ID、片段 ID 稳定性。
- BM25 分词与零得分行为。
- RRF 排序、去重和确定性。
- Hit Rate、Recall、MRR 已知样例。
- JSONL 数据校验、Prompt 和引用编号。

### 14.2 集成测试

- 小型样例资料从解析到索引。
- 从索引执行三种检索。
- 固定假数据运行评估并核对报告。
- Mock Qwen 完成问答，不消耗真实额度。
- Mock 完整回答验收，核对来源覆盖率、拒答率和导出文件。

### 14.3 手工验收

- 真实资料构建索引并执行至少 20 个标注问题。
- 验证来源、页码、拒答和报告下载。
- 在新虚拟环境按照 README 重复安装和运行。

## 15. 实现顺序

```text
配置与数据模型
  → 文档加载与切分
  → 索引清单和向量索引
  → BM25 和混合检索
  → 检索评估
  → Qwen4-Max 问答
  → CLI
  → Streamlit
  → 集成测试与复现验收
```

