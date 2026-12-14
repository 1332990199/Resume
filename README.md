# 基于 RAG 的智能知识库问答系统

上传文档，即可获得只依据文档内容作答、并可溯源引用的 AI 问答助手。

![知识库问答界面](assets/chat.png)

![引用来源](assets/sources.png)

![上传与入库](assets/upload.png)

## 项目简介

本项目是一个面向私有文档的检索增强生成（RAG）应用。用户上传 PDF、TXT、DOCX 文档后，系统自动完成解析、切片、向量化并存入 Chroma 向量数据库；提问时，系统用「向量语义检索 + BM25 关键词检索」的混合方式检索最相关的文档片段作为上下文交给大模型，生成带引用来源的答案。

与直接询问大模型相比，本系统解决了两个核心问题：

- **知识边界**：大模型没有见过你的私有文档，直接回答容易编造。RAG 先检索资料、再让模型基于资料作答。
- **可追溯性**：每条答案都标注引用编号，可展开查看来源文件、页码与原文片段。

## 功能特性

- 支持 PDF / TXT / DOCX 三种格式，可一次上传多个文件
- TXT 自动识别 UTF-8 / GBK 等常见编码
- 针对中文优化的文本切片：按中文标点断句，500 字符/片、80 字符重叠
- 向量化后持久化存储，程序重启数据不丢失
- 混合检索：向量语义 + BM25 关键词，用 RRF 融合两路结果
- 基于文件内容 MD5 去重，重复上传自动跳过
- 多轮对话，追问能理解上下文
- 流式输出，答案逐字显示
- 答案引用可溯源到文件与页码
- 支持按文档删除、一键清空知识库

## 技术栈

| 类别 | 技术 |
|---|---|
| 语言 | Python 3.14（3.10+ 均可） |
| RAG 框架 | LangChain 1.8（LCEL） |
| 大模型 | DeepSeek `deepseek-v4-flash`（OpenAI 兼容接口） |
| 向量模型 | `text-embedding-v4`（1024 维） |
| 向量数据库 | Chroma 1.5（本地持久化） |
| 关键词检索 | rank_bm25（BM25Plus）+ jieba 中文分词 |
| 结果融合 | RRF（Reciprocal Rank Fusion） |
| 前端 | Streamlit 1.67 |
| 文档解析 | PyMuPDF（PDF）、python-docx（DOCX） |
| 配置管理 | python-dotenv + 环境变量 |

## 系统架构

```
┌───────────────────── 文档入库 ─────────────────────┐
│  PDF / TXT / DOCX                                   │
│        ↓  解析（PyMuPDF / python-docx / 编码识别）   │
│  Document（正文 + 来源、页码等元数据）               │
│        ↓  切片（500 字符/片，重叠 80）               │
│  Chunks                                             │
│        ↓  向量化（text-embedding-v4，1024 维）       │
│  Chroma 向量数据库（data/chroma/）                   │
└─────────────────────────────────────────────────────┘

┌───────────────────── 问答流程 ─────────────────────┐
│  用户问题                                           │
│        ↓  混合检索（向量 + BM25，RRF 融合）Top-4     │
│  相关文档片段（含来源、页码）                        │
│        ↓  组装提示词（参考资料 + 历史对话 + 问题）    │
│  deepseek-v4-flash                                  │
│        ↓  流式输出                                  │
│  答案 + 引用编号 → 界面展示来源与原文                │
└─────────────────────────────────────────────────────┘
```

## 项目结构

```
rag-knowledge-base-qa/
├── app.py                    # Streamlit 前端入口
├── config.py                 # 全局配置（唯一的配置入口）
├── requirements.txt          # 依赖清单（已验证版本）
├── .env.example              # 配置模板
├── src/
│   ├── document_loader.py    # 文档解析：PDF / TXT / DOCX
│   ├── text_splitter.py      # 中文友好文本切片
│   ├── vector_store.py       # Chroma 连接、向量检索、删除、清空
│   ├── bm25_search.py        # BM25 关键词检索（jieba 分词 + 内存索引）
│   ├── hybrid_search.py      # 混合检索：两路结果 RRF 融合
│   ├── ingest.py             # 入库流程：解析 → 切片 → 向量化
│   └── qa_chain.py           # RAG 问答链：检索 → 提示词 → 大模型
├── scripts/                  # 自检与演示脚本
│   ├── check_api.py          # API 连通性
│   ├── check_loader.py       # 文档解析效果
│   ├── check_vector_store.py # 入库、向量检索、删除
│   ├── check_bm25.py         # BM25 与向量检索结果对比
│   ├── check_hybrid_search.py# 三路检索结果对比（重点看 RRF 融合）
│   └── check_qa.py           # 单轮 / 多轮问答
└── data/
    ├── chroma/               # 向量库数据（自动生成）
    └── samples/              # 10 份示例文档（PDF / TXT / DOCX）
```

## 快速开始

### 1. 环境要求

- Python 3.10 及以上（本项目在 Python 3.14 + Windows 11 上验证通过）
- 可访问 AGICTO 模型服务的网络

### 2. 安装依赖

在项目根目录打开终端：

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> 如果不激活虚拟环境，也可以直接用 `.venv\Scripts\python.exe` 执行命令。

### 3. 配置 API Key

方式一（推荐）：在系统环境变量中配置 `AGICTO_API_KEY`。

方式二：复制配置模板，并填入 Key：

```bat
copy .env.example .env
```

然后编辑 `.env`：

```ini
AGICTO_BASE_URL=https://api.agicto.cn/v1
AGICTO_API_KEY=你的APIKey
CHAT_MODEL=deepseek-v4-flash
EMBEDDING_MODEL=text-embedding-v4
```

> 代码中没有写死任何密钥。`.env` 已加入 `.gitignore`，不会被提交。

验证配置是否生效：

```bat
.venv\Scripts\python.exe scripts\check_api.py
```

### 4. 启动应用

```bat
.venv\Scripts\streamlit.exe run app.py
```

浏览器会自动打开 `http://localhost:8501`。停止服务按 `Ctrl+C`。

### 5. 使用步骤

1. 左侧点击「Browse files」上传 PDF / TXT / DOCX，可多选；
2. 点击「开始入库」，等待进度完成；
3. 在下方输入框提问，答案会逐字显示；
4. 展开答案下方的「📚 引用来源」查看原文片段；
5. 不需要的文档可在左侧单独删除，或勾选确认后清空知识库。

## 配置项说明

所有配置都可通过环境变量或 `.env` 覆盖，默认值定义在 [config.py](config.py)。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `AGICTO_BASE_URL` | `https://api.agicto.cn/v1` | OpenAI 兼容接口地址 |
| `AGICTO_API_KEY` | 无 | API Key，必填 |
| `CHAT_MODEL` | `deepseek-v4-flash` | 对话模型 |
| `EMBEDDING_MODEL` | `text-embedding-v4` | 向量模型 |
| `LLM_TEMPERATURE` | `0.3` | 生成温度，0 最严谨 |
| `CHUNK_SIZE` | `500` | 每个切片的最大字符数 |
| `CHUNK_OVERLAP` | `80` | 相邻切片的重叠字符数 |
| `TOP_K` | `4` | 每次交给大模型的片段数量 |
| `HYBRID_SEARCH` | `true` | 是否启用混合检索；设为 `false` 退回纯向量检索 |
| `HYBRID_CANDIDATE_K` | `10` | 向量、BM25 每路先各取多少条候选 |
| `RRF_K` | `60` | RRF 平滑常数，越大越削弱排名第一的优势 |
| `COLLECTION_NAME` | `knowledge_base` | Chroma 集合名称 |
| `EMBEDDING_BATCH_SIZE` | `10` | 单次向量请求的文本数量 |

> 更换向量模型后，旧向量与新模型的向量空间不兼容，需要清空知识库并重新入库。

## 核心设计说明

**为什么切片要重叠？**
一句话可能被切在边界上。重叠 80 字符保证相邻片段共享一段上下文，避免两边都不完整。

**引用是怎么实现的？**
解析时把文件名、页码写进每个片段的 metadata，随向量一起存入 Chroma。检索出来后按顺序编号，作为"参考资料"放进提示词，回答中的 `[1]` `[2]` 就能映射回原文。

**如何减少模型编造？**
系统提示词明确要求：只能依据参考资料回答；资料不足时直接说"根据现有文档，我无法回答这个问题"。

**多轮追问怎么处理？**
"它保修多久？"单独检索效果差。系统会把上一个问题拼进检索查询（仅影响检索），帮助模型理解"它"指什么。

**为什么要加 BM25 混合检索？**
向量检索擅长"意思相近"，但遇到型号（X1 Air）、电话号码（400-800-1234）、专有名词时，反而不如关键词匹配可靠。BM25 按"词出现几次、这个词有多稀有"打分，正好补上这块。两路各取一批候选后，用 RRF 按排名融合，再取前 `TOP_K` 条交给大模型。RRF 只看排名、不看原始分数，所以不用处理余弦距离和 BM25 得分量纲不同的问题。

**BM25 索引什么时候更新？**
索引缓存在内存里。文档入库、删除、清空时，`vector_store` 会调用 `invalidate_bm25_index()` 清掉缓存，下次检索自动重建，不会用到旧数据。

**为什么用 BM25Plus 而不是 BM25Okapi？**
Okapi 的权重公式在语料很少时容易把分数算成 0（例如知识库只有两个片段），导致检索不到结果。BM25Plus 加了平滑项，小知识库也能正常排序。

**为什么关闭 `check_embedding_ctx_length`？**
LangChain 默认会用 tiktoken 把文本转成 token 数组再发送，很多国内 OpenAI 兼容接口不认识这种格式。关闭后直接发送原始文本。

## 自检脚本

| 脚本 | 作用 |
|---|---|
| `scripts/check_api.py` | 检查配置、对话模型与向量模型是否连通 |
| `scripts/check_loader.py` | 检查文档解析效果，可传文件或目录 |
| `scripts/check_vector_store.py` | 入库、向量检索、删除全流程（会清空知识库） |
| `scripts/check_bm25.py` | BM25 与向量检索结果对比（不会清空知识库） |
| `scripts/check_hybrid_search.py` | 三路检索对比，验证 RRF 融合效果（不会清空知识库） |
| `scripts/check_qa.py` | 单轮问答、拒答、多轮追问 |

```bat
.venv\Scripts\python.exe scripts\check_api.py
.venv\Scripts\python.exe scripts\check_loader.py data\samples
.venv\Scripts\python.exe scripts\check_vector_store.py
.venv\Scripts\python.exe scripts\check_bm25.py
.venv\Scripts\python.exe scripts\check_hybrid_search.py
.venv\Scripts\python.exe scripts\check_qa.py
```

## 常见问题

**启动时报"没有找到 AGICTO_API_KEY"**
检查系统环境变量或 `.env` 中是否配置了 Key。修改环境变量后需要重新打开终端、重启 Streamlit。

**调用接口报 401 / 403**
Key 无效、过期或额度不足，请到 AGICTO 控制台确认。

**上传 PDF 提示没有提取到文字**
大概率是扫描版 PDF（整页是图片），需要 OCR 才能识别，本项目未集成 OCR。

**TXT 打开是乱码**
程序会依次尝试 UTF-8、GB18030、GBK、Big5。如果仍乱码，可能是少见的编码，可先用记事本另存为 UTF-8 再上传。

**端口 8501 被占用**

```bat
.venv\Scripts\streamlit.exe run app.py --server.port 8502
```

**数据存在哪里？如何彻底重置？**
向量数据在 `data/chroma/`。可以点击界面中的「清空知识库」，或停止程序后删除该目录。删除时如果提示文件被占用，请先关闭正在运行的 Streamlit。

**可以换别的模型吗？**
可以。修改 `.env` 中的 `CHAT_MODEL` / `EMBEDDING_MODEL`，并确认服务商兼容 OpenAI 接口。

## 后续可扩展方向

- 引入重排序模型（Rerank）提升检索精度
- 混合检索权重可调（当前 RRF 只看排名，可扩展为加权分数融合）
- 扫描版 PDF 的 OCR 支持
- 对话历史摘要压缩，支持更长的多轮对话
- Docker 部署与多用户鉴权
- 检索效果评测集，量化 Recall@K 与答案准确率
