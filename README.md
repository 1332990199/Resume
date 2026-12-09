# Resume Projects

两个可独立运行的 AI 应用项目，分别覆盖 **RAG 知识库问答** 与 **LangGraph 多节点 Agent** 两条技术路线。每个项目都包含完整的源码、示例数据、自检脚本和使用说明。

| 基于 RAG 的智能知识库问答 | 智能旅行规划 Agent |
| --- | --- |
| ![知识库问答界面](rag-knowledge-base-qa/assets/chat.png) | ![旅行规划界面](langgraph-travel-planner/assets/chat.png) |

---

## 1. 基于 RAG 的智能知识库问答系统

上传 PDF / TXT / DOCX 文档，系统自动完成解析、切片、向量化入库；提问时检索最相关的片段，交由大模型生成**带引用来源**的回答，解决私有文档问答中的知识边界与可追溯性问题。

- **技术栈**：Python、LangChain（LCEL）、Chroma、Streamlit、PyMuPDF、python-docx、OpenAI 兼容接口
- **核心能力**：中文友好切片、多编码识别、流式多轮问答、引用溯源到文件与页码、文档去重与按文档删除
- **项目说明**：[rag-knowledge-base-qa/README.md](rag-knowledge-base-qa/README.md)
- **源码目录**：[rag-knowledge-base-qa/](rag-knowledge-base-qa/)

## 2. 智能旅行规划 Agent（LangGraph）

用户用一句话描述旅行需求，系统通过 7 个节点完成需求解析、完整性校验、联网搜索、路线规划、预算核算、行程评审与结果生成，输出带来源链接的可下载旅行计划。

- **技术栈**：Python、LangGraph（StateGraph）、LangChain、Pydantic、Tavily、Streamlit
- **核心设计**：模型只选编号、代码回填事实；价格必须附原文依据；预算、时长、去重全部由纯 Python 计算；评审不通过时带着问题重排（上限 2 次）
- **项目说明**：[langgraph-travel-planner/README.md](langgraph-travel-planner/README.md)
- **源码目录**：[langgraph-travel-planner/](langgraph-travel-planner/)

---

## 运行说明

两个项目均需要自备 API Key（AGICTO / Tavily），通过环境变量或各项目根目录的 `.env` 配置。仓库中不包含任何密钥。

具体安装、配置和启动步骤见各项目 README 的「快速开始」。
