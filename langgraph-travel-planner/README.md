# 智能旅行规划 Agent（LangGraph）

基于 **LangGraph** 的多节点旅行规划助手。用户用一句自然语言描述旅行需求，系统自动完成：
需求解析 → 完整性校验 → 联网搜索景点与美食 → 按天规划路线 → 预算估算 → 行程评审（必要时重排）→ 生成可下载的旅行计划。

所有景点、餐厅和价格都来自**实时搜索结果**，并保留可点击的来源链接。

> 核心原则：**模型负责判断与表达，代码负责计算与校验。**

![旅行规划界面](assets/chat.png)

![agent执行过程](assets/progress.png)

![每日行程卡片](assets/itinerary.png)

![预算明细](assets/budget.png)

---

## 目录

- [功能特性](#功能特性)
- [架构](#架构)
- [工作流](#工作流)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [核心设计](#核心设计)
- [配置说明](#配置说明)
- [已知局限](#已知局限)
- [后续规划](#后续规划)

---

## 功能特性

| 能力 | 说明 |
| --- | --- |
| 自然语言理解 | 从一句话中抽取目的地、天数、预算、人数、兴趣、出发地、节奏 |
| 需求完整性检查 | 缺少目的地或天数时中断并追问；次要信息用默认值补齐并明确标注假设 |
| 真实工具调用 | 大模型通过 Function Calling 自主决定调用哪个搜索工具、用什么搜索词 |
| 数据可溯源 | 每个景点/餐厅都带 `url`，每条价格都要求原文依据，对不上就丢弃 |
| 自动排程 | 按天排时间、留交通缓冲、控制每日游玩强度、自动去重 |
| 预算核算 | 纯 Python 计算，明细逐项可核对，超支自动预警 |
| 自我评审 | 代码查硬伤 + 模型审质量；不通过则带着问题重排（上限 2 次） |
| 重新规划 | 修改预算/兴趣/节奏后复用已有搜索结果，仅重排路线 |
| 结果导出 | 自动保存 Markdown 与 JSON，前端支持下载 |

---

## 架构

```
┌──────────────────────────────────────────────────────────┐
│ 表现层   app.py + ui/components.py                       │
│          Streamlit 表单 / 进度流 / 行程卡片 / 预算明细     │
├──────────────────────────────────────────────────────────┤
│ 编排层   src/graph.py                                    │
│          StateGraph 装配、入口分流、条件路由               │
├──────────────────────────────────────────────────────────┤
│ 节点层   src/nodes/  7 个节点，一个节点一个文件            │
│          每个节点：读 State → 做一件事 → 返回状态补丁       │
├──────────────────────────────────────────────────────────┤
│ 能力层   src/tools/  搜索 / 预算 / 行程组装                │
│          可脱离工作流单独调用与测试                        │
├──────────────────────────────────────────────────────────┤
│ 契约层   src/schemas.py + src/state.py                   │
│          Pydantic 数据模型 + LangGraph State 定义          │
├──────────────────────────────────────────────────────────┤
│ 基础设施 config.py / src/llm.py / src/logger.py           │
│          配置、模型实例、日志的唯一出口                     │
└──────────────────────────────────────────────────────────┘
```

---

## 工作流

```
                        ┌──────────┐
                        │  START   │
                        └────┬─────┘
                             │ 入口分流：带搜索结果 → 直接重排
                             ▼
                 ┌────────────────────────┐
                 │ ① input_analyzer       │  LLM 结构化输出
                 └───────────┬────────────┘
                             ▼
                 ┌────────────────────────┐
                 │ ② requirement_checker  │  纯代码校验
                 └───────────┬────────────┘
             缺关键信息 ──────┤
                    ▼        │ 信息完整
                 ┌──────┐    ▼
                 │ END  │  ┌────────────────────────┐
                 └──────┘  │ ③ travel_search        │
                           │   Tool Calling 循环     │
                           └───────────┬────────────┘
                                       ▼
                           ┌────────────────────────┐
                           │ ④ route_planner        │◄───┐
                           │   模型只输出编号         │    │
                           └───────────┬────────────┘    │
                                       ▼                  │
                           ┌────────────────────────┐    │
                           │ ⑤ budget_analyzer      │    │
                           └───────────┬────────────┘    │
                                       ▼                  │
                           ┌────────────────────────┐    │
                           │ ⑥ plan_reviewer        │    │
                           └───────────┬────────────┘    │
                     需重排且未超上限 ────┼─────────────────┘
                                       │ 通过 / 达到上限
                                       ▼
                           ┌────────────────────────┐
                           │ ⑦ output_generator     │
                           └───────────┬────────────┘
                                       ▼
                                     ┌─────┐
                                     │ END │
                                     └─────┘
```

**三处条件分支**

1. `checker → END`：需求不全时中断，把缺失字段回传前端追问
2. `reviewer → planner`：评审不通过时带着具体问题重排，`revision_count` 上限 2 次
3. `START → planner`：页面点「重新规划」时跳过解析与搜索，直接重排

---

## 快速开始

### 1. 环境要求

- Python 3.11+
- 可访问的大模型服务（OpenAI 兼容接口，本项目使用 AGICTO + `deepseek-v4-flash`）
- [Tavily](https://tavily.com/) 搜索 API Key

### 2. 安装

```bash
cd "langgraph-travel-planner"

python -m venv .venv
# Windows
.venv/Scripts/activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. 配置环境变量

系统环境变量或项目根目录的 `.env`（模板见 `.env.example`）：

```bash
AGICTO_API_KEY=sk-xxxx
AGICTO_BASE_URL=https://api.agicto.cn/v1
AGICTO_MODEL=deepseek-v4-flash
TAVILY_API_KEY=tvly-xxxx
```

> 代码中不存在任何硬编码 Key。`python-dotenv` 不会覆盖已存在的系统环境变量。

### 4. 环境自检

```bash
python scripts/check_env.py
```

四项全部通过（配置、日志、大模型、搜索）再继续。

### 5. 命令行运行

```bash
python scripts/run_cli.py
python scripts/run_cli.py "从西安出发，杭州四天，三个人，预算8000，喜欢自然风景"
```

### 6. Web 界面

```bash
streamlit run app.py
```

浏览器打开 `http://localhost:8501`。首次生成约 2-3 分钟（联网搜索 + 模型规划 + 可能的评审重排）。

### 7. 自检与演示脚本

```bash
python scripts/selfcheck.py        # 一键自检，不联网
python scripts/check_schemas.py    # 数据契约，不联网
python scripts/check_tools.py      # 工具层（搜索部分会联网）
python scripts/demo_analysis.py    # 需求解析与校验
python scripts/demo_planning.py    # 搜索与规划
python scripts/run_cli.py          # 完整工作流
```

改完代码先跑 `selfcheck.py`（六项检查，约 10 秒），再跑需要联网的检查。

---

## 项目结构

```
langgraph-travel-planner/
├── app.py                    # Streamlit 入口：只负责页面结构与流程调用
├── config.py                 # 全项目唯一读取环境变量的地方
├── requirements.txt
├── .env.example
│
├── src/
│   ├── state.py              # TravelState（LangGraph 状态定义）
│   ├── schemas.py            # 15 个 Pydantic 数据模型
│   ├── llm.py                # 模型工厂 + 结构化输出降级
│   ├── prompts.py            # 全部提示词集中管理
│   ├── graph.py              # StateGraph 装配与路由
│   ├── storage.py            # 计划保存（Markdown + JSON）
│   ├── logger.py             # 日志配置
│   │
│   ├── nodes/                # 7 个节点
│   │   ├── analyzer.py       # ① 需求解析
│   │   ├── checker.py        # ② 完整性检查（纯代码）
│   │   ├── searcher.py       # ③ 工具调用循环
│   │   ├── planner.py        # ④ 路线规划
│   │   ├── budgeter.py       # ⑤ 预算分析
│   │   ├── reviewer.py       # ⑥ 行程评审
│   │   └── writer.py         # ⑦ 输出生成
│   │
│   └── tools/
│       ├── search.py         # 3 个搜索工具（Tavily + 结构化抽取 + 校验）
│       ├── budget.py         # calculate_budget（纯 Python）
│       ├── itinerary.py      # generate_itinerary（纯 Python）
│       └── executor.py       # 工具注册表与 Tool Call 执行
│
├── ui/components.py          # 卡片、预算表、推荐列表渲染
├── scripts/                  # 自检与演示脚本
├── outputs/                  # 生成的计划（Markdown + JSON）
└── logs/                     # 运行日志
```

---

## 核心设计

### 1. 防幻觉：模型只能"选编号"，不能"写事实"

模型在规划时看不到景点名称，只能从清单中选 `A3`、`R1` 这样的编号。名称、地址、价格、链接全部由代码根据编号回填。
即使模型产生幻觉，也无法凭空构造一个不存在的景点。

### 2. 价格溯源：三重要求，对不上就丢弃

搜索结果摘要 → 模型抽取时不只填价格，还要抄写 `price_evidence`（原文依据句）。代码校验：

1. 依据句必须能在搜索结果中逐字找到（去掉空白比对）
2. 依据句里必须有这个数字
3. 依据句里必须有价格语境词（门票/票价/人均）

任一条件不满足，价格清零并标记 `unknown`，同时写入日志。**宁可没有价格，也不给错的价格。**

### 3. 计算归代码：预算、时长、去重不经过模型

- `calculate_budget`：规则表 + 实际门票/餐饮，逐项加总并自校验（合计必须等于各项之和）
- `generate_itinerary`：排时间、去重、按节奏压缩单日强度、控制最晚结束时间
- `reviewer` 先用代码查硬伤（空日程、超 12 小时、超支 15%），再让模型审主观质量

### 4. 结构化输出两级降级

`with_structured_output`（Function Calling）→ 失败则解析模型返回的纯文本 JSON（剥掉代码块标记）→ 仍失败切换到 JSON Mode → 最后才抛错由节点兜底。

实测中 `deepseek-v4-flash` 偶尔会以文本形式返回带 ` ```json ` 的 JSON，第一级即可挽救，避免多花一次调用。

### 5. 重排循环可控

- `revision_count` 计数，上限 `MAX_REVISION=2`
- 代码检出的硬伤、模型评分低于 60 分，都会触发重排
- 规划节点自身还有"重试一次 → 确定性兜底方案"的两级保底
- 任何节点抛错都会写入 `state.error`，路由统一短路到 `END`

### 6. 状态管理：补丁 + Reducer

节点只返回自己修改的字段（补丁），LangGraph 负责合并。
唯一使用 reducer 的字段是 `execution_log`（`Annotated[list, operator.add]`），前端据此增量渲染执行进度。

---

## 配置说明

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `AGICTO_API_KEY` | 必填 | 大模型 API Key |
| `AGICTO_BASE_URL` | `https://api.agicto.cn/v1` | OpenAI 兼容接口地址 |
| `AGICTO_MODEL` | `deepseek-v4-flash` | 模型名 |
| `TAVILY_API_KEY` | 必填 | 搜索 API Key |
| `LLM_TEMPERATURE` | `0.2` | 抽取类任务实际使用 0 |
| `MAX_REVISION` | `2` | 评审重排上限 |
| `MAX_TOOL_ROUNDS` | `3` | 单次搜索最多工具调用轮数 |
| `LOG_LEVEL` | `INFO` | 日志级别 |

---

## 已知局限

| 局限 | 影响 | 计划 |
| --- | --- | --- |
| 没有景点间距离数据 | 同一天的景点可能相距较远，评审会发现但无法自动修正 | 接入高德/百度地图距离矩阵 |
| 价格只做溯源，不做事实校验 | 来源页面本身写错时无法识别 | 多来源交叉验证 / 官方票务 API |
| 城际交通未计入预算 | 总花费不含往返大交通 | 接入 12306 或航班搜索 |
| 无缓存与持久化 | 每次生成都重新搜索 | Redis 缓存 SearchBundle |
| 单元测试覆盖有限 | 主要靠自检脚本 | 补充 pytest + 固定搜索快照 |

---

## 后续规划

- 地图距离矩阵，按地理邻近度自动分组景点
- 搜索结果的语义检索（预留了 `text-embedding-v4` 配置）
- 异步并发搜索，缩短首屏等待
- 建立评测集：固定 20 条需求，对比不同提示词与模型的规划质量
- 支持多方案对比（经济型 / 舒适型）

---

## License

MIT
