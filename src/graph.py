"""
LangGraph 工作流装配
=====================
把 7 个节点连成一张图，并定义两条条件分支。

    START
      ↓
    input_analyzer ──出错──→ END
      ↓
    requirement_checker ──缺信息──→ END（带着追问返回给用户）
      ↓
    travel_search ──出错──→ END
      ↓
    route_planner ◄──────────────┐
      ↓                          │
    budget_analyzer              │
      ↓                          │
    plan_reviewer ──需要重排且未超上限──┘
      ↓
    output_generator
      ↓
    END

为什么用条件边而不是写 if-else 函数？
因为条件边是"图"的一部分：分支会出现在可视化图里，也能被 stream 追踪到。
客户或面试官问"它怎么决定要不要重排"，你直接把图拿给他看。
"""

from __future__ import annotations

import config
from langgraph.graph import END, START, StateGraph

from src.nodes.analyzer import analyzer_node
from src.nodes.budgeter import budgeter_node
from src.nodes.checker import checker_node
from src.nodes.planner import planner_node
from src.nodes.reviewer import reviewer_node
from src.nodes.searcher import searcher_node
from src.nodes.writer import writer_node
from src.state import TravelState

# ---------------------------------------------------------------- 路由函数
# 每个函数只返回一个"字符串标签"，真正的跳转由 add_conditional_edges 的映射表决定。
# 这样做的好处：路由逻辑可以单独测试，不依赖图的内部实现。


def error_guard(state: TravelState) -> str:
    """只要有 error，就短路到 END，避免带着错误继续跑后面的节点。"""
    return "error" if state.get("error") else "ok"


def route_entry(state: TravelState) -> str:
    """
    图的入口分流：
    - 普通请求：从需求解析开始
    - 已经带着需求和搜索结果来的（前端点"重新规划"）：直接跳到路线规划，
      跳过解析和搜索，省时间也省钱
    """
    if state.get("requirements") and state.get("search_results"):
        return "replan"
    return "fresh"


def route_after_checker(state: TravelState) -> str:
    """需求不全 → 结束并追问；完整 → 继续搜索。"""
    if state.get("error"):
        return "error"
    if state.get("missing_fields"):
        return "need_input"
    return "ok"


def route_after_review(state: TravelState) -> str:
    """
    评审不通过 → 回到 planner 重排（最多 MAX_REVISION 次）；
    通过或次数用尽 → 进入输出。
    """
    if state.get("error"):
        return "error"

    review = state.get("review")
    revision_count = state.get("revision_count", 0)

    if review and review.needs_revision and revision_count < config.MAX_REVISION:
        return "revise"
    return "ok"


# ---------------------------------------------------------------- 组装


def build_graph():
    """创建并编译工作流。每次调用返回一个新的可执行图。"""
    builder = StateGraph(TravelState)

    # 1. 注册节点（名字 → 函数）
    builder.add_node("input_analyzer", analyzer_node)
    builder.add_node("requirement_checker", checker_node)
    builder.add_node("travel_search", searcher_node)
    builder.add_node("route_planner", planner_node)
    builder.add_node("budget_analyzer", budgeter_node)
    builder.add_node("plan_reviewer", reviewer_node)
    builder.add_node("output_generator", writer_node)

    # 2. 连线
    # 入口不是固定节点，而是根据 state 决定走"新建"还是"重新规划"
    builder.add_conditional_edges(
        START,
        route_entry,
        {"fresh": "input_analyzer", "replan": "route_planner"},
    )

    builder.add_conditional_edges(
        "input_analyzer",
        error_guard,
        {"ok": "requirement_checker", "error": END},
    )

    builder.add_conditional_edges(
        "requirement_checker",
        route_after_checker,
        {"ok": "travel_search", "need_input": END, "error": END},
    )

    builder.add_conditional_edges(
        "travel_search",
        error_guard,
        {"ok": "route_planner", "error": END},
    )

    builder.add_edge("route_planner", "budget_analyzer")
    builder.add_edge("budget_analyzer", "plan_reviewer")

    builder.add_conditional_edges(
        "plan_reviewer",
        route_after_review,
        {"ok": "output_generator", "revise": "route_planner", "error": END},
    )

    builder.add_conditional_edges(
        "output_generator",
        error_guard,
        {"ok": END, "error": END},
    )

    return builder.compile()


def describe_graph() -> str:
    """生成一个简短的文字版流程图，方便 README 和终端展示。"""
    return (
        "START → 需求解析 → 需求检查 ─(缺信息)→ END\n"
        "                     └─(完整)→ 搜索资料 → 路线规划 → 预算分析 → 行程评审\n"
        "                                                      ↑         │\n"
        "                                                      └(需重排)──┘\n"
        "                                                                 │(通过)\n"
        "                                                          生成计划 → END"
    )
