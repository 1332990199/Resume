"""
Agent 状态定义（LangGraph State）
=================================
State 是整个工作流的「公共内存」：每个节点读它、改它、再传下去。

三个关键规则（初学者最容易搞错的地方）：
1. 节点返回的是「补丁」，不是完整 State。只返回你改过的字段。
2. 普通字段是「后写覆盖」：后一个节点返回同名字段，就会覆盖前面的值。
3. 带 Reducer 的字段是「合并」：这里 execution_log 用 operator.add，
   每个节点返回的日志列表会和已有的拼接，而不是覆盖。

用法：
    graph.invoke(initial_state("帮我规划成都三日游..."))
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from src.schemas import (
    BudgetBreakdown,
    Itinerary,
    LogEntry,
    ReviewResult,
    RouteDraft,
    SearchBundle,
    TravelPlan,
    TravelRequirements,
)


class TravelState(TypedDict, total=False):
    """
    total=False 表示所有字段都是可选的。
    原因：工作流跑到第一步时，后面十几个字段还不存在，
    如果强制要求全部字段存在，图根本启动不了。
    """

    # ---------- 输入 ----------
    user_input: str
    """用户原始输入，永远不改，方便前端回显和调试。"""

    # ---------- 中间产物 ----------
    requirements: TravelRequirements | None
    """① analyzer 产出：结构化需求"""

    missing_fields: list[str]
    """② checker 产出：缺失的必需字段（中文名），非空说明要打断流程问用户"""

    search_results: SearchBundle | None
    """③ searcher 产出：景点 + 美食 + 旅游信息，全部带真实 URL"""

    draft: RouteDraft | None
    """④ planner 产出：模型选的编号草稿"""

    itinerary: Itinerary | None
    """④ planner 内部调用 generate_itinerary 后得到的完整行程"""

    budget: BudgetBreakdown | None
    """⑤ budgeter 产出：预算明细"""

    review: ReviewResult | None
    """⑥ reviewer 产出：评审结果"""

    revision_count: int
    """重排次数。reviewer 判断不通过时 +1，到上限强制放行，防止死循环"""

    # ---------- 最终输出 ----------
    final_plan: TravelPlan | None
    """⑦ writer 产出：最终计划（含 Markdown）"""

    # ---------- 过程与异常 ----------
    execution_log: Annotated[list[LogEntry], operator.add]
    """
    执行日志。注意这里的 Annotated：
    左边是类型，右边是「合并方式」——operator.add 表示列表拼接。
    这是全项目唯一会累加的字段，前端靠它实时展示 Agent 在干嘛。
    """

    step: str
    """当前节点名，用于前端进度条和日志"""

    error: str | None
    """致命错误信息。非空时图会短路到 END，把错误展示给用户"""


def initial_state(user_input: str, requirements: TravelRequirements | None = None) -> TravelState:
    """
    创建图的初始状态。

    参数 requirements 用于「修改偏好后重新规划」：
    前端把上次的需求改一改传进来，就能跳过需求解析直接重排。
    """
    state: TravelState = {
        "user_input": user_input,
        "requirements": requirements,
        "missing_fields": [],
        "search_results": None,
        "draft": None,
        "itinerary": None,
        "budget": None,
        "review": None,
        "revision_count": 0,
        "final_plan": None,
        "execution_log": [],
        "step": "start",
        "error": None,
    }
    return state


def make_log(step: str, title: str, detail: str = "", level: str = "info") -> LogEntry:
    """生成一条执行日志的快捷函数，节点里用它记录进度。"""
    return LogEntry(step=step, title=title, detail=detail, level=level)  # type: ignore[arg-type]
