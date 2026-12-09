"""
节点 ⑤：Budget Analyzer（预算分析）
====================================
职责：调用 calculate_budget 算出预算明细，并判断是否超支。

注意这个节点几乎不写逻辑——真正的计算在 src/tools/budget.py。
节点的作用只有三个：取数据、调用工具、记录日志。
保持节点"薄"，是为了让计算逻辑可以被单独测试。
"""

from __future__ import annotations

import logging

from src.state import TravelState, make_log
from src.tools.budget import calculate_budget

logger = logging.getLogger("agent.nodes.budgeter")

STEP_NAME = "budget_analyzer"


def budgeter_node(state: TravelState) -> dict:
    """LangGraph 节点：计算预算明细。"""
    requirements = state.get("requirements")
    itinerary = state.get("itinerary")

    if requirements is None or itinerary is None:
        return {
            "error": "预算计算失败：缺少需求或行程",
            "step": STEP_NAME,
            "execution_log": [make_log(STEP_NAME, "预算计算失败", "缺少前置数据", level="error")],
        }

    try:
        budget = calculate_budget(requirements, itinerary)
    except Exception as e:  # noqa: BLE001
        logger.exception("预算计算失败")
        return {
            "error": f"预算计算失败：{e}",
            "step": STEP_NAME,
            "execution_log": [make_log(STEP_NAME, "预算计算失败", str(e), level="error")],
        }

    logs = [
        make_log(
            STEP_NAME,
            "预算估算完成",
            f"合计 {budget.total:.0f} 元，人均 {budget.per_person:.0f} 元",
        )
    ]

    if budget.within_budget is False:
        logs.append(
            make_log(
                STEP_NAME,
                "预算超支",
                f"超出 {budget.overspend:.0f} 元（预算 {budget.budget:.0f} 元）",
                level="warning",
            )
        )
    elif budget.within_budget is True:
        logs.append(
            make_log(STEP_NAME, "在预算范围内", f"还剩余 {budget.budget - budget.total:.0f} 元")
        )
    else:
        logs.append(make_log(STEP_NAME, "未提供预算", "无法判断是否超支"))

    if budget.unknown_prices:
        logs.append(
            make_log(
                STEP_NAME,
                "部分项目无法计价",
                f"{len(budget.unknown_prices)} 项缺少价格，已排除在总额外",
                level="warning",
            )
        )

    return {"budget": budget, "step": STEP_NAME, "execution_log": logs}
