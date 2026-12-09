"""
节点 ②：Requirement Checker（需求完整性检查）
==============================================
职责：判断需求够不够规划行程；不够就返回 missing_fields 让流程结束并追问用户。

这是一个「纯代码节点」，不调用大模型。原因很简单：
判断"目的地是不是空"不需要智能，用 if 判断更准、更快、更便宜。
这也是 LangGraph 相比「一个超级 Prompt」的优势——该用代码的地方就用代码。

完整性问题分两种：
1. 硬缺失（目的地、天数）→ 没法规划，必须打断，返回 missing_fields
2. 软缺失（预算、人数、兴趣、出发地）→ 用合理默认值补上，并在 assumptions 里注明
   这样用户不会因为"忘了说预算"就被卡住。
"""

from __future__ import annotations

import logging

from src.prompts import CLARIFY_TEMPLATE
from src.schemas import TravelRequirements
from src.state import TravelState, make_log

logger = logging.getLogger("agent.nodes.checker")

STEP_NAME = "requirement_checker"


def _apply_defaults(req: TravelRequirements) -> TravelRequirements:
    """
    给缺失但不致命的信息补默认值，并把补了什么写进 assumptions。

    注意：预算没有默认值。不知道用户预算时，宁可不知道，
    也不要假设一个数字然后告诉他"你不用超支"。
    """
    updates: dict = {}
    assumptions = list(req.assumptions)

    def already_mentioned(keyword: str) -> bool:
        """模型自己可能已经写过类似的话，避免重复提醒。"""
        return any(keyword in a for a in assumptions)

    if req.travelers is None:
        updates["travelers"] = 1
        if not already_mentioned("人数"):
            assumptions.append("未提供出行人数，按 1 人估算")

    if not req.interests and not already_mentioned("兴趣"):
        assumptions.append("未提供兴趣偏好，按综合热门推荐安排")

    if req.budget is None and not already_mentioned("预算"):
        assumptions.append("未提供预算，不做超支判断")

    if req.origin is None and not already_mentioned("出发城市"):
        assumptions.append("未提供出发城市，城际交通费用无法估算")

    # 去重，避免模型自己也写了同样的话
    updates["assumptions"] = list(dict.fromkeys(assumptions))

    return req.model_copy(update=updates)


def checker_node(state: TravelState) -> dict:
    """LangGraph 节点：检查硬缺失字段，有缺失就返回 missing_fields。"""
    requirements = state.get("requirements")

    # 上游解析失败或没有结果：当成全部关键信息缺失
    if requirements is None:
        fields = ["目的地", "旅行天数"]
        question = CLARIFY_TEMPLATE.format(fields="、".join(fields))
        return {
            "missing_fields": fields,
            "step": STEP_NAME,
            "execution_log": [
                make_log(STEP_NAME, "信息不足，需要用户补充", question, level="warning")
            ],
        }

    missing = requirements.missing_in_chinese()

    if missing:
        question = CLARIFY_TEMPLATE.format(fields="、".join(missing))
        logger.info("需求不完整，缺少：%s", missing)
        return {
            "missing_fields": missing,
            "step": STEP_NAME,
            "execution_log": [
                make_log(STEP_NAME, "信息不足，需要用户补充", question, level="warning")
            ],
        }

    # 信息足够：补默认值，继续往下走
    requirements = _apply_defaults(requirements)
    logger.info("需求检查通过，已应用 %d 条假设", len(requirements.assumptions))

    detail = f"目的地 {requirements.destination}，{requirements.days} 天，"
    detail += f"{requirements.travelers} 人"
    if requirements.assumptions:
        detail += f"；共 {len(requirements.assumptions)} 条假设"

    return {
        "requirements": requirements,
        "missing_fields": [],
        "step": STEP_NAME,
        "execution_log": [make_log(STEP_NAME, "需求检查通过", detail)],
    }
