"""
节点 ①：Input Analyzer（需求解析）
===================================
职责：把用户的一句话，变成结构化的 TravelRequirements。

这个节点只做一件事：调用大模型做结构化抽取，然后记录日志。
不做校验、不做默认值——那些是下一个节点（checker）的工作。
节点越单一，出错时越好定位。
"""

from __future__ import annotations

import logging

from src.llm import invoke_structured
from src.prompts import ANALYZER_SYSTEM, build_analyzer_prompt
from src.schemas import TravelRequirements
from src.state import TravelState, make_log

logger = logging.getLogger("agent.nodes.analyzer")

STEP_NAME = "input_analyzer"


def _describe(req: TravelRequirements) -> str:
    """把解析结果压成一句话，用于执行日志和调试。"""
    parts = [f"目的地：{req.destination or '未识别'}"]
    parts.append(f"天数：{req.days or '未识别'}")
    parts.append(f"预算：{req.budget:g} 元" if req.budget else "预算：未提供")
    parts.append(f"人数：{req.travelers or '未识别'}")
    parts.append(f"兴趣：{'、'.join(req.interests) if req.interests else '未提供'}")
    if req.origin:
        parts.append(f"出发地：{req.origin}")
    return "｜".join(parts)


def analyzer_node(state: TravelState) -> dict:
    """LangGraph 节点：输入 State，返回需要更新的字段。"""
    user_input = (state.get("user_input") or "").strip()

    # ---------- 边界检查：空输入直接返回错误，不浪费一次模型调用 ----------
    if not user_input:
        logger.warning("用户输入为空")
        return {
            "error": "输入为空，请描述你的旅行计划",
            "step": STEP_NAME,
            "execution_log": [make_log(STEP_NAME, "需求解析失败", "输入为空", level="error")],
        }

    logger.info("开始解析需求：%s", user_input[:50])

    try:
        requirements = invoke_structured(
            TravelRequirements,
            build_analyzer_prompt(user_input),
            system=ANALYZER_SYSTEM,
            temperature=0,  # 抽取任务要稳定，不要创造力
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("需求解析失败")
        return {
            "error": f"抱歉，没能理解你的需求（{type(e).__name__}）。请换个说法再试一次。",
            "step": STEP_NAME,
            "execution_log": [
                make_log(STEP_NAME, "需求解析失败", f"{type(e).__name__}: {e}", level="error")
            ],
        }

    logger.info("解析结果：%s", _describe(requirements))

    return {
        "requirements": requirements,
        "step": STEP_NAME,
        "execution_log": [
            make_log(STEP_NAME, "已理解你的需求", _describe(requirements))
        ],
    }
