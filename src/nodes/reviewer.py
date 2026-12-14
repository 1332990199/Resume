"""
节点 ⑥：Plan Reviewer（行程评审）
==================================
职责：在交付前挑毛病，必要时让规划节点重排。

分工：
- 代码负责「客观事实」：某天一个活动都没有、一天超过 12 小时、预算超支 15% 以上
  ——这些不需要模型判断，写死更可靠
- 模型负责「主观质量」：地理是否折返、兴趣是否匹配、内容是否单调

只有「必须重排才能用」的问题才触发重排（revision_count +1），
小瑕疵写进 suggestions 展示给用户即可。重排要花 1-2 分钟，不能滥用。
"""

from __future__ import annotations

import logging

import config
from src.llm import invoke_structured
from src.prompts import REVIEWER_SYSTEM, build_reviewer_prompt
from src.schemas import BudgetBreakdown, Itinerary, ReviewResult
from src.state import TravelState, make_log

logger = logging.getLogger("agent.nodes.reviewer")

STEP_NAME = "plan_reviewer"


def _itinerary_text(itinerary: Itinerary, travelers: int) -> str:
    lines = [f"（以下花费均为 {travelers} 人合计）"]
    for day in itinerary.days:
        lines.append(
            f"第{day.day}天（{day.theme or '无主题'}，共 {day.total_hours} 小时，"
            f"预计 {day.daily_cost:.0f} 元）："
        )
        for act in day.activities:
            cost = f"共 {act.cost:.0f} 元" if act.cost is not None else "价格未知"
            lines.append(f"  {act.time_slot}  {act.name}（{act.kind}，{cost}）")
    return "\n".join(lines)


def _budget_text(budget: BudgetBreakdown, travelers: int) -> str:
    line = f"（以下金额均为 {travelers} 人合计）\n"
    line += f"总花费 {budget.total:.0f} 元，人均 {budget.per_person:.0f} 元。"
    if budget.budget is not None:
        if budget.within_budget:
            line += f"用户预算 {budget.budget:.0f} 元，未超支。"
        else:
            line += f"用户预算 {budget.budget:.0f} 元，超支 {budget.overspend:.0f} 元。"
    else:
        line += "用户未提供预算。"
    line += (
        f"\n明细：住宿 {budget.accommodation:.0f}、餐饮 {budget.food:.0f}、"
        f"门票 {budget.tickets:.0f}、市内交通 {budget.local_transport:.0f}、"
        f"其他 {budget.other:.0f}。"
    )
    if budget.unknown_prices:
        line += f"\n有 {len(budget.unknown_prices)} 项缺少价格信息。"
    return line


def _hard_problems(
    itinerary: Itinerary, budget: BudgetBreakdown, days: int
) -> list[str]:
    """代码能确定的严重问题，不需要问模型。"""
    problems: list[str] = []

    for day in itinerary.days:
        if not day.activities:
            problems.append(f"第{day.day}天没有任何安排")
        elif day.total_hours > 12:
            problems.append(f"第{day.day}天活动总时长 {day.total_hours} 小时，严重超载")

    scheduled = sum(
        1 for day in itinerary.days for act in day.activities if act.kind == "attraction"
    )
    if scheduled == 0:
        problems.append("整个行程没有安排任何景点")
    elif scheduled < days:
        problems.append(f"{days} 天只安排了 {scheduled} 个景点，内容过于单薄")

    if budget.within_budget is False and budget.budget:
        ratio = budget.overspend / budget.budget
        if ratio > 0.15:
            problems.append(
                f"预算超支 {budget.overspend:.0f} 元（超出 {ratio * 100:.0f}%），需要压缩开支"
            )

    return problems


def reviewer_node(state: TravelState) -> dict:
    """LangGraph 节点：评审行程，决定是否需要重排。"""
    requirements = state.get("requirements")
    itinerary = state.get("itinerary")
    budget = state.get("budget")

    if requirements is None or itinerary is None or budget is None:
        return {
            "error": "评审失败：缺少行程或预算",
            "step": STEP_NAME,
            "execution_log": [make_log(STEP_NAME, "评审失败", "缺少前置数据", level="error")],
        }

    objective = _hard_problems(itinerary, budget, requirements.days or 0)

    # ---------- 模型评审（失败不影响主流程）----------
    try:
        travelers = requirements.travelers or 1
        prompt = build_reviewer_prompt(
            itinerary_text=_itinerary_text(itinerary, travelers),
            budget_text=_budget_text(budget, travelers),
            interests=requirements.interests,
            days=requirements.days or len(itinerary.days),
            objective_problems=objective,
            destination=requirements.destination or "",
            pace=requirements.pace,
        )
        model_review = invoke_structured(
            ReviewResult, prompt, system=REVIEWER_SYSTEM, temperature=0
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("模型评审失败，改用规则评审：%s", e)
        model_review = ReviewResult(
            is_reasonable=not objective,
            score=60 if objective else 75,
            problems=list(objective),
            suggestions=["自动评审未能完成，建议你手动检查行程是否合适"],
            needs_revision=bool(objective),
        )

    # ---------- 合并代码结论和模型结论 ----------
    problems = list(dict.fromkeys(objective + model_review.problems))
    needs_revision = model_review.needs_revision or bool(objective)

    # 模型有时会"打低分但说可以交付"，前后矛盾。低于 60 分一律要求重排。
    if model_review.score < 60 and not needs_revision:
        logger.info("评审分数 %d 低于 60，强制要求重排", model_review.score)
        needs_revision = True
        if not problems:
            problems = ["评审得分低于 60 分，需要重新规划"]

    review = ReviewResult(
        is_reasonable=model_review.is_reasonable and not objective,
        score=min(model_review.score, 55) if objective else model_review.score,
        problems=problems,
        suggestions=model_review.suggestions,
        needs_revision=needs_revision,
    )

    current = state.get("revision_count", 0)
    new_count = current + 1 if needs_revision else current

    logs = [
        make_log(
            STEP_NAME,
            f"评审完成，得分 {review.score}",
            f"问题 {len(review.problems)} 条，建议 {len(review.suggestions)} 条",
        )
    ]
    for p in review.problems:
        logs.append(make_log(STEP_NAME, "发现问题", p, level="warning"))

    if needs_revision and new_count < config.MAX_REVISION:
        logs.append(
            make_log(
                STEP_NAME,
                f"决定重新规划（第 {new_count}/{config.MAX_REVISION} 次）",
                "把问题反馈给规划节点",
                level="warning",
            )
        )
    elif needs_revision:
        logs.append(
            make_log(
                STEP_NAME,
                "已达到重排上限，按当前版本交付",
                f"仍有 {len(review.problems)} 个问题，会在计划中提示",
                level="warning",
            )
        )

    return {
        "review": review,
        "revision_count": new_count,
        "step": STEP_NAME,
        "execution_log": logs,
    }
