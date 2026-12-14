"""
节点 ④：Route Planner（路线规划）
==================================
职责分两半：

1. 让模型做它擅长的：从清单里挑景点、按天分组、起主题、考虑地理和兴趣搭配。
   注意模型输出的 RouteDraft 里**只有编号**，没有景点名——它没有机会编造。

2. 让代码做它擅长的：把编号翻译成真实地点、排时间、校验天数、去重。
   这一步在 generate_itinerary 工具里完成。

失败处理：
- 第一次规划失败（模型输出不合规 / 天数不对）→ 带着错误信息让模型改一次
- 第二次还失败 → 用确定性兜底方案（把景点平均分配给每天），保证流程能继续
"""

from __future__ import annotations

import logging

from src.llm import invoke_structured
from src.prompts import PLANNER_SYSTEM, build_planner_prompt
from src.schemas import (
    DayDraft,
    RouteDraft,
    SearchBundle,
    TravelRequirements,
)
from src.state import TravelState, make_log
from src.tools.itinerary import generate_itinerary

logger = logging.getLogger("agent.nodes.planner")

STEP_NAME = "route_planner"


def _attraction_lines(bundle: SearchBundle) -> str:
    lines = []
    for a in bundle.attractions:
        if a.ticket_price is None:
            price = "价格未知"
        elif a.ticket_price == 0:
            price = "免费"
        else:
            price = f"{a.ticket_price:g}元"
        desc = f"：{a.description[:30]}" if a.description else ""
        city = f"{a.city}·" if a.city else ""
        lines.append(
            f"{a.id}. {a.name}（{city}{a.category}，{price}，建议 {a.recommended_hours:g} 小时）{desc}"
        )
    return "\n".join(lines)


def _restaurant_lines(bundle: SearchBundle) -> str:
    lines = []
    for r in bundle.restaurants:
        cost = f"人均{r.avg_cost:g}元" if r.avg_cost is not None else "人均未知"
        cuisine = f"，{r.cuisine}" if r.cuisine else ""
        city = f"{r.city}·" if r.city else ""
        lines.append(f"{r.id}. {city}{r.name}（{cuisine}{cost}）")
    return "\n".join(lines)


def _fallback_draft(bundle: SearchBundle, days: int) -> RouteDraft:
    """
    兜底方案：不依赖模型，把景点按天轮流分配，餐厅每天两家。
    目的是"有总比没有好"——宁可给一份平庸的行程，也不要让用户拿到报错。
    """
    day_drafts = []
    for d in range(days):
        attraction_ids = [
            a.id for i, a in enumerate(bundle.attractions) if i % days == d
        ][:3]
        restaurant_ids = [
            r.id for i, r in enumerate(bundle.restaurants) if (i // 2) % days == d
        ][:2]
        day_drafts.append(
            DayDraft(
                day=d + 1,
                theme="综合游览",
                attraction_ids=attraction_ids,
                restaurant_ids=restaurant_ids,
                notes="系统兜底方案，建议手动调整",
            )
        )
    return RouteDraft(days=day_drafts, summary="按清单顺序平均分配的备用方案")


def _budget_hint(requirements: TravelRequirements) -> str:
    """
    把预算翻译成模型能直接执行的选点建议。
    只说"预算 2000 元"，模型没有概念；说"人均每天 333 元，餐厅人均控制在 80 以内"，
    它才知道该挑哪一档。
    """
    if not (requirements.budget and requirements.days and requirements.travelers):
        return "用户未提供预算，按舒适标准安排即可。"

    per_person_day = requirements.budget / requirements.days / requirements.travelers
    if per_person_day < 350:
        advice = "预算非常紧张：只选免费景点，餐厅人均控制在 50 元以内"
    elif per_person_day < 500:
        advice = "预算偏紧：优先免费或低价景点，餐厅人均控制在 80 元以内，避免连续几顿火锅"
    elif per_person_day < 700:
        advice = "预算适中：可安排 1-2 个收费景点，餐厅人均 120 元以内"
    else:
        advice = "预算宽裕，可以在兴趣匹配的前提下自由安排"
    return f"人均每天约 {per_person_day:.0f} 元（含住宿与餐饮）。{advice}。"


def _cheap_options(bundle: SearchBundle) -> str:
    """
    把「免费的景点」和「人均最低的几家餐厅」单独列出来。

    实测发现：只说"控制预算"，模型仍然会挑贵餐厅——它不知道哪家便宜。
    直接把省钱选项摆到面前，比任何提示词技巧都管用。
    """
    free = [f"{a.id} {a.name}" for a in bundle.attractions if a.ticket_price == 0]
    cheap = sorted(
        [r for r in bundle.restaurants if r.avg_cost is not None], key=lambda r: r.avg_cost
    )[:4]

    lines = []
    if free:
        lines.append("免费景点：" + "、".join(free[:5]))
    if cheap:
        lines.append(
            "低价餐厅：" + "、".join(f"{r.id} {r.name}(人均{r.avg_cost:g}元)" for r in cheap)
        )
    return "\n".join(lines)


def _ask_model(
    requirements: TravelRequirements,
    bundle: SearchBundle,
    feedback: str,
) -> RouteDraft:
    """调用模型生成一份草稿。"""
    assert requirements.days is not None
    prompt = build_planner_prompt(
        days=requirements.days,
        interests=requirements.interests,
        budget=requirements.budget,
        pace=requirements.pace,
        attraction_lines=_attraction_lines(bundle),
        restaurant_lines=_restaurant_lines(bundle),
        budget_hint=_budget_hint(requirements),
        cheap_options=_cheap_options(bundle),
        feedback=feedback,
        destination=requirements.destination or "",
    )
    return invoke_structured(
        RouteDraft, prompt, system=PLANNER_SYSTEM, temperature=0.4
    )


def planner_node(state: TravelState) -> dict:
    """LangGraph 节点：生成路线草稿并组装成完整行程。"""
    requirements = state.get("requirements")
    bundle = state.get("search_results")

    if requirements is None or bundle is None or requirements.days is None:
        return {
            "error": "规划失败：缺少需求或搜索结果",
            "step": STEP_NAME,
            "execution_log": [make_log(STEP_NAME, "规划失败", "缺少前置数据", level="error")],
        }

    logs = []

    # 如果是评审后重排，把上一版的问题带给模型
    review = state.get("review")
    feedback = ""
    if review and review.problems:
        feedback = "\n".join(f"- {p}" for p in review.problems)
        logs.append(
            make_log(STEP_NAME, "根据评审意见重新规划", f"共 {len(review.problems)} 条问题")
        )

    # ---------- 第一次尝试 ----------
    draft: RouteDraft | None = None
    itinerary = None
    last_error = ""

    try:
        draft = _ask_model(requirements, bundle, feedback)
        itinerary = generate_itinerary(draft, bundle, requirements)
        logs.append(
            make_log(STEP_NAME, "模型完成选点", f"共 {len(draft.days)} 天，主题：{draft.summary or '无'}")
        )
    except Exception as e:  # noqa: BLE001
        last_error = str(e)
        logger.warning("第一次规划失败：%s", last_error)
        logs.append(make_log(STEP_NAME, "第一次规划不合规，正在让模型修正", last_error, level="warning"))

        # ---------- 第二次尝试：把错误告诉模型 ----------
        try:
            draft = _ask_model(
                requirements,
                bundle,
                feedback + f"\n上一次输出的问题：{last_error}\n请严格按天数输出，且只使用清单里的编号。",
            )
            itinerary = generate_itinerary(draft, bundle, requirements)
            logs.append(make_log(STEP_NAME, "模型修正后规划成功", f"共 {len(draft.days)} 天"))
        except Exception as e:  # noqa: BLE001
            last_error = str(e)
            logger.error("第二次规划仍然失败：%s", last_error)

    # ---------- 兜底方案 ----------
    if itinerary is None:
        draft = _fallback_draft(bundle, requirements.days)
        try:
            itinerary = generate_itinerary(draft, bundle, requirements)
            logs.append(
                make_log(
                    STEP_NAME,
                    "模型规划失败，已使用兜底方案",
                    "行程由系统按清单平均分配，建议手动调整",
                    level="warning",
                )
            )
        except Exception as e:  # noqa: BLE001
            logger.exception("兜底方案也失败")
            return {
                "error": f"无法生成行程：{e}",
                "step": STEP_NAME,
                "execution_log": logs
                + [make_log(STEP_NAME, "规划彻底失败", str(e), level="error")],
            }

    # 组装过程中的自动修复记录也展示给用户
    for warning in itinerary.warnings:
        logs.append(make_log(STEP_NAME, "行程已自动修正", warning, level="warning"))

    total_activities = sum(len(d.activities) for d in itinerary.days)
    logs.append(
        make_log(
            STEP_NAME,
            "每日行程已生成",
            f"{itinerary.total_days} 天，共 {total_activities} 项活动",
        )
    )

    return {
        "draft": draft,
        "itinerary": itinerary,
        "step": STEP_NAME,
        "execution_log": logs,
    }
