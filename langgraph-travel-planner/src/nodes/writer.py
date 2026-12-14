"""
节点 ⑦：Output Generator（输出生成）
=====================================
职责：把前面所有节点产出的结构化数据，组装成一份完整的 TravelPlan，
并渲染成可读的 Markdown，最后保存到 outputs/。

这一步不调用大模型——所有文字都能从结构化数据里拼出来，
再让模型"润色"一次纯属浪费钱，还可能改坏数字。
"""

from __future__ import annotations

import logging

from src.schemas import (
    BudgetBreakdown,
    Itinerary,
    ReviewResult,
    SearchBundle,
    TravelPlan,
    TravelRequirements,
)
from src.state import TravelState, make_log
from src.storage import save_plan

logger = logging.getLogger("agent.nodes.writer")

STEP_NAME = "output_generator"

KIND_LABELS = {"attraction": "景点", "meal": "用餐", "transport": "交通", "rest": "休息"}


def _money(value: float | None) -> str:
    return "—" if value is None else f"{value:g} 元"


def _render_markdown(plan: TravelPlan, review: ReviewResult | None = None) -> str:
    """把计划渲染成 Markdown。用户下载与分享都靠它。"""
    req = plan.requirements
    lines: list[str] = [f"# {plan.title}", ""]

    # ---------- 基本信息 ----------
    meta = [f"{req.travelers or 1} 人"]
    meta.append(f"兴趣：{'、'.join(req.interests) if req.interests else '综合'}")
    if req.budget:
        meta.append(f"总预算 {req.budget:g} 元")
    if req.origin:
        meta.append(f"从 {req.origin} 出发")
    meta.append(plan.generated_at.strftime("%Y-%m-%d %H:%M") + " 生成")
    lines.append("> " + " ｜ ".join(meta))
    lines.append("")

    if plan.itinerary.summary:
        lines += [plan.itinerary.summary, ""]

    # ---------- 行程概览 ----------
    lines += ["## 一、行程概览", "", "| 日期 | 主题 | 活动数 | 预计花费 |", "| --- | --- | --- | --- |"]
    for day in plan.itinerary.days:
        lines.append(
            f"| 第 {day.day} 天 | {day.theme or '—'} | {len(day.activities)} 项 | {day.daily_cost:g} 元 |"
        )
    lines.append("")

    # ---------- 每日行程 ----------
    lines += ["## 二、每日行程", ""]
    for day in plan.itinerary.days:
        lines.append(f"### 第 {day.day} 天｜{day.theme or '自由安排'}")
        lines.append("")
        for act in day.activities:
            kind = KIND_LABELS.get(act.kind, act.kind)
            cost = f"（{_money(act.cost)}）" if act.cost is not None else ""
            source = f" [来源]({act.source_url})" if act.source_url else ""
            lines.append(f"- **{act.time_slot}**　{act.name} · {kind}{cost}{source}")
            if act.description:
                lines.append(f"  - {act.description}")
        if day.notes:
            lines.append(f"- 备注：{day.notes}")
        lines.append("")

    # ---------- 预算 ----------
    b = plan.budget
    lines += ["## 三、预算明细", "", "| 项目 | 金额 |", "| --- | --- |"]
    for label, value in [
        ("城际交通", b.transport),
        ("住宿", b.accommodation),
        ("餐饮", b.food),
        ("门票", b.tickets),
        ("市内交通", b.local_transport),
        ("其他", b.other),
    ]:
        lines.append(f"| {label} | {value:g} 元 |")
    lines.append(f"| **合计** | **{b.total:g} 元** |")
    lines.append(f"| **人均** | **{b.per_person:g} 元** |")
    lines.append("")

    if b.within_budget is True and b.budget is not None:
        lines.append(f"✅ 在预算内，还剩 {b.budget - b.total:.0f} 元。")
    elif b.within_budget is False:
        lines.append(f"⚠️ 超出预算 {b.overspend:.0f} 元，可以考虑减少收费景点或更换住宿档次。")
    lines.append("")

    if b.unknown_prices:
        lines.append("**未计入总额的项目：**")
        lines.extend(f"- {p}" for p in b.unknown_prices)
        lines.append("")

    if b.assumptions:
        lines.append("**估算说明：**")
        lines.extend(f"- {a}" for a in b.assumptions)
        lines.append("")

    # ---------- 推荐 ----------
    if plan.attractions:
        lines += ["## 四、景点推荐", ""]
        for a in plan.attractions:
            price = "免费" if a.ticket_price == 0 else (
                f"{a.ticket_price:g} 元" if a.ticket_price is not None else "价格未知"
            )
            city = f"{a.city} · " if a.city else ""
            lines.append(f"- **{city}{a.name}**（{a.category}，门票 {price}）[来源]({a.url})")
            if a.description:
                lines.append(f"  - {a.description}")
        lines.append("")

    if plan.restaurants:
        lines += ["## 五、美食推荐", ""]
        for r in plan.restaurants:
            cost = f"人均 {r.avg_cost:g} 元" if r.avg_cost is not None else "人均未知"
            cuisine = f"{r.cuisine}，" if r.cuisine else ""
            lines.append(f"- **{r.name}**（{cuisine}{cost}）[来源]({r.url})")
        lines.append("")

    # ---------- 注意事项 ----------
    notes: list[str] = []
    if plan.itinerary.warnings:
        notes.extend(plan.itinerary.warnings)
    if review and review.suggestions:
        notes.extend(review.suggestions)
    if plan.travel_tips:
        notes.extend(plan.travel_tips)
    if notes:
        lines += ["## 六、注意事项", ""]
        lines.extend(f"- {n}" for n in dict.fromkeys(notes))
        lines.append("")

    # ---------- 来源 ----------
    if plan.sources:
        lines += ["## 七、信息来源", ""]
        for i, s in enumerate(plan.sources, start=1):
            lines.append(f"{i}. [{s.title}]({s.url})")
        lines.append("")

    lines.append("---")
    lines.append("*本计划由 LangGraph 智能旅行规划 Agent 生成，价格与开放时间请以官方渠道为准。*")
    return "\n".join(lines)


def writer_node(state: TravelState) -> dict:
    """LangGraph 节点：生成最终计划并保存。"""
    requirements = state.get("requirements")
    itinerary = state.get("itinerary")
    budget = state.get("budget")
    bundle = state.get("search_results")

    if requirements is None or itinerary is None or budget is None or bundle is None:
        return {
            "error": "生成计划失败：缺少前置数据",
            "step": STEP_NAME,
            "execution_log": [make_log(STEP_NAME, "生成失败", "缺少前置数据", level="error")],
        }

    try:
        plan = TravelPlan(
            requirements=requirements,
            itinerary=itinerary,
            budget=budget,
            attractions=bundle.attractions,
            restaurants=bundle.restaurants,
            sources=bundle.all_sources(),
            travel_tips=bundle.travel_info.transport_notes + bundle.travel_info.tips,
            summary=itinerary.summary,
        )
    except Exception as e:  # noqa: BLE001
        # 约定：节点不向上抛异常，一律写进 state["error"]，前端才能给出人话提示
        logger.exception("组装 TravelPlan 失败")
        return {
            "error": f"生成计划失败：{e}",
            "step": STEP_NAME,
            "execution_log": [make_log(STEP_NAME, "生成失败", str(e)[:300], level="error")],
        }
    markdown = _render_markdown(plan, state.get("review"))
    plan = plan.model_copy(update={"markdown": markdown})

    logs = [make_log(STEP_NAME, "旅行计划已生成", f"{itinerary.total_days} 天行程，Markdown 已渲染")]

    try:
        md_path, _json_path = save_plan(plan)
        logs.append(make_log(STEP_NAME, "计划已保存", str(md_path)))
        logger.info("计划保存成功：%s", md_path)
    except Exception as e:  # noqa: BLE001
        logger.warning("保存计划失败：%s", e)
        logs.append(make_log(STEP_NAME, "计划保存失败", str(e), level="warning"))

    return {"final_plan": plan, "step": STEP_NAME, "execution_log": logs}
