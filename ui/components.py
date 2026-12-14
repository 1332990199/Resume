"""
界面渲染组件
=============
只负责「把数据画出来」，不包含任何业务逻辑。

拆出来的好处：
- app.py 保持在 200 行以内，读起来是页面结构，不是一堆 st.markdown；
- 想改卡片样式只动这里，不用碰流程代码；
- 以后换成 FastAPI + 前端页面，这里的思路可以直接照搬。
"""

from __future__ import annotations

import streamlit as st

from src.schemas import BudgetBreakdown, DayPlan, ReviewResult, TravelPlan

KIND_ICONS = {"attraction": "🏯", "meal": "🍜", "transport": "🚕", "rest": "☕"}
KIND_LABELS = {"attraction": "景点", "meal": "用餐", "transport": "交通", "rest": "自由活动"}


def _money(value: float | None) -> str:
    return "—" if value is None else f"{value:g} 元"


# ---------------------------------------------------------------- 执行过程


def render_execution_log(logs, step: str = "") -> None:
    """把执行日志画成一条时间线。用于「生成完成后的回看」。"""
    with st.expander("🤖 Agent 执行过程", expanded=False):
        for log in logs:
            icon = {"info": "🔹", "warning": "⚠️", "error": "❌"}.get(log.level, "🔹")
            st.markdown(f"{icon} **{log.title}**  \n<small>{log.detail}</small>", unsafe_allow_html=True)


# ---------------------------------------------------------------- 每日行程卡片


def render_day_card(day: DayPlan) -> None:
    """一天一张卡片：标题栏 + 时间线。"""
    with st.container(border=True):
        left, mid, right = st.columns([4, 1, 1])
        left.markdown(f"### 第 {day.day} 天 · {day.theme or '自由安排'}")
        mid.metric("预计花费", _money(day.daily_cost))
        right.metric("活动时长", f"{day.total_hours:g} 小时")

        for act in day.activities:
            icon = KIND_ICONS.get(act.kind, "•")
            kind = KIND_LABELS.get(act.kind, act.kind)
            cost = f"　`{_money(act.cost)}`" if act.cost is not None else ""
            st.markdown(f"{icon} **{act.time_slot}**　{act.name} · {kind}{cost}")
            if act.description:
                st.caption(act.description)
            if act.source_url:
                st.markdown(f"<small>来源：<a href='{act.source_url}' target='_blank'>{act.source_url}</a></small>",
                            unsafe_allow_html=True)

        if day.notes:
            st.caption(f"备注：{day.notes}")


def render_itinerary(plan: TravelPlan) -> None:
    st.markdown("## 🗓️ 每日行程")
    if plan.itinerary.summary:
        st.info(plan.itinerary.summary)
    for day in plan.itinerary.days:
        render_day_card(day)

    if plan.itinerary.warnings:
        with st.expander("行程调整说明", expanded=False):
            for w in plan.itinerary.warnings:
                st.markdown(f"- {w}")


# ---------------------------------------------------------------- 预算


def render_budget(budget: BudgetBreakdown) -> None:
    st.markdown("## 💰 预算明细")

    cols = st.columns(3)
    cols[0].metric("总花费", f"{budget.total:g} 元")
    cols[1].metric("人均", f"{budget.per_person:g} 元")
    if budget.budget is not None:
        delta = f"超支 {budget.overspend:g} 元" if budget.overspend else "在预算内"
        cols[2].metric(f"预算 {budget.budget:g} 元", delta,
                       delta_color="inverse" if budget.overspend else "normal")

    if budget.within_budget is False:
        st.error(f"⚠️ 已超出预算 {budget.overspend:g} 元，建议减少收费景点或调整住宿档次。")
    elif budget.within_budget is True:
        st.success(f"✅ 在预算内，还剩 {budget.budget - budget.total:g} 元。")

    rows = [
        {"项目": "城际交通", "金额（元）": round(budget.transport)},
        {"项目": "住宿", "金额（元）": round(budget.accommodation)},
        {"项目": "餐饮", "金额（元）": round(budget.food)},
        {"项目": "门票", "金额（元）": round(budget.tickets)},
        {"项目": "市内交通", "金额（元）": round(budget.local_transport)},
        {"项目": "其他", "金额（元）": round(budget.other)},
        {"项目": "合计", "金额（元）": round(budget.total)},
    ]
    st.table(rows)

    if budget.unknown_prices:
        with st.expander(f"未计价项目（{len(budget.unknown_prices)} 项）"):
            for item in budget.unknown_prices:
                st.markdown(f"- {item}")

    if budget.assumptions:
        with st.expander("估算说明"):
            for a in budget.assumptions:
                st.markdown(f"- {a}")


# ---------------------------------------------------------------- 推荐


def render_recommendations(plan: TravelPlan) -> None:
    st.markdown("## 📍 景点与美食推荐")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 🏯 景点")
        for a in plan.attractions:
            price = "免费" if a.ticket_price == 0 else (
                f"{a.ticket_price:g} 元" if a.ticket_price is not None else "价格未知"
            )
            with st.container(border=True):
                city = f"`{a.city}`　" if a.city else ""
                st.markdown(f"**{a.name}**　{city}`{a.category}`　门票 {price}")
                if a.description:
                    st.caption(a.description[:80])
                st.markdown(f"[查看来源]({a.url})")

    with col_right:
        st.markdown("#### 🍜 美食")
        for r in plan.restaurants:
            cost = f"人均 {r.avg_cost:g} 元" if r.avg_cost is not None else "人均未知"
            with st.container(border=True):
                city = f"`{r.city}`　" if r.city else ""
                st.markdown(f"**{r.name}**　{city}`{r.cuisine or '综合'}`　{cost}")
                if r.specialties:
                    st.caption("招牌：" + "、".join(r.specialties))
                st.markdown(f"[查看来源]({r.url})")


# ---------------------------------------------------------------- 评审


def render_review(review: ReviewResult | None) -> None:
    if review is None:
        return

    st.markdown("## 🔍 行程评审")
    if review.is_reasonable:
        st.success(f"评审得分 {review.score} 分，行程整体可用。")
    else:
        st.warning(f"评审得分 {review.score} 分，仍有需要留意的问题。")

    if review.problems:
        with st.expander(f"发现的问题（{len(review.problems)} 条）", expanded=not review.is_reasonable):
            for p in review.problems:
                st.markdown(f"- {p}")

    if review.suggestions:
        with st.expander(f"优化建议（{len(review.suggestions)} 条）"):
            for s in review.suggestions:
                st.markdown(f"- {s}")


# ---------------------------------------------------------------- 来源


def render_sources(plan: TravelPlan) -> None:
    with st.expander(f"📚 全部信息来源（{len(plan.sources)} 条）"):
        for i, s in enumerate(plan.sources, start=1):
            st.markdown(f"{i}. [{s.title}]({s.url})")
