"""
Streamlit 前端入口
===================
运行：
    .venv/Scripts/streamlit run app.py

页面结构（对应需求里的六块区域）：
1. 左侧：需求输入表单 + 重新规划
2. 生成中：Agent 执行过程实时展示
3. 每日行程卡片
4. 预算明细
5. 景点与美食推荐
6. 评审意见与信息来源

注意：这个文件只负责「页面怎么摆」和「什么时候调用图」，
渲染细节在 ui/components.py，业务流程在 src/graph.py。
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# 保证从项目根目录运行时能 import 到 src 和 ui
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.graph import build_graph  # noqa: E402
from src.schemas import SearchBundle, TravelRequirements  # noqa: E402
from src.state import initial_state, make_log  # noqa: E402
from src.storage import list_saved_plans  # noqa: E402
from ui import components as ui  # noqa: E402

# ==================== 页面配置 ====================

st.set_page_config(
    page_title="智能旅行规划 Agent",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

INTEREST_OPTIONS = [
    "美食", "本地小吃", "咖啡甜品",
    "自然风景", "户外徒步", "海滨度假",
    "历史人文", "博物馆", "艺术展览",
    "摄影", "购物", "亲子", "主题乐园", "温泉",
    "夜生活", "演出活动", "小众文艺", "城市漫步",
]
# 与 TravelRequirements 的截断上限保持一致，避免选了却被悄悄丢弃
MAX_INTERESTS = 5
PACE_OPTIONS = ["轻松", "适中", "紧凑"]
LOG_ICONS = {"info": "🔹", "warning": "⚠️", "error": "❌"}

DEFAULT_INPUT = "帮我规划一次成都三日游，预算 2000 元，两个人，喜欢美食和自然风景。"


# ==================== 工具函数 ====================


def build_user_input(
    destination: str,
    days: int,
    budget: int,
    travelers: int,
    interests: list[str],
    pace: str,
    origin: str,
    extra: str,
) -> str:
    """把表单拼成一句自然语言，交给 Agent 解析——这样才走真实的 NLP 链路。"""
    parts = [f"帮我规划一次{destination}{days}日游"]
    if budget > 0:
        parts.append(f"预算 {budget} 元")
    parts.append(f"{travelers} 人")
    if interests:
        parts.append(f"喜欢{'、'.join(interests)}")
    if origin.strip():
        parts.append(f"从{origin.strip()}出发")
    text = "，".join(parts) + f"，节奏{pace}。"
    if extra.strip():
        text += f" {extra.strip()}"
    return text


def _rebind(model_cls, value):
    """
    用当前类把 session_state 里保存的模型对象重新校验一遍。
    Streamlit 热重载模块后，旧对象不再是新类的实例，直接传给下游会报
    「Input should be a valid dictionary or instance of ...」，这里先做一次
    JSON 往返，把旧对象转成当前类。
    """
    if value is None:
        return None
    data = value.model_dump() if hasattr(value, "model_dump") else value
    return model_cls.model_validate(data)


def run_agent(state: dict, title: str = "🤖 Agent 正在规划…") -> dict:
    """
    执行工作流，并把每个节点的进度实时画出来。
    用 graph.stream(stream_mode="values")，每执行完一个节点就能拿到一份完整 State。
    """
    graph = build_graph()
    printed = 0
    final_state = state

    with st.status(title, expanded=True) as status:
        for snapshot in graph.stream(state, stream_mode="values"):
            final_state = snapshot
            logs = snapshot.get("execution_log", [])
            for log in logs[printed:]:
                icon = LOG_ICONS.get(log.level, "🔹")
                line = f"{icon} **{log.title}**"
                if log.detail:
                    line += f" — {log.detail}"
                status.write(line)
            printed = len(logs)
            current = snapshot.get("step", "")
            if current:
                status.update(label=f"正在执行：{current}")

        if final_state.get("error"):
            status.update(label="执行失败", state="error", expanded=True)
        else:
            status.update(label="✅ 规划完成", state="complete", expanded=False)

    return final_state


def render_result(result: dict) -> None:
    """渲染最终结果：六大区域。"""
    if result.get("error"):
        st.error(result["error"])
        ui.render_execution_log(result.get("execution_log", []))
        return

    if result.get("missing_fields"):
        st.warning("为了帮你规划行程，还需要补充：**" + "、".join(result["missing_fields"]) + "**")
        st.info("请在左侧补全信息后重新生成。")
        ui.render_execution_log(result.get("execution_log", []))
        return

    plan = result.get("final_plan")
    if plan is None:
        st.error("没有生成旅行计划，请稍后重试。")
        return

    # ---------- 标题区 ----------
    left, right = st.columns([2, 1])
    with left:
        st.markdown(f"# {plan.title}")
        req = plan.requirements
        meta = [f"👥 {req.travelers or 1} 人", f"🎯 {'、'.join(req.interests) or '综合'}"]
        if req.budget:
            meta.append(f"💰 预算 {req.budget:g} 元")
        if req.origin:
            meta.append(f"🚄 从{req.origin}出发")
        st.markdown("　".join(meta))
    with right:
        st.download_button(
            "⬇️ 下载计划（Markdown）",
            data=plan.markdown,
            file_name=f"{plan.title}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            "⬇️ 下载数据（JSON）",
            data=plan.model_dump_json(indent=2),
            file_name=f"{plan.title}.json",
            mime="application/json",
            use_container_width=True,
        )

    if plan.budget.within_budget is False:
        st.warning(
            f"⚠️ 这份计划超出预算 {plan.budget.overspend:g} 元。"
            "可以在左侧调整预算或兴趣后点「重新规划」。"
        )

    st.divider()

    # ---------- 每日行程 ----------
    ui.render_itinerary(plan)

    # ---------- 预算 ----------
    ui.render_budget(plan.budget)

    # ---------- 推荐 ----------
    ui.render_recommendations(plan)

    # ---------- 评审 ----------
    ui.render_review(result.get("review"))

    # ---------- 来源 ----------
    ui.render_sources(plan)

    # ---------- 执行过程回看 ----------
    ui.render_execution_log(result.get("execution_log", []))


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🧭 智能旅行规划")
        st.caption("LangGraph · DeepSeek · Tavily")

        result = st.session_state.get("result")

        # ---------- 重新规划 ----------
        if result and result.get("final_plan"):
            req = _rebind(TravelRequirements, result["requirements"])
            st.divider()
            st.markdown("### 🔄 调整偏好后重新规划")
            st.caption("复用已搜索到的资料，只重新排路线，速度快很多。")

            with st.form("replan_form"):
                new_budget = st.number_input(
                    "预算（元）", min_value=0, max_value=100000,
                    value=int(req.budget or 2000), step=200,
                )
                new_interests = st.multiselect(
                    f"兴趣偏好（最多选 {MAX_INTERESTS} 个）", INTEREST_OPTIONS,
                    default=[i for i in req.interests if i in INTEREST_OPTIONS],
                    max_selections=MAX_INTERESTS,
                    placeholder=f"最多选 {MAX_INTERESTS} 个，点选下方选项",
                    help=f"最多选 {MAX_INTERESTS} 个，选项太多反而会分散搜索重点。",
                )
                new_pace = st.selectbox(
                    "节奏", PACE_OPTIONS,
                    index=PACE_OPTIONS.index(req.pace) if req.pace in PACE_OPTIONS else 1,
                )
                submitted = st.form_submit_button("🔄 重新规划", use_container_width=True)

            if submitted:
                # 表单值也走一次完整校验，而不是 model_copy 绕过校验
                updated = TravelRequirements.model_validate({
                    **req.model_dump(),
                    "budget": float(new_budget) if new_budget > 0 else None,
                    "interests": new_interests,
                    "pace": new_pace,
                })
                seed = initial_state(st.session_state.get("user_input", ""), requirements=updated)
                # 带上上一次的搜索结果，入口路由会直接跳到规划节点
                seed["search_results"] = _rebind(SearchBundle, result.get("search_results"))
                seed["execution_log"] = [
                    make_log(
                        "replan",
                        "根据新偏好重新规划",
                        f"预算 {new_budget or '不限'} 元，兴趣 {'、'.join(new_interests) or '综合'}，节奏 {new_pace}",
                    )
                ]
                st.session_state.replan_state = seed
                # 不调用 st.rerun()：侧边栏先渲染，主区域紧接着会执行重新规划，
                # 这样执行进度能实时显示在页面上。

        # ---------- 已保存的计划 ----------
        saved = list_saved_plans()[:5]
        if saved:
            st.divider()
            with st.expander(f"📁 最近保存的计划（{len(saved)}）"):
                for path in saved:
                    try:
                        content = path.read_text(encoding="utf-8")
                        st.download_button(
                            path.stem,
                            data=content,
                            file_name=path.name,
                            mime="text/markdown",
                            key=f"dl_{path.name}",
                            use_container_width=True,
                        )
                    except OSError:
                        continue

        st.divider()
        st.caption(
            "数据来源：Tavily 实时搜索。\n\n"
            "价格为搜索结果中的公开信息，请以官方渠道为准。"
        )


# ==================== 页面主体 ====================


def main() -> None:
    if "result" not in st.session_state:
        st.session_state.result = None

    render_sidebar()

    st.markdown("# 🧭 智能旅行规划 Agent")
    st.caption("输入你的旅行需求，Agent 会自动搜索景点与美食、安排每日路线、估算预算并自我检查。")

    # ---------- 需求输入 ----------
    with st.form("requirements"):
        c1, c2, c3 = st.columns(3)
        destination = c1.text_input(
            "目的地",
            placeholder="例如：成都；多城市：昆明 大理 丽江",
            help="多个城市之间用空格、逗号、顿号、句号等任意符号分隔",
        )
        days = c2.number_input("天数", min_value=1, max_value=15, value=3)
        travelers = c3.number_input("人数", min_value=1, max_value=20, value=2)

        c4, c5, c6 = st.columns(3)
        budget = c4.number_input("总预算（元，0 表示不限）", min_value=0, max_value=100000,
                                 value=2000, step=200)
        origin = c5.text_input("出发城市（选填）", placeholder="例如：西安")
        pace = c6.selectbox("节奏", PACE_OPTIONS, index=1)

        interests = st.multiselect(
            f"兴趣偏好（最多选 {MAX_INTERESTS} 个）", INTEREST_OPTIONS, default=["美食", "自然风景"],
            max_selections=MAX_INTERESTS,
            placeholder=f"最多选 {MAX_INTERESTS} 个，点选下方选项",
            help=f"最多选 {MAX_INTERESTS} 个，选项太多反而会分散搜索重点。",
        )
        extra = st.text_area(
            "附加要求（选填）",
            placeholder=(
                "例如：带父母，不能走太多路；想去熊猫基地；晚上不安排活动；"
                "全程公共交通，不打车；有素食需求；想住市中心；"
                "第一天下午才到、最后一天中午返程；预算含往返交通"
            ),
            height=70,
        )

        submitted = st.form_submit_button("✨ 生成旅行计划", type="primary", use_container_width=True)

    # ---------- 提交处理 ----------
    if submitted:
        if not destination.strip():
            st.error("请先填写目的地。")
        else:
            user_input = build_user_input(
                destination.strip(), int(days), int(budget), int(travelers),
                interests, pace, origin, extra,
            )
            st.session_state.user_input = user_input
            st.caption(f"Agent 收到的需求：_{user_input}_")
            st.session_state.result = run_agent(initial_state(user_input))
            # 本轮渲染时侧边栏已经画完，重跑一次页面，侧边栏才会出现「重新规划」
            st.rerun()

    # ---------- 重新规划处理（在新的页面渲染中执行，避免进度显示在侧边栏）----------
    if "replan_state" in st.session_state:
        seed = st.session_state.replan_state
        del st.session_state.replan_state
        st.session_state.result = run_agent(seed, "🔄 正在按新偏好重新规划…")
        # 同样重跑一次：侧边栏的表单默认值要按新需求刷新
        st.rerun()

    # ---------- 结果展示 ----------
    if st.session_state.result:
        st.divider()
        render_result(st.session_state.result)
    else:
        st.info("👆 填写上面的需求后点「生成旅行计划」。\n\n"
                f"没想好？可以直接试试：_{DEFAULT_INPUT}_")


if __name__ == "__main__":
    main()
