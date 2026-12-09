"""
阶段 1 验收脚本：数据契约
=========================
运行：
    .venv/Scripts/python.exe scripts/test_schemas.py

检查四件事：
1. 合法数据能被正确构造，字段校验和清洗生效
2. 非法数据会被 Pydantic 拦住（这是「数据契约」的意义）
3. 预算模型的自洽校验生效
4. LangGraph 的 State 能正常传递，且 execution_log 真的会累加
   —— 用小图验证，不依赖大模型，跑得很快
"""

from __future__ import annotations

import sys
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict

# 让脚本能 import 到项目根目录下的模块
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError  # noqa: E402

from src.schemas import (  # noqa: E402
    Attraction,
    BudgetBreakdown,
    DayDraft,
    ReviewResult,
    RouteDraft,
    SourceRef,
    TravelRequirements,
)
from src.state import initial_state, make_log  # noqa: E402

PASS = "[OK]  "
FAIL = "[FAIL]"


def section(title: str) -> None:
    print()
    print("=" * 64)
    print(title)
    print("=" * 64)


# ---------------------------------------------------------------- 1
def test_valid_models() -> bool:
    section("1. 合法数据构造 + 自动清洗")

    req = TravelRequirements(
        destination="  成都 ",
        days=3,
        budget=2000,
        travelers=2,
        interests=[" 美食 ", "美食", "", "自然风景", "夜景", "摄影", "逛街", "博物馆"],
    )
    assert req.destination == "成都", "目的地应被去掉首尾空格"
    assert req.interests == ["美食", "自然风景", "夜景", "摄影", "逛街"], "兴趣应去重并截断到 5 个"
    assert req.budget_per_person == 1000, "人均预算应为总预算/人数"
    assert req.daily_budget is not None and abs(req.daily_budget - 666.67) < 0.01

    print(f"{PASS} 需求清洗正常：{req.destination} / {req.days}天 / 人均 {req.budget_per_person} 元")
    print(f"{PASS} 兴趣去重截断：{req.interests}")
    print(f"{PASS} 缺失必需字段：{req.missing_required()}（应为空）")

    # 缺字段的场景
    vague = TravelRequirements(budget=1000)
    assert vague.missing_required() == ["destination", "days"]
    print(f"{PASS} 残缺需求识别正确：缺 {vague.missing_in_chinese()}")

    # 景点 + 价格来源
    a = Attraction(
        id="A1",
        name="宽窄巷子",
        category="历史人文",
        ticket_price=0,
        price_source="search",
        url="https://example.com/kuanzhai",
    )
    assert a.ticket_price == 0 and a.price_source == "search"
    print(f"{PASS} 景点构造正常：{a.name} 门票 {a.ticket_price} 元（来源：{a.price_source}）")
    return True


# ---------------------------------------------------------------- 2
def test_invalid_models() -> bool:
    section("2. 非法数据必须被拦住")
    ok = True

    cases = [
        (
            "天数超出范围",
            lambda: TravelRequirements(destination="成都", days=99),
        ),
        (
            "预算为负数",
            lambda: TravelRequirements(destination="成都", days=3, budget=-100),
        ),
        (
            "兴趣偏好传了字符串而不是列表",
            lambda: TravelRequirements(destination="成都", days=3, interests="美食"),
        ),
        (
            "声称价格来自搜索却没填价格",
            lambda: Attraction(id="A1", name="某景点", price_source="search", url="https://x.com"),
        ),
        (
            "来源链接不是 http 地址",
            lambda: SourceRef(title="假来源", url="javascript:alert(1)"),
        ),
        (
            "路线草稿为空",
            lambda: RouteDraft(days=[]),
        ),
    ]

    for label, build in cases:
        try:
            build()
        except ValidationError as e:
            first = e.errors()[0]
            print(f"{PASS} 已拦截：{label} -> {first['msg']}")
        else:
            print(f"{FAIL} 未拦截：{label}")
            ok = False

    return ok


# ---------------------------------------------------------------- 3
def test_budget_consistency() -> bool:
    section("3. 预算模型自洽校验")
    ok = True

    good = BudgetBreakdown(
        transport=400, accommodation=600, food=500, tickets=200, local_transport=100, other=100,
        total=1900, per_person=950, budget=2000, within_budget=True, overspend=0,
    )
    print(f"{PASS} 正确预算通过：合计 {good.total} 元，预算 {good.budget} 元，"
          f"{'未超支' if good.within_budget else '超支'}")

    # 合计对不上
    try:
        BudgetBreakdown(transport=400, total=999, budget=2000, overspend=0)
        print(f"{FAIL} 合计不一致竟然通过了")
        ok = False
    except ValidationError:
        print(f"{PASS} 已拦截：合计与各项之和不一致")

    # 超支金额算错
    try:
        BudgetBreakdown(transport=2500, total=2500, budget=2000, within_budget=False, overspend=999)
        print(f"{FAIL} 超支金额不一致竟然通过了")
        ok = False
    except ValidationError:
        print(f"{PASS} 已拦截：overspend 与 total-budget 不一致")

    return ok


# ---------------------------------------------------------------- 4
def test_state_merge() -> bool:
    section("4. LangGraph State 传递 + execution_log 累加")

    # 一个最小可运行图：start -> node_a -> node_b -> end
    class DemoState(TypedDict, total=False):
        step: str                                          # 普通字段：后写覆盖
        execution_log: Annotated[list, add]                # 带 reducer：列表拼接

    def node_a(state: DemoState) -> dict:
        return {"step": "a", "execution_log": [make_log("analyzer", "解析需求完成")]}

    def node_b(state: DemoState) -> dict:
        return {"step": "b", "execution_log": [make_log("searcher", "搜索完成")]}

    try:
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(DemoState)
        builder.add_node("node_a", node_a)
        builder.add_node("node_b", node_b)
        builder.add_edge(START, "node_a")
        builder.add_edge("node_a", "node_b")
        builder.add_edge("node_b", END)
        graph = builder.compile()

        result = graph.invoke({"step": "start", "execution_log": []})

        logs = result["execution_log"]
        assert len(logs) == 2, f"日志应累加为 2 条，实际 {len(logs)} 条"
        assert logs[0].step == "analyzer" and logs[1].step == "searcher"
        assert result["step"] == "b", "step 应被最后一个节点覆盖为 b"

        print(f"{PASS} 图运行成功，执行日志累加 {len(logs)} 条：")
        for log in logs:
            print(f"      - [{log.step}] {log.title}")
        print(f"{PASS} 普通字段 step 被正确覆盖为 {result['step']!r}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} 图运行失败：{type(e).__name__}: {e}")
        return False


# ---------------------------------------------------------------- 5
def test_initial_state() -> bool:
    section("5. initial_state 工厂 + 评审模型纠错")
    state = initial_state("帮我规划成都三日游")
    assert state["revision_count"] == 0
    assert state["execution_log"] == []
    print(f"{PASS} 初始状态字段齐全，共 {len(state)} 个键")

    # 评审结果自相矛盾时的自动纠正：说要重排却没给原因
    review = ReviewResult(
        is_reasonable=False,
        score=55,
        needs_revision=True,
    )
    assert review.problems, "needs_revision 为真时应自动补一条原因"
    print(f"{PASS} 评审纠错生效：已自动补充问题说明「{review.problems[0]}」")

    # 有小瑕疵但不影响使用：is_reasonable=True + 有 problems，不应强制重排
    minor = ReviewResult(
        is_reasonable=True,
        score=85,
        problems=["第2天餐厅离景点稍远"],
        suggestions=["可以换一家更近的"],
        needs_revision=False,
    )
    assert minor.needs_revision is False
    print(f"{PASS} 小瑕疵不会触发重排（needs_revision={minor.needs_revision}）")

    draft = RouteDraft(
        days=[DayDraft(day=1, theme="市区人文", attraction_ids=["A1", "A2"], restaurant_ids=["R1"])],
        summary="第一天集中在市中心",
    )
    print(f"{PASS} 路线草稿构造成功：第 1 天选点 {draft.days[0].attraction_ids}")
    return True


def main() -> int:
    print("阶段 1 验收：数据契约")
    results = [
        test_valid_models(),
        test_invalid_models(),
        test_budget_consistency(),
        test_state_merge(),
        test_initial_state(),
    ]
    section("结果")
    if all(results):
        print(f"{PASS} 全部通过，可以进入阶段 2（工具层）")
        return 0
    print(f"{FAIL} 有检查未通过")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
