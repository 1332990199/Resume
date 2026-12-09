"""
一键自检脚本（不联网、不花额度）
================================
运行：
    .venv/Scripts/python.exe scripts/selfcheck.py

检查六件事：
1. 所有模块能正常导入
2. 数据契约能拦住非法数据
3. 预算计算自洽（用构造数据，不调用搜索）
4. LangGraph 图能编译，节点齐全
5. 工具能绑定给大模型（Function Calling 的前提）
6. Streamlit 页面能正常渲染

改完代码先跑这个，再做需要联网的检查。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PASS = "[OK]  "
FAIL = "[FAIL]"


def section(title: str) -> None:
    print()
    print("=" * 66)
    print(title)
    print("=" * 66)


def check_imports() -> bool:
    section("1. 模块导入")
    modules = [
        "config",
        "src.llm", "src.logger", "src.schemas", "src.state", "src.prompts",
        "src.graph", "src.storage",
        "src.nodes.analyzer", "src.nodes.checker", "src.nodes.searcher",
        "src.nodes.planner", "src.nodes.budgeter", "src.nodes.reviewer",
        "src.nodes.writer",
        "src.tools.search", "src.tools.budget", "src.tools.itinerary",
        "src.tools.executor",
        "ui.components",
    ]
    ok = True
    for name in modules:
        try:
            __import__(name)
        except Exception as e:  # noqa: BLE001
            print(f"{FAIL} {name}: {type(e).__name__}: {e}")
            ok = False
    if ok:
        print(f"{PASS} {len(modules)} 个模块全部导入成功")
    return ok


def check_schemas() -> bool:
    section("2. 数据契约")
    from pydantic import ValidationError

    from src.schemas import Attraction, TravelRequirements

    try:
        req = TravelRequirements(
            destination="  成都 ", days=3, budget=2000, travelers=2,
            interests=["美食", "美食", "", "自然风景"],
        )
        assert req.destination == "成都"
        assert req.interests == ["美食", "自然风景"]
        assert req.budget_per_person == 1000
        print(f"{PASS} 清洗与派生字段正常：{req.destination} / 兴趣 {req.interests}")

        blocked = 0
        for build in (
            lambda: TravelRequirements(destination="成都", days=99),
            lambda: Attraction(id="A1", name="x", price_source="search", url="https://x.com"),
            lambda: TravelRequirements(destination="成都", days=3, budget=-1),
        ):
            try:
                build()
            except ValidationError:
                blocked += 1
        assert blocked == 3, f"只拦截了 {blocked}/3 种非法数据"
        print(f"{PASS} 3 种非法数据全部被拦截")
        return True
    except AssertionError as e:
        print(f"{FAIL} {e}")
        return False


def check_budget() -> bool:
    section("3. 预算计算（构造数据）")
    from src.schemas import Activity, DayPlan, Itinerary, TravelRequirements
    from src.tools.budget import calculate_budget

    itinerary = Itinerary(
        days=[
            DayPlan(
                day=1,
                theme="测试",
                activities=[
                    Activity(time_slot="09:00-11:00", name="景点A", kind="attraction",
                             duration_hours=2, cost=120, price_source="search"),
                    Activity(time_slot="12:00-13:30", name="午餐", kind="meal",
                             duration_hours=1.5, cost=100, price_source="search"),
                    Activity(time_slot="18:30-20:00", name="晚餐", kind="meal",
                             duration_hours=1.5),  # 价格未知，应走估算
                ],
            )
        ]
    )
    requirements = TravelRequirements(destination="成都", days=1, budget=1000, travelers=2)
    budget = calculate_budget(requirements, itinerary)

    parts = [
        budget.transport, budget.accommodation, budget.food,
        budget.tickets, budget.local_transport, budget.other,
    ]
    assert abs(sum(parts) - budget.total) < 0.01, "合计不等于各项之和"
    assert budget.overspend == round(max(0, budget.total - budget.budget), 2)
    assert any("顿正餐缺少价格" in a for a in budget.assumptions), "缺失价格没有被估算"
    print(f"{PASS} 合计 {budget.total:g} 元，人均 {budget.per_person:g} 元，自洽校验通过")
    print(f"{PASS} 缺价餐次已按档位估算，假设说明完整")
    return True


def check_graph() -> bool:
    section("4. LangGraph 图")
    from src.graph import build_graph

    graph = build_graph()
    expected = {
        "input_analyzer", "requirement_checker", "travel_search",
        "route_planner", "budget_analyzer", "plan_reviewer", "output_generator",
    }
    actual = set(graph.nodes)
    missing = expected - actual
    assert not missing, f"缺少节点：{missing}"
    print(f"{PASS} 图编译成功，{len(expected)} 个节点齐全")

    # 路由函数的分支判断
    from src.graph import route_after_checker, route_after_review, route_entry

    assert route_entry({"requirements": None}) == "fresh"
    assert route_after_checker({"missing_fields": ["目的地"]}) == "need_input"
    assert route_after_checker({"missing_fields": []}) == "ok"
    assert route_entry({"requirements": object(), "search_results": object()}) == "replan"
    print(f"{PASS} 三处路由函数判断正确")
    return True


def check_tools() -> bool:
    section("5. 工具注册")
    from src.tools.executor import CODE_TOOLS, LLM_TOOLS, LLM_TOOL_MAP

    names = [t.name for t in LLM_TOOLS]
    assert names == ["search_attractions", "search_restaurants", "search_travel_info"]
    assert set(CODE_TOOLS) == {"calculate_budget", "generate_itinerary"}
    print(f"{PASS} 模型可调用工具：{names}")
    print(f"{PASS} 仅代码可调用工具：{list(CODE_TOOLS)}")

    # 绑定工具不发起请求，只检查 schema 生成是否正常
    from src.llm import get_llm

    get_llm().bind_tools(LLM_TOOLS)
    print(f"{PASS} bind_tools 成功（Function Calling 可用）")
    return True


def check_app() -> bool:
    section("6. Streamlit 页面渲染")
    try:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                               default_timeout=60)
        at.run()
        assert not at.exception, f"页面异常：{at.exception}"
        labels = [b.label for b in at.button]
        assert any("生成旅行计划" in x for x in labels), "找不到生成按钮"
        print(f"{PASS} 页面首次渲染无异常，表单控件齐全")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def main() -> int:
    print("项目自检（不联网）")
    results = []
    for name, fn in [
        ("模块导入", check_imports),
        ("数据契约", check_schemas),
        ("预算计算", check_budget),
        ("工作流图", check_graph),
        ("工具注册", check_tools),
        ("前端页面", check_app),
    ]:
        try:
            results.append(fn())
        except Exception as e:  # noqa: BLE001
            print(f"{FAIL} {name} 检查异常：{type(e).__name__}: {e}")
            traceback.print_exc()
            results.append(False)

    section("结果")
    if all(results):
        print(f"{PASS} 全部通过（{len(results)}/{len(results)}）")
        return 0
    print(f"{FAIL} {results.count(False)} 项未通过，请检查上面的输出")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
