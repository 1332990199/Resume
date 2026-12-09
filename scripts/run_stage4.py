"""
阶段 4 验收脚本：搜索节点 + 规划节点
====================================
运行：
    .venv/Scripts/python.exe scripts/run_stage4.py
    .venv/Scripts/python.exe scripts/run_stage4.py "从北京出发，成都四日游，三人，预算8000，喜欢熊猫和美食"

这个脚本会真的花钱（Tavily + 大模型调用），大约 40-60 秒。
重点看三样东西：
1. 模型自己决定调用了哪些工具、传了什么参数（Function Calling 是否真的发生）
2. 搜索回来的景点/餐厅是否都带真实链接
3. 模型选点是否只用了清单里的编号（看一下 draft 和行程是否一致）
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.nodes.analyzer import analyzer_node  # noqa: E402
from src.nodes.checker import checker_node  # noqa: E402
from src.nodes.planner import planner_node  # noqa: E402
from src.nodes.searcher import searcher_node  # noqa: E402
from src.state import TravelState, initial_state  # noqa: E402

PASS = "[OK]  "
FAIL = "[FAIL]"

DEFAULT_INPUT = "帮我规划一次成都三日游，预算 2000 元，两个人，喜欢美食和自然风景。"


def merge(state: TravelState, patch: dict) -> TravelState:
    """模拟 LangGraph 的补丁合并：execution_log 拼接，其他字段覆盖。"""
    new_state: TravelState = dict(state)  # type: ignore[assignment]
    for key, value in patch.items():
        if key == "execution_log":
            new_state[key] = list(new_state.get(key, [])) + list(value)
        else:
            new_state[key] = value  # type: ignore[literal-required]
    return new_state


def run_node(name: str, fn, state: TravelState) -> TravelState:
    start = time.perf_counter()
    patch = fn(state)
    elapsed = time.perf_counter() - start
    new_state = merge(state, patch)
    status = FAIL if new_state.get("error") else PASS
    print(f"  {status} {name:<20} {elapsed:5.1f}s")
    return new_state


def show_bundle(bundle) -> None:
    print("\n【搜索到的景点】")
    for a in bundle.attractions:
        price = "未知" if a.ticket_price is None else f"{a.ticket_price:g}元({a.price_source})"
        print(f"  {a.id:<4} {a.name:<12} {a.category:<6} 门票 {price:<12} {a.url[:58]}")

    print("\n【搜索到的餐厅】")
    for r in bundle.restaurants:
        cost = "未知" if r.avg_cost is None else f"{r.avg_cost:g}元({r.price_source})"
        print(f"  {r.id:<4} {r.name:<16} {str(r.cuisine or ''):<6} 人均 {cost:<12} {r.url[:58]}")

    info = bundle.travel_info
    print(f"\n【旅游信息】交通 {len(info.transport_notes)} 条，"
          f"提示 {len(info.tips)} 条，天气：{'有' if info.weather else '无'}")
    return


def show_itinerary(itinerary) -> None:
    print("\n【每日行程】")
    for day in itinerary.days:
        print(f"\n  第 {day.day} 天｜{day.theme}｜预计 {day.daily_cost:g} 元｜{day.total_hours} 小时")
        for act in day.activities:
            cost = "—" if act.cost is None else f"{act.cost:g}元"
            kind = {"attraction": "景点", "meal": "用餐", "transport": "交通", "rest": "休息"}[act.kind]
            print(f"    {act.time_slot}  [{kind}] {act.name:<24} {cost:>8}")
            if act.source_url:
                print(f"{'':>28}来源：{act.source_url[:60]}")

    if itinerary.warnings:
        print("\n  【自动修正记录】")
        for w in itinerary.warnings:
            print(f"    · {w}")


def main() -> int:
    user_input = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_INPUT
    print("阶段 4 验收：搜索节点 + 规划节点")
    print(f"\n输入：{user_input}")

    state = initial_state(user_input)

    print("\n【节点执行】")
    state = run_node("① 需求解析", analyzer_node, state)
    if state.get("error"):
        print(f"\n{FAIL} {state['error']}")
        return 1

    state = run_node("② 需求检查", checker_node, state)
    if state.get("missing_fields"):
        print(f"\n{FAIL} 需求不完整，缺少：{state['missing_fields']}")
        return 1

    state = run_node("③ 搜索资料", searcher_node, state)
    if state.get("error"):
        print(f"\n{FAIL} {state['error']}")
        return 1

    state = run_node("④ 规划路线", planner_node, state)
    if state.get("error"):
        print(f"\n{FAIL} {state['error']}")
        return 1

    bundle = state["search_results"]
    draft = state["draft"]
    itinerary = state["itinerary"]

    show_bundle(bundle)

    print("\n【模型选点草稿】")
    print(f"  整体思路：{draft.summary or '无'}")
    for d in draft.days:
        print(f"  第{d.day}天｜{d.theme}｜景点 {d.attraction_ids}｜餐厅 {d.restaurant_ids}")

    show_itinerary(itinerary)

    print("\n【关键日志】")
    for log in state["execution_log"]:
        if log.step in ("travel_search", "route_planner"):
            print(f"  [{log.level:<7}] {log.title}")
            if log.detail:
                print(f"            {log.detail}")

    # ---------- 断言 ----------
    print("\n【校验】")
    ok = True
    if all(a.url.startswith("http") for a in bundle.attractions):
        print(f"  {PASS} 所有景点都有真实链接")
    else:
        print(f"  {FAIL} 有景点缺少链接")
        ok = False

    valid_ids = {a.id for a in bundle.attractions}
    used_ids = {aid for d in draft.days for aid in d.attraction_ids}
    if used_ids <= valid_ids:
        print(f"  {PASS} 模型选点全部来自清单（{len(used_ids)} 个编号）")
    else:
        print(f"  {FAIL} 模型编造了编号：{used_ids - valid_ids}")
        ok = False

    if len(itinerary.days) == (state["requirements"].days or 0):
        print(f"  {PASS} 行程天数与需求一致：{len(itinerary.days)} 天")
    else:
        print(f"  {FAIL} 行程天数不符")
        ok = False

    print()
    if ok:
        print(f"{PASS} 全部通过，可以进入阶段 5（预算、评审与图装配）")
        return 0
    print(f"{FAIL} 有校验未通过")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
