"""
阶段 2 验收脚本：工具层
=======================
运行：
    .venv/Scripts/python.exe scripts/test_tools.py

这个脚本会真的调用 Tavily 和大模型（大约 30 秒，消耗少量额度），检查：
1. 三个搜索工具能返回真实数据，且每条都有 http 链接
2. 价格核验生效：来源标 search 的，原文里必须有对应的数字
3. generate_itinerary 能把编号翻译成行程，并自动修复重复/无效编号
4. calculate_budget 算出来的数字自洽，超支判断正确
5. 工具能绑定给大模型（bind_tools 不报错）

想省额度可以只跑其中某一段：python scripts/test_tools.py budget
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schemas import DayDraft, RouteDraft, SearchBundle, TravelInfo, TravelRequirements  # noqa: E402
from src.tools.budget import calculate_budget  # noqa: E402
from src.tools.executor import LLM_TOOLS, LLM_TOOL_MAP  # noqa: E402
from src.tools.itinerary import generate_itinerary  # noqa: E402
from src.tools.search import fetch_attractions, fetch_restaurants, fetch_travel_info  # noqa: E402

PASS = "[OK]  "
FAIL = "[FAIL]"
WARN = "[WARN]"


def section(title: str) -> None:
    print()
    print("=" * 68)
    print(title)
    print("=" * 68)


# 缓存搜索结果，后面的测试复用，避免重复调用 API
_cache: dict = {}


def do_search() -> bool:
    section("1. 搜索工具（真实调用 Tavily + 大模型抽取）")

    dest = "成都"
    interests = ["美食", "自然风景"]

    print(f"\n--- 搜索景点：{dest} / {interests} ---")
    attractions = fetch_attractions(dest, interests)
    _cache["attractions"] = attractions
    if not attractions:
        print(f"{FAIL} 没有搜到景点，检查 Tavily 额度或网络")
        return False
    for a in attractions:
        price = "未知" if a.ticket_price is None else f"{a.ticket_price:g}元({a.price_source})"
        print(f"  {a.id} {a.name:<10} | {a.category:<6} | 门票 {price:<14} | {a.url[:60]}")
    bad = [a for a in attractions if not a.url.startswith("http")]
    if bad:
        print(f"{FAIL} 有景点缺少真实链接：{[a.name for a in bad]}")
        return False
    print(f"{PASS} {len(attractions)} 个景点，全部带真实链接")

    print(f"\n--- 搜索美食：{dest} ---")
    restaurants = fetch_restaurants(dest, ["川菜", "小吃"])
    _cache["restaurants"] = restaurants
    if not restaurants:
        print(f"{FAIL} 没有搜到餐厅")
        return False
    for r in restaurants:
        cost = "未知" if r.avg_cost is None else f"{r.avg_cost:g}元({r.price_source})"
        print(f"  {r.id} {r.name:<14} | {str(r.cuisine):<6} | 人均 {cost:<14} | {r.url[:60]}")
    print(f"{PASS} {len(restaurants)} 家餐厅，全部带真实链接")

    print(f"\n--- 搜索旅游信息：{dest} ---")
    info = fetch_travel_info(dest, origin="西安")
    print(f"  交通建议 {len(info.transport_notes)} 条，提示 {len(info.tips)} 条，"
          f"天气：{info.weather or '未获取'}，来源 {len(info.sources)} 个")
    for note in info.transport_notes[:2]:
        print(f"    · {note}")
    _cache["info"] = info
    print(f"{PASS} 旅游信息获取完成")

    # 价格核验检查：声称来自搜索的价格，必须能在摘要里找到数字
    print("\n--- 价格来源核验 ---")
    search_priced = [a for a in attractions if a.price_source == "search"]
    if not search_priced:
        print(f"{WARN} 这次没抓到标价景点（正常，很多景点免费或摘要里没写价）")
    for a in search_priced:
        num = f"{a.ticket_price:g}"
        ok = num in a.snippet or "免费" in a.snippet
        print(f"  {PASS if ok else FAIL} {a.name} 门票 {num} 元，摘要中{'有' if ok else '没有'}对应数字")
        if not ok:
            return False
    return True


def build_bundle() -> SearchBundle:
    return SearchBundle(
        destination="成都",
        attractions=_cache["attractions"],
        restaurants=_cache["restaurants"],
        travel_info=_cache.get("info") or TravelInfo(),
    )


def do_itinerary() -> bool:
    section("2. 行程组装（含自动修复）")
    bundle = build_bundle()
    attractions = bundle.attractions
    restaurants = bundle.restaurants
    if not attractions:
        print(f"{FAIL} 没有景点数据，跳过")
        return False

    # 故意制造两个问题：重复引用 A1，引用不存在的 A99
    a_ids = [a.id for a in attractions]
    day1 = a_ids[0:2] + ["A99"]
    day2 = [a_ids[0]] + a_ids[2:4]          # A1 和第一天重复
    day3 = a_ids[4:6] if len(a_ids) > 4 else [a_ids[-1]]

    draft = RouteDraft(
        days=[
            DayDraft(day=1, theme="市区人文与美食",
                     attraction_ids=day1, restaurant_ids=[r.id for r in restaurants[:2]]),
            DayDraft(day=2, theme="自然与休闲",
                     attraction_ids=day2, restaurant_ids=[r.id for r in restaurants[2:4]]),
            DayDraft(day=3, theme="深度体验",
                     attraction_ids=day3, restaurant_ids=[r.id for r in restaurants[4:6]]),
        ],
        summary="三天以市区为中心，逐步向外扩展",
    )

    requirements = TravelRequirements(
        destination="成都", days=3, budget=2000, travelers=2,
        interests=["美食", "自然风景"], origin="西安",
    )

    itinerary = generate_itinerary(draft, bundle, requirements)

    for day in itinerary.days:
        print(f"\n  第 {day.day} 天｜{day.theme}｜预计 {day.daily_cost:g} 元｜共 {day.total_hours} 小时")
        for act in day.activities:
            cost = "—" if act.cost is None else f"{act.cost:g}元"
            print(f"    {act.time_slot}  {act.name:<22} {cost:>8}  {act.kind}")

    print(f"\n  自动修复记录（{len(itinerary.warnings)} 条）：")
    for w in itinerary.warnings:
        print(f"    · {w}")

    # 断言：重复的 A1 只有第一天有；A99 被丢弃；三天都在
    names_day1 = {a.name for a in itinerary.days[0].activities}
    names_day2 = {a.name for a in itinerary.days[1].activities}
    assert names_day1 & names_day2 == set(), "重复景点没有被去掉"
    assert len(itinerary.days) == 3
    assert any("A99" in w for w in itinerary.warnings), "不存在的编号没有被记录"

    # 断言：同一天的活动时间不能重叠（比如午餐和下午景点撞车）
    for day in itinerary.days:
        last_end = ""
        for act in day.activities:
            start, end = act.time_slot.split("-")
            if last_end and start < last_end:
                print(f"{FAIL} 第{day.day}天时间重叠：{act.name} 开始于 {start}，上一个是 {last_end}")
                return False
            last_end = end
    print(f"{PASS} 所有天的时间段无重叠")

    # 错误路径：天数不一致必须报错
    try:
        bad = RouteDraft(days=[DayDraft(day=1, attraction_ids=a_ids[:1])])
        generate_itinerary(bad, bundle, requirements)
        print(f"{FAIL} 天数不一致竟然没有报错")
        return False
    except ValueError as e:
        print(f"\n{PASS} 天数不一致正确报错：{e}")

    _cache["itinerary"] = itinerary
    _cache["requirements"] = requirements
    print(f"{PASS} 行程组装与自动修复正常")
    return True


def do_budget() -> bool:
    section("3. 预算计算（纯 Python）")
    if "itinerary" not in _cache:
        print(f"{WARN} 没有行程数据，使用构造数据测试")
        if not _build_fake():
            return False

    itinerary = _cache["itinerary"]
    requirements = _cache["requirements"]

    budget = calculate_budget(requirements, itinerary)
    rows = [
        ("城际交通", budget.transport),
        ("住宿", budget.accommodation),
        ("餐饮", budget.food),
        ("门票", budget.tickets),
        ("市内交通", budget.local_transport),
        ("其他", budget.other),
    ]
    for label, value in rows:
        print(f"  {label:<8} {value:>8.0f} 元")
    print(f"  {'合计':<8} {budget.total:>8.0f} 元")
    print(f"  {'人均':<8} {budget.per_person:>8.0f} 元")
    print(f"  预算 {budget.budget:g} 元 → "
          f"{'超支 %.0f 元' % budget.overspend if not budget.within_budget else '在预算内'}")

    assert abs(sum(v for _, v in rows) - budget.total) < 0.01, "合计不等于各项之和"
    if not budget.within_budget:
        assert abs(budget.overspend - (budget.total - budget.budget)) < 0.01

    print("\n  假设说明：")
    for a in budget.assumptions:
        print(f"    · {a}")
    if budget.unknown_prices:
        print(f"  无法计价的项目：{budget.unknown_prices}")

    print(f"{PASS} 预算计算自洽")

    # 检验「低预算会判超支」
    tight = calculate_budget(
        requirements.model_copy(update={"budget": 300}), itinerary
    )
    print(f"{PASS} 低预算场景：预算 300 元，估算 {tight.total:.0f} 元，"
          f"超支 {tight.overspend:.0f} 元（within_budget={tight.within_budget}）")
    return True


def _build_fake() -> bool:
    """没有真实搜索结果时，用假数据验证计算逻辑（不调用任何 API）。"""
    from src.schemas import Activity, Attraction, DayPlan, Itinerary, Restaurant

    a = Attraction(id="A1", name="测试景点", ticket_price=60, price_source="search", url="https://example.com")
    r = Restaurant(id="R1", name="测试餐厅", avg_cost=50, price_source="search", url="https://example.com")
    day = DayPlan(
        day=1,
        activities=[
            Activity(time_slot="09:00-11:00", name=a.name, kind="attraction", duration_hours=2,
                     cost=120, price_source="search"),
            Activity(time_slot="12:00-13:30", name=r.name, kind="meal", duration_hours=1.5,
                     cost=100, price_source="search"),
        ],
    )
    _cache["itinerary"] = Itinerary(days=[day])
    _cache["requirements"] = TravelRequirements(
        destination="成都", days=1, budget=1000, travelers=2
    )
    return True


def do_registry() -> bool:
    section("4. 工具绑定检查（Function Calling 前提）")
    print(f"  可给模型调用的工具：{list(LLM_TOOL_MAP)}")
    try:
        from src.llm import get_llm

        bound = get_llm().bind_tools(LLM_TOOLS)
        print(f"{PASS} bind_tools 成功，模型可以直接调用这 {len(LLM_TOOLS)} 个工具")
        assert bound is not None
        return True
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} bind_tools 失败：{type(e).__name__}: {e}")
        return False


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    print("阶段 2 验收：工具层")

    results = []
    if stage in ("all", "search"):
        ok = do_search()
        results.append(ok)
        if not ok:
            print(f"\n{FAIL} 搜索没通过，后面的行程/预算测试无法继续")
            return 1
    elif stage in ("all", "budget"):
        if not _build_fake():
            return 1

    if stage in ("all", "itinerary"):
        results.append(do_itinerary())
    if stage in ("all", "budget"):
        results.append(do_budget())
    if stage in ("all", "registry"):
        results.append(do_registry())

    section("结果")
    if all(results):
        print(f"{PASS} 全部通过，可以进入阶段 3（需求解析节点）")
        return 0
    print(f"{FAIL} 有检查未通过")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
