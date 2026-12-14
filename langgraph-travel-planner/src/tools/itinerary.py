"""
行程组装工具模块
=================
generate_itinerary() 把模型的「编号草稿」翻译成真实的逐日行程。

模型只负责「选哪几个点、怎么分组」，具体的时间段、时长、花费、链接，
全部由这个文件用代码生成——因为这些都是可以算出来的，不该让模型写。

同时它也是校验器：
- 编号不存在 → 丢弃并记录
- 同一个景点被排进两天 → 自动去重，后出现的删掉
- 某天一个点都没有 → 记录警告
这些警告会进 Itinerary.warnings，最终展示给用户，也是评审节点的依据。
"""

from __future__ import annotations

import logging

from src.schemas import (
    Activity,
    Attraction,
    DayDraft,
    DayPlan,
    Itinerary,
    Restaurant,
    RouteDraft,
    SearchBundle,
    TravelRequirements,
)

logger = logging.getLogger("agent.tools.itinerary")

# 时间参数（分钟）
DAY_START = 9 * 60          # 每天 09:00 开始
LUNCH_TIME = 12 * 60        # 午餐 12:00
MEAL_DURATION = 90          # 一顿饭 1.5 小时
TRANSFER_GAP = 30           # 两个景点之间预留 30 分钟交通
DAY_END = 22 * 60           # 超过 22:00 就警告行程太满
LATEST_ATTRACTION_END = 18 * 60 + 30   # 景点最晚在 18:30 结束
MIN_ATTRACTION_MINUTES = 45            # 一个景点至少留 45 分钟，否则不如不去
MAX_SINGLE_ATTRACTION_MINUTES = 4 * 60  # 单个景点最多安排 4 小时（搜索给出的时长常常偏大）
LATEST_LUNCH_MINUTES = 14 * 60          # 14:00 之后再吃午饭就太晚了，改为景区内用餐
DINNER_EARLIEST = 17 * 60 + 30          # 晚餐最早 17:30；较早结束的天不必硬等到 18:30

# 每天最多安排几个景点，由节奏决定。少而精，避免"特种兵式"打卡。
PACE_MAX_ATTRACTIONS = {"轻松": 2, "适中": 3, "紧凑": 4}

# 每天最多花在景点上的时间（分钟），由用户选择的节奏决定。
# 搜索结果里的「建议游玩时长」往往偏大，三个 4 小时的景点排一天会变成 12 小时。
PACE_MAX_ATTRACTION_MINUTES = {"轻松": 3 * 60, "适中": 5 * 60, "紧凑": 7 * 60}


def _hhmm(minutes: int) -> str:
    """把「从零点开始的分钟数」格式化成 HH:MM。"""
    minutes = max(0, min(minutes, 23 * 60 + 59))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _push_attraction(
    activities: list[Activity],
    cursor: int,
    attraction: Attraction,
    travelers: int,
    minutes: int,
) -> int:
    """把一个景点排进活动列表，minutes 是实际安排的时长（可能被压缩）。"""
    start, end = cursor, min(cursor + minutes, DAY_END)

    activities.append(
        Activity(
            time_slot=f"{_hhmm(start)}-{_hhmm(end)}",
            name=attraction.name,
            kind="attraction",
            description=attraction.description,
            duration_hours=round(minutes / 60, 1),
            # 门票按人数计算，未知就是 None（不写 0，0 会被当成免费）
            cost=round(attraction.ticket_price * travelers, 2)
            if attraction.ticket_price is not None
            else None,
            price_source=attraction.price_source,
            source_url=attraction.url,
        )
    )
    return end + TRANSFER_GAP


def _push_meal(
    activities: list[Activity], start: int, restaurant: Restaurant, label: str, travelers: int
) -> int:
    """把一顿饭排进活动列表，返回新的时间游标。"""
    end = start + MEAL_DURATION
    specialty_text = "招牌菜：" + "、".join(restaurant.specialties) if restaurant.specialties else ""
    activities.append(
        Activity(
            time_slot=f"{_hhmm(start)}-{_hhmm(end)}",
            name=f"{label}：{restaurant.name}",
            kind="meal",
            description=specialty_text,
            duration_hours=round(MEAL_DURATION / 60, 1),
            cost=round(restaurant.avg_cost * travelers, 2)
            if restaurant.avg_cost is not None
            else None,
            price_source=restaurant.price_source,
            source_url=restaurant.url,
        )
    )
    return end


def _build_day(
    day_draft: DayDraft,
    attractions: list[Attraction],
    restaurants: list[Restaurant],
    travelers: int,
    pace: str,
    warnings: list[str],
) -> DayPlan:
    """组装一天：上午景点 → 午餐 → 下午景点 → 晚餐。"""
    activities: list[Activity] = []
    cursor = DAY_START
    cap = PACE_MAX_ATTRACTION_MINUTES.get(pace, 5 * 60)
    used_minutes = 0

    # 景点数量也有上限：轻松 2 个、适中 3 个、紧凑 4 个。
    # 只压缩单个景点的时长还不够，一天塞 4-5 个地方就是特种兵式打卡。
    max_attractions = PACE_MAX_ATTRACTIONS.get(pace, 3)
    if len(attractions) > max_attractions:
        dropped = attractions[max_attractions:]
        warnings.append(
            f"第{day_draft.day}天按「{pace}」节奏最多安排 {max_attractions} 个景点，"
            f"已略去 {'、'.join(a.name for a in dropped)}"
        )
        attractions = attractions[:max_attractions]

    lunch = restaurants[0] if restaurants else None
    dinner = restaurants[1] if len(restaurants) > 1 else None
    if len(restaurants) > 2:
        warnings.append(f"第{day_draft.day}天餐厅过多，只保留午晚餐各一家")

    lunch_done = False

    def handle_lunch(current: int) -> int:
        """把午饭排到合适的位置；已经太晚就跳过，提示在景区内吃。"""
        nonlocal lunch_done
        lunch_done = True
        if lunch is None:
            return current
        if current > LATEST_LUNCH_MINUTES:
            warnings.append(f"第{day_draft.day}天游玩时间跨过午餐时段，建议在景区内用餐")
            return current
        return _push_meal(activities, max(LUNCH_TIME, current), lunch, "午餐", travelers)

    for attraction in attractions:
        desired = max(30, int(round(attraction.recommended_hours * 60)))

        # 到午饭点了先吃饭，再继续下午的景点（避免午餐和景点时间重叠）
        if not lunch_done and lunch is not None and cursor >= LUNCH_TIME - 30:
            cursor = handle_lunch(cursor)

        # 允许的时长受四个方面限制：建议时长、单个景点上限、当天节奏上限、最晚结束时间
        allowed = min(
            desired,
            MAX_SINGLE_ATTRACTION_MINUTES,
            cap - used_minutes,
            LATEST_ATTRACTION_END - cursor,
        )

        if allowed < MIN_ATTRACTION_MINUTES:
            warnings.append(f"第{day_draft.day}天时间已满，「{attraction.name}」未能安排")
            continue

        if allowed < desired:
            warnings.append(
                f"第{day_draft.day}天「{attraction.name}」建议游玩 {desired / 60:.1f} 小时，"
                f"受当天节奏限制压缩为 {allowed / 60:.1f} 小时"
            )

        cursor = _push_attraction(activities, cursor, attraction, travelers, allowed)
        used_minutes += allowed

        # 景点结束后如果已过午饭时间，补上午饭
        if not lunch_done and cursor >= LUNCH_TIME:
            cursor = handle_lunch(cursor)

    # 一个景点都没有，或者景点都在上午，也要把午饭排上
    if not lunch_done and lunch is not None:
        cursor = handle_lunch(cursor)

    if dinner is not None:
        # 天结束得早就不硬等 18:30；只在晚饭前留 30 分钟缓冲。
        # 不再用「自由活动」把空档填满——占位内容反而拉低行程质量。
        dinner_start = max(DINNER_EARLIEST, cursor + TRANSFER_GAP)

        if dinner_start > 21 * 60:
            warnings.append(f"第{day_draft.day}天晚餐时间较晚（{_hhmm(dinner_start)}）")
        _push_meal(activities, dinner_start, dinner, "晚餐", travelers)

    if not attractions:
        warnings.append(f"第{day_draft.day}天没有安排任何景点")

    daily_cost = round(sum(a.cost for a in activities if a.cost is not None), 2)

    day_plan = DayPlan(
        day=day_draft.day,
        theme=day_draft.theme,
        activities=activities,
        daily_cost=daily_cost,
        notes=day_draft.notes,
    )

    if day_plan.total_hours > 12:
        warnings.append(f"第{day_draft.day}天活动总时长 {day_plan.total_hours} 小时，行程偏满")

    return day_plan


def generate_itinerary(
    draft: RouteDraft, bundle: SearchBundle, requirements: TravelRequirements
) -> Itinerary:
    """
    把编号草稿翻译成完整行程。

    会做三件事：
    1. 编号 → 真实景点/餐厅对象（编号不存在就丢弃并记录警告）
    2. 跨天去重（同一个景点只能在行程里出现一次）
    3. 排时间、算每天花费

    抛出 ValueError 的情况：草稿天数和需求天数不一致（这种错误模型必须重排）。
    """
    expected_days = requirements.days or len(draft.days)
    if len(draft.days) != expected_days:
        raise ValueError(
            f"草稿有 {len(draft.days)} 天，但用户需要 {expected_days} 天，必须重新规划"
        )

    travelers = requirements.travelers or 1
    warnings: list[str] = []
    used_attractions: set[str] = set()
    used_restaurants: set[str] = set()
    day_plans: list[DayPlan] = []

    for day_draft in sorted(draft.days, key=lambda d: d.day):
        # ---------- 解析景点编号 ----------
        day_attractions: list[Attraction] = []
        for aid in day_draft.attraction_ids:
            attraction = bundle.get_attraction(aid)
            if attraction is None:
                warnings.append(f"第{day_draft.day}天引用了不存在的景点编号 {aid}，已忽略")
                continue
            if aid in used_attractions:
                warnings.append(
                    f"第{day_draft.day}天重复安排「{attraction.name}」，已移除（景点只去一次）"
                )
                continue
            used_attractions.add(aid)
            day_attractions.append(attraction)

        # ---------- 解析餐厅编号 ----------
        day_restaurants: list[Restaurant] = []
        for rid in day_draft.restaurant_ids:
            restaurant = bundle.get_restaurant(rid)
            if restaurant is None:
                warnings.append(f"第{day_draft.day}天引用了不存在的餐厅编号 {rid}，已忽略")
                continue
            if rid in used_restaurants:
                warnings.append(f"第{day_draft.day}天重复安排「{restaurant.name}」，已移除")
                continue
            used_restaurants.add(rid)
            day_restaurants.append(restaurant)

        day_plans.append(
            _build_day(
                day_draft, day_attractions, day_restaurants, travelers, requirements.pace, warnings
            )
        )

    if not any(day.activities for day in day_plans):
        raise ValueError("所有天都没有成功安排任何活动，草稿无法使用")

    for w in warnings:
        logger.warning("行程修复：%s", w)
    logger.info("行程组装完成：%d 天，%d 条警告", len(day_plans), len(warnings))

    return Itinerary(days=day_plans, summary=draft.summary, warnings=warnings)
