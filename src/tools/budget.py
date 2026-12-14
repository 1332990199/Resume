"""
预算工具模块
=============
calculate_budget() 是整个项目里唯一「算钱」的地方，而且是纯 Python，不经过大模型。

为什么不让模型算？
- 模型算数会错，而且错得理直气壮；
- 纯函数可以用测试覆盖，改规则就能复现结果；
- 面试官问「你怎么保证预算准确」，答「算术交给代码」比「我提示词写得很好」有说服力。

规则表都在文件顶部，想调整消费档次改这里就行。
"""

from __future__ import annotations

import logging
import math

from src.schemas import BudgetBreakdown, Itinerary, TravelRequirements

logger = logging.getLogger("agent.tools.budget")

# ==================== 规则表（元） ====================

# 每个人自己的消费档次，由「人均每天预算」推断
LEVELS = ("经济", "舒适", "品质")

# 住宿：每间房每晚（默认两人一间）
HOTEL_PER_ROOM_NIGHT = {"经济": 200, "舒适": 450, "品质": 900}

# 市内交通：每人每天
LOCAL_TRANSPORT_PER_PERSON_DAY = {"经济": 30, "舒适": 60, "品质": 120}

# 早餐和零食：每人每天（正餐用搜索结果里的人均价，这里补齐早上的部分）
SNACK_PER_PERSON_DAY = {"经济": 30, "舒适": 50, "品质": 80}

# 正餐价格未知时的兜底估算：每人每餐
# 不能直接按 0 算——那会让预算看起来"达标"，实际严重低估
MEAL_ESTIMATE = {"经济": 50, "舒适": 90, "品质": 160}

# 机动预留比例（应对临时打车、买水、门票涨价）
OTHER_RATIO = 0.10


def _pick_level(requirements: TravelRequirements) -> str:
    """
    根据人均每天预算判断消费档次。
    用户没给预算时默认「舒适」——宁可给个中间值，也不假装知道用户想花多少。
    """
    per_person_day = requirements.daily_budget
    if per_person_day is None:
        return "舒适"
    per_person_day = per_person_day / (requirements.travelers or 1)
    if per_person_day < 350:
        return "经济"
    if per_person_day < 700:
        return "舒适"
    return "品质"


def calculate_budget(requirements: TravelRequirements, itinerary: Itinerary) -> BudgetBreakdown:
    """
    根据行程和需求计算预算明细。

    计算口径：
    - 门票 / 餐饮：来自行程里每个活动的 cost（已乘人数，且只认搜索结果里的真实价格）
    - 住宿、市内交通、零食：按规则表估算，并在 assumptions 里写明
    - 城际往返交通：不计入，明确告知用户需自行加上
    """
    days = requirements.days or itinerary.total_days or 1
    travelers = requirements.travelers or 1
    level = _pick_level(requirements)

    # ---------- 1. 门票与正餐：来自行程 ----------
    tickets = 0.0
    meal_cost = 0.0
    unknown_prices: list[str] = []
    unknown_meals = 0

    for day in itinerary.days:
        for activity in day.activities:
            if activity.kind == "attraction":
                if activity.cost is None:
                    unknown_prices.append(f"第{day.day}天 {activity.name}（门票价格未知，按免费计）")
                else:
                    tickets += activity.cost
            elif activity.kind == "meal":
                if activity.cost is None:
                    unknown_meals += 1
                    unknown_prices.append(
                        f"第{day.day}天 {activity.name}（人均未知，按 {MEAL_ESTIMATE[level]} 元/人估算）"
                    )
                else:
                    meal_cost += activity.cost

    # ---------- 2. 规则估算 ----------
    nights = max(days - 1, 0)
    rooms = math.ceil(travelers / 2)
    hotel = HOTEL_PER_ROOM_NIGHT[level] * rooms * nights

    snack = SNACK_PER_PERSON_DAY[level] * travelers * days
    # 缺价格的正餐按档位估算，避免"0 元"造成的预算假象
    meal_estimate = unknown_meals * MEAL_ESTIMATE[level] * travelers
    food = meal_cost + meal_estimate + snack

    local_transport = LOCAL_TRANSPORT_PER_PERSON_DAY[level] * travelers * days

    # ---------- 3. 汇总 ----------
    subtotal = tickets + food + hotel + local_transport
    other = subtotal * OTHER_RATIO

    # 各项先四舍五入到元，再求和，保证「合计 = 各项之和」这个校验一定通过
    transport = 0.0  # 城际交通未计入，见 assumptions
    values = {
        "transport": transport,
        "accommodation": float(round(hotel)),
        "food": float(round(food)),
        "tickets": float(round(tickets)),
        "local_transport": float(round(local_transport)),
        "other": float(round(other)),
    }
    total = sum(values.values())
    per_person = round(total / travelers, 2)

    budget = requirements.budget
    within_budget = None if budget is None else total <= budget
    overspend = round(max(0.0, total - budget), 2) if budget is not None else 0.0

    # ---------- 4. 假设说明（必须写清楚，否则用户以为这是精确值） ----------
    assumptions = [
        f"消费档次按「{level}」估算" + (
            f"（人均每天 {requirements.daily_budget / travelers:.0f} 元）"
            if requirements.daily_budget else "（未提供预算，默认舒适档）"
        ),
        f"住宿按 {HOTEL_PER_ROOM_NIGHT[level]} 元/间/晚 × {rooms} 间 × {nights} 晚，默认两人一间",
        f"早餐与零食按 {SNACK_PER_PERSON_DAY[level]} 元/人/天补齐，正餐使用搜索结果中的人均消费",
        f"市内交通按 {LOCAL_TRANSPORT_PER_PERSON_DAY[level]} 元/人/天估算",
        f"其他费用按小计 {int(OTHER_RATIO * 100)}% 预留",
        "城际往返交通未计入，实际总花费需加上出发地到目的地的往返票价",
    ]
    if len(requirements.destinations) > 1:
        assumptions.append("多城市行程中城市之间的交通费用未计入，请额外预留")
    if unknown_meals:
        assumptions.append(
            f"有 {unknown_meals} 顿正餐缺少价格信息，按 {MEAL_ESTIMATE[level]} 元/人/餐估算"
        )
    if unknown_prices:
        assumptions.append(f"有 {len(unknown_prices)} 项价格缺失，已按估算或免费处理（详见下方清单）")

    logger.info(
        "预算计算完成：%s，合计 %.0f 元，人均 %.0f 元，预算 %s",
        level, total, per_person, budget,
    )

    return BudgetBreakdown(
        **values,
        total=total,
        per_person=per_person,
        budget=budget,
        within_budget=within_budget,
        overspend=overspend,
        assumptions=assumptions,
        unknown_prices=unknown_prices,
    )
