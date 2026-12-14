"""
数据契约模块（Pydantic 模型）
=============================
这是整个项目的「合同」：任何节点、工具、界面的数据往来，都必须先符合这里的定义。

为什么要这一步？
- 大模型返回的是不可靠的文本，Pydantic 会在入口就把格式错误拦下来；
- 节点之间靠这些对象通信，字段名写错会立刻报错，而不是到最后一页才崩；
- 前端和 CLI 复用同一套结构，不用各写一份。

命名约定：所有金额单位为人民币「元」，所有时间使用 Python datetime 对象。
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ==================== 通用类型别名 ====================

# 价格的来源：search=搜索结果里抓到的真实价格，estimate=模型估算，unknown=未知
PriceSource = Literal["search", "estimate", "unknown"]

# 旅行节奏
Pace = Literal["轻松", "适中", "紧凑"]

# 多城市路线的分隔符：空格和任意标点都算，例如「昆明、大理、丽江」「香港,澳门.珠海」
_CITY_SEP = re.compile(r"[\W_]+", re.UNICODE)


def split_destinations(destination: str | None) -> list[str]:
    """把目的地拆成城市列表，空格、逗号、顿号、句号等任意符号都可以分隔。"""
    return [part for part in _CITY_SEP.split(destination or "") if part]


# ==================== 一、用户需求 ====================

# 字段的中文名，报错和界面提示时用
REQUIRED_FIELDS = ("destination", "days")
FIELD_LABELS = {
    "destination": "目的地",
    "days": "旅行天数",
    "budget": "预算",
    "travelers": "出行人数",
    "interests": "兴趣偏好",
    "origin": "出发城市",
}


class TravelRequirements(BaseModel):
    """
    结构化的旅行需求。由 input_analyzer 节点从自然语言里抽取。

    关于 Optional：抽取时不保证用户说了每一项，所以除 interests 外都允许 None。
    requirement_checker 节点会检查 REQUIRED_FIELDS，缺了就让用户补充。
    """

    destination: str | None = Field(
        default=None,
        description="目的地城市；多城市路线用顿号连接，例如：昆明、大理、丽江",
    )
    days: int | None = Field(default=None, ge=1, le=30, description="旅行天数")
    budget: float | None = Field(default=None, gt=0, description="总预算（元），不是人均")
    travelers: int | None = Field(default=None, ge=1, le=20, description="出行人数")
    interests: list[str] = Field(
        default_factory=list, description="兴趣偏好，例如：美食、自然风景、历史人文"
    )
    origin: str | None = Field(default=None, description="出发城市，用于估算城际交通")
    pace: Pace = Field(default="适中", description="节奏：轻松=每天2-3个点，紧凑=4-5个点")
    # 分析节点发现用户没说清楚、但可以先用默认值的地方，记下来提示用户
    assumptions: list[str] = Field(default_factory=list, description="系统所做的假设")

    @field_validator("destination", "origin")
    @classmethod
    def _clean_city(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None

    @field_validator("interests")
    @classmethod
    def _clean_interests(cls, v: list[str]) -> list[str]:
        """去空白、去重、去掉空字符串，最多保留 5 个（太多反而干扰搜索）。"""
        seen: list[str] = []
        for item in v:
            item = item.strip()
            if item and item not in seen:
                seen.append(item)
        return seen[:5]

    def missing_required(self) -> list[str]:
        """返回缺失的必需字段名。空字符串也算缺失。"""
        missing = []
        for name in REQUIRED_FIELDS:
            value = getattr(self, name)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing.append(name)
        return missing

    def missing_in_chinese(self) -> list[str]:
        """同上，但返回中文名，直接用于追问用户。"""
        return [FIELD_LABELS.get(n, n) for n in self.missing_required()]

    @property
    def budget_per_person(self) -> float | None:
        """人均预算。人数未知时返回 None，不要瞎除。"""
        if self.budget and self.travelers:
            return round(self.budget / self.travelers, 2)
        return None

    @property
    def daily_budget(self) -> float | None:
        """每天总预算。用于评估行程是否过于奢侈。"""
        if self.budget and self.days:
            return round(self.budget / self.days, 2)
        return None

    @property
    def destinations(self) -> list[str]:
        """把目的地拆成城市列表。单城市时长度为 1，未填时为空。"""
        return split_destinations(self.destination)


# ==================== 二、搜索结果 ====================


class SourceRef(BaseModel):
    """一条信息来源。url 必填，这是「不编造」的底线。"""

    title: str = Field(description="来源标题")
    url: str = Field(description="来源链接，必须可访问")

    @field_validator("url")
    @classmethod
    def _must_be_http(cls, v: str) -> str:
        v = v.strip()
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"来源链接必须是 http/https 地址，收到：{v!r}")
        return v


class Attraction(BaseModel):
    """一个景点/游玩地点。由 search_attractions 从真实搜索结果转换而来。"""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(description="短编号，如 A1、A2，供模型选点时引用")
    name: str = Field(description="景点名称")
    category: str = Field(default="综合", description="类型：自然风景/历史人文/美食街区/主题乐园等")
    description: str = Field(default="", description="一句话介绍")
    ticket_price: float | None = Field(default=None, ge=0, description="门票价格（元）")
    price_source: PriceSource = Field(default="unknown", description="价格从哪来")
    address: str | None = Field(default=None, description="地址或所在区域，用于判断距离")
    city: str | None = Field(default=None, description="所在城市，多城市行程时用于按城市分组")
    recommended_hours: float = Field(default=2.0, gt=0, le=12, description="建议游玩时长（小时）")
    url: str = Field(description="信息来源链接")
    snippet: str = Field(default="", description="搜索结果摘要，保留原文便于追溯")

    @model_validator(mode="after")
    def _check_price_source(self) -> "Attraction":
        # 声称价格来自搜索，就必须真的有价格；否则数据自相矛盾
        if self.price_source == "search" and self.ticket_price is None:
            raise ValueError(f"景点 {self.name} 标注价格来源为 search，但没有填 ticket_price")
        return self


class Restaurant(BaseModel):
    """一家餐厅/美食推荐地。由 search_restaurants 从真实搜索结果转换而来。"""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(description="短编号，如 R1、R2")
    name: str = Field(description="餐厅或美食名称")
    cuisine: str | None = Field(default=None, description="菜系/品类，如川菜、火锅、小吃")
    avg_cost: float | None = Field(default=None, ge=0, description="人均消费（元）")
    price_source: PriceSource = Field(default="unknown", description="价格从哪来")
    address: str | None = Field(default=None, description="地址或所在区域")
    city: str | None = Field(default=None, description="所在城市，多城市行程时用于按城市分组")
    specialties: list[str] = Field(default_factory=list, description="招牌菜")
    url: str = Field(description="信息来源链接")
    snippet: str = Field(default="", description="搜索结果摘要")


class TravelInfo(BaseModel):
    """交通、天气、注意事项等零散信息。"""

    transport_notes: list[str] = Field(default_factory=list, description="城际/市内交通建议")
    tips: list[str] = Field(default_factory=list, description="实用提示：避坑、预约、最佳时间")
    weather: str | None = Field(default=None, description="天气概况（若搜到）")
    sources: list[SourceRef] = Field(default_factory=list, description="来源链接")


class SearchBundle(BaseModel):
    """
    一次搜索的全部结果，打包传给后面的节点。
    相当于 Agent 在工作时「摊在桌上的资料」。
    """

    destination: str
    attractions: list[Attraction] = Field(default_factory=list)
    restaurants: list[Restaurant] = Field(default_factory=list)
    travel_info: TravelInfo = Field(default_factory=TravelInfo)
    queried_at: datetime = Field(default_factory=datetime.now)

    def get_attraction(self, attraction_id: str) -> Attraction | None:
        return next((a for a in self.attractions if a.id == attraction_id), None)

    def get_restaurant(self, restaurant_id: str) -> Restaurant | None:
        return next((r for r in self.restaurants if r.id == restaurant_id), None)

    def all_sources(self) -> list[SourceRef]:
        """汇总所有来源，最终计划里统一列出，方便用户核实。"""
        sources: list[SourceRef] = []
        for a in self.attractions:
            sources.append(SourceRef(title=f"{a.name}（景点）", url=a.url))
        for r in self.restaurants:
            sources.append(SourceRef(title=f"{r.name}（美食）", url=r.url))
        sources.extend(self.travel_info.sources)
        return sources


# ==================== 三、行程规划 ====================


class DayDraft(BaseModel):
    """
    模型给出的「草稿」：只允许引用编号，不允许写景点名。
    这是防幻觉的关键——模型即使想编，也只能在编号里选。
    """

    day: int = Field(ge=1, description="第几天，从 1 开始")
    theme: str = Field(default="", description="当天主题，如：市区美食与人文")
    attraction_ids: list[str] = Field(default_factory=list, description="当天要去的景点编号")
    restaurant_ids: list[str] = Field(default_factory=list, description="当天要吃的餐厅编号")
    notes: str = Field(default="", description="当天的补充说明或备选方案")


class RouteDraft(BaseModel):
    """route_planner 节点让模型输出的完整草稿。"""

    days: list[DayDraft] = Field(description="每一天的安排")
    summary: str = Field(default="", description="整体路线思路，一句话")

    @model_validator(mode="after")
    def _days_not_empty(self) -> "RouteDraft":
        if not self.days:
            raise ValueError("路线草稿不能为空，至少要有 1 天")
        return self


class Activity(BaseModel):
    """行程里的一个具体活动（景点、吃饭、交通）。由代码组装，不是模型写的。"""

    time_slot: str = Field(description="时间段，如 09:00-11:30")
    name: str = Field(description="名称")
    kind: Literal["attraction", "meal", "transport", "rest"] = Field(description="活动类型")
    description: str = Field(default="", description="简短说明")
    duration_hours: float = Field(default=0, ge=0)
    cost: float | None = Field(
        default=None, ge=0, description="该项活动的团队总花费（元），门票已乘人数"
    )
    price_source: PriceSource = Field(default="unknown")
    source_url: str | None = Field(default=None, description="可核实的来源链接")


class DayPlan(BaseModel):
    """一天的完整安排。"""

    day: int = Field(ge=1)
    theme: str = Field(default="")
    activities: list[Activity] = Field(default_factory=list)
    daily_cost: float = Field(default=0, ge=0, description="当天预计花费（元）")
    notes: str = Field(default="")

    @property
    def total_hours(self) -> float:
        """当天活动总时长，用于检查行程是否过满。"""
        return round(sum(a.duration_hours for a in self.activities), 1)


class Itinerary(BaseModel):
    """完整的逐日行程。"""

    days: list[DayPlan] = Field(default_factory=list)
    summary: str = Field(default="", description="路线总体思路")
    warnings: list[str] = Field(
        default_factory=list, description="组装过程中发现并自动修复的问题，例如重复景点"
    )

    @property
    def total_days(self) -> int:
        return len(self.days)

    @property
    def total_hours(self) -> float:
        return round(sum(d.total_hours for d in self.days), 1)


# ==================== 四、预算 ====================


class BudgetBreakdown(BaseModel):
    """预算明细。所有数字由 calculate_budget 用代码算出来，不经过模型。"""

    transport: float = Field(default=0, ge=0, description="城际交通（往返）")
    accommodation: float = Field(default=0, ge=0, description="住宿")
    food: float = Field(default=0, ge=0, description="餐饮")
    tickets: float = Field(default=0, ge=0, description="门票")
    local_transport: float = Field(default=0, ge=0, description="市内交通")
    other: float = Field(default=0, ge=0, description="其他/机动")

    total: float = Field(default=0, ge=0, description="合计")
    per_person: float = Field(default=0, ge=0, description="人均")
    budget: float | None = Field(default=None, description="用户预算，None 表示未提供")
    within_budget: bool | None = Field(default=None, description="是否在预算内，None 表示无法判断")
    overspend: float = Field(default=0, ge=0, description="超支金额（不超支为 0）")

    assumptions: list[str] = Field(default_factory=list, description="计算时使用的假设")
    unknown_prices: list[str] = Field(default_factory=list, description="缺少价格、无法计入的项目")

    @model_validator(mode="after")
    def _check_total(self) -> "BudgetBreakdown":
        # 合计必须等于各项之和，否则说明计算代码有 bug
        s = self.transport + self.accommodation + self.food + self.tickets + self.local_transport + self.other
        if abs(s - self.total) > 1e-6:
            raise ValueError(f"预算合计 {self.total} 与各项之和 {s} 不一致")
        if self.budget is not None and abs(max(0.0, self.total - self.budget) - self.overspend) > 1e-6:
            raise ValueError("overspend 与 total - budget 不一致")
        return self


# ==================== 五、评审 ====================


class ReviewResult(BaseModel):
    """plan_reviewer 节点的输出。"""

    is_reasonable: bool = Field(description="整体是否合理")
    score: int = Field(ge=0, le=100, description="0-100 分")
    problems: list[str] = Field(default_factory=list, description="发现的具体问题")
    suggestions: list[str] = Field(default_factory=list, description="改进建议")
    needs_revision: bool = Field(default=False, description="是否需要重新规划")

    @model_validator(mode="after")
    def _consistency(self) -> "ReviewResult":
        # 说要重排却没说为什么，是自相矛盾的，补一条原因
        if self.needs_revision and not self.problems:
            self.problems.append("需要重新规划，但未说明原因")
        return self


# ==================== 六、最终输出 ====================


class LogEntry(BaseModel):
    """执行过程的一步。前端「Agent 执行过程」区域就展示它。"""

    step: str = Field(description="节点名，如 travel_search")
    title: str = Field(description="给用户看的简短标题")
    detail: str = Field(default="", description="补充说明")
    level: Literal["info", "warning", "error"] = "info"
    timestamp: datetime = Field(default_factory=datetime.now)


class TravelPlan(BaseModel):
    """最终产物。包含结构化数据 + 一份可读的 Markdown。"""

    requirements: TravelRequirements
    itinerary: Itinerary
    budget: BudgetBreakdown
    attractions: list[Attraction] = Field(default_factory=list)
    restaurants: list[Restaurant] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    travel_tips: list[str] = Field(default_factory=list, description="交通建议与注意事项")
    summary: str = Field(default="")
    markdown: str = Field(default="", description="渲染好的 Markdown 全文")
    generated_at: datetime = Field(default_factory=datetime.now)

    @property
    def title(self) -> str:
        dest = self.requirements.destination or "未命名目的地"
        days = self.requirements.days or self.itinerary.total_days
        return f"{dest} {days} 日旅行计划"
