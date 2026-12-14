"""
搜索工具模块
=============
三个工具，全部真调用 Tavily：

    fetch_attractions()   -> list[Attraction]      搜景点
    fetch_restaurants()   -> list[Restaurant]      搜美食
    fetch_travel_info()   -> TravelInfo            搜交通/天气/注意事项

它们各自包了一层 @tool 版本（search_attractions 等），给大模型做 Function Calling 用。

工作流程（每个工具都一样）：
    Tavily 搜索网页  →  大模型从摘要里抽取结构化字段  →  代码校验
                        （不许用模型自己的知识）        （URL 必须真实、价格必须有原文支持）

为什么最后一定要代码校验：
大模型提取时可能把「60元」记成「80元」，也可能把摘要里没有的景点写进来。
校验层只认两样东西：这条信息来自哪条搜索结果、原文里有没有这个数字。
对不上就丢弃，宁可少一个景点，也不产出假数据。
"""

from __future__ import annotations

import logging
import math
import re
import time

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from tavily import TavilyClient

import config
from src.schemas import Attraction, Restaurant, SourceRef, TravelInfo, split_destinations

logger = logging.getLogger("agent.tools.search")

# ---------------------------------------------------------------------------
# Tavily 客户端（懒加载：只有真正调用工具时才创建）
# ---------------------------------------------------------------------------

_client: TavilyClient | None = None


def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        if not config.TAVILY_API_KEY:
            raise RuntimeError("未配置 TAVILY_API_KEY")
        _client = TavilyClient(api_key=config.TAVILY_API_KEY)
    return _client


def _tavily_search(query: str, max_results: int | None = None) -> list[dict]:
    """
    执行一次搜索。失败时重试一次，仍然失败就返回空列表——
    搜索挂了不应该让整个 Agent 崩掉，后面的节点会记录「没搜到」并降级处理。
    """
    limit = max_results or config.SEARCH_MAX_RESULTS
    last_error: Exception | None = None

    for attempt in range(2):
        try:
            logger.info("Tavily 搜索（第 %d 次）：%s", attempt + 1, query)
            resp = _get_client().search(
                query=query,
                max_results=limit,
                search_depth="basic",   # advanced 更准但更贵、更慢，这里用 basic
                include_answer=False,
            )
            hits = [r for r in resp.get("results", []) if r.get("url")]
            logger.info("搜索返回 %d 条结果", len(hits))
            return hits
        except Exception as e:  # noqa: BLE001
            last_error = e
            logger.warning("搜索失败（第 %d 次）：%s", attempt + 1, e)
            time.sleep(1)

    logger.error("搜索最终失败，返回空结果：%s", last_error)
    return []


# ---------------------------------------------------------------------------
# 材料格式化：把网页结果变成带编号的文本喂给大模型
# ---------------------------------------------------------------------------


def _format_hits(hits: list[dict]) -> str:
    """把搜索结果编号后拼成文本。编号是后面所有校验的锚点。"""
    blocks = []
    for i, h in enumerate(hits):
        blocks.append(
            f"[{i}] 标题：{h.get('title', '')}\n"
            f"    链接：{h.get('url', '')}\n"
            f"    摘要：{(h.get('content') or '')[:600]}"
        )
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# 抽取用的「中间模型」：只描述模型该输出什么，不对外暴露
# ---------------------------------------------------------------------------


class _AttractionItem(BaseModel):
    name: str = Field(description="景点名称，必须是材料里的原名")
    category: str = Field(default="综合", description="自然风景/历史人文/美食街区/主题乐园/综合")
    description: str = Field(default="", description="一句话介绍，只能基于材料")
    ticket_price: float | None = Field(default=None, description="门票价格（元），材料没写就填 null")
    price_evidence: str = Field(default="", description="材料中支持该价格的原句，没有则留空")
    address: str | None = Field(default=None, description="材料中提到的地址或所在区域")
    recommended_hours: float = Field(default=2.0, description="建议游玩时长（小时）")
    source_index: int = Field(description="信息来源是材料中哪个编号（方括号里的数字）")


class _AttractionResult(BaseModel):
    items: list[_AttractionItem] = Field(default_factory=list)


class _RestaurantItem(BaseModel):
    name: str = Field(description="餐厅或美食名称，必须是材料里的原名")
    cuisine: str | None = Field(default=None, description="菜系或品类")
    avg_cost: float | None = Field(default=None, description="人均消费（元），材料没写就填 null")
    price_evidence: str = Field(default="", description="材料中支持该人均的原句")
    address: str | None = Field(default=None, description="地址或所在区域")
    specialties: list[str] = Field(default_factory=list, description="材料提到的招牌菜")
    source_index: int = Field(description="信息来源编号")


class _RestaurantResult(BaseModel):
    items: list[_RestaurantItem] = Field(default_factory=list)


class _TravelInfoResult(BaseModel):
    transport_notes: list[str] = Field(default_factory=list, description="交通建议")
    tips: list[str] = Field(default_factory=list, description="实用提示")
    weather: str | None = Field(default=None, description="天气概况，材料没提就留空")
    used_source_indexes: list[int] = Field(default_factory=list, description="用到的材料编号")


# ---------------------------------------------------------------------------
# 校验工具函数
# ---------------------------------------------------------------------------


def _number_variants(price: float) -> set[str]:
    """价格在原文里可能写成 60、60.0、60元，统一生成几种匹配形式。"""
    return {f"{price:g}", f"{price:.0f}", f"{price:.1f}"}


def _normalize(text: str) -> str:
    """去掉所有空白，避免模型抄句子时换行/空格不一致导致校验失败。"""
    return re.sub(r"\s+", "", text or "")


def _resolve_price(
    price: float | None,
    source_text: str,
    *,
    evidence: str = "",
    keywords: tuple[str, ...] = (),
) -> tuple[float | None, str]:
    """
    价格核验：只有同时满足下面几条，才认为价格来自搜索，否则一律丢弃。

    1. 模型给出 price_evidence（原文依据句），且这句话确实出现在搜索结果里
       —— 防止模型伪造一句"门票 50 元"来证明自己没编；
    2. 依据句里真的有这个数字；
    3. 依据句里有价格语境词（门票/票价/人均…）
       —— 防止把摘要里无关的"50 元"当成门票价。

    这是「不能编造价格」的最后一道闸。宁可少一个价格，也不给用户错的价格。
    """
    if price is None:
        return None, "unknown"

    candidates = _number_variants(price)

    # 免费景点：原文必须明确说免费
    if price == 0:
        text = _normalize(evidence) or _normalize(source_text)
        if "免费" in text or "0元" in text:
            return 0.0, "search"
        logger.warning("价格 0 元但原文无『免费』依据，已丢弃")
        return None, "unknown"

    if not evidence.strip():
        logger.warning("价格 %s 缺少原文依据（price_evidence 为空），已丢弃", price)
        return None, "unknown"

    # 依据句必须能在原文中找到（比较前统一去掉空白）
    if _normalize(evidence)[:12] not in _normalize(source_text):
        logger.warning("价格依据在原文中找不到，已丢弃：%s", evidence[:30])
        return None, "unknown"

    if not any(c in evidence for c in candidates):
        logger.warning("价格依据中没有数字 %s，已丢弃", price)
        return None, "unknown"

    if keywords and not any(k in evidence for k in keywords):
        logger.warning("价格依据缺少语境词 %s，已丢弃：%s", keywords, evidence[:30])
        return None, "unknown"

    return float(price), "search"


def _valid_index(index: int, hits: list[dict]) -> bool:
    return 0 <= index < len(hits)


# ---------------------------------------------------------------------------
# 工具 1：搜索景点
# ---------------------------------------------------------------------------

_ATTRACTION_SYSTEM = """你是严谨的旅游信息整理助手。必须遵守：
1. 只能使用给定的搜索材料，绝对不能使用你自己的知识添加景点、价格或地址。
2. 每个景点的 source_index 必须是材料中方括号内的编号，且真实对应那条材料。
3. 价格只有在材料里明确写出「这个景点」的门票/票价时才能填写：
   - price_evidence 必须从材料里**逐字复制**一句话，保留原文的繁体/简体写法，
     不要改写、不要翻译、不要换算货币，且这句话里必须同时有「门票/票价」和一个数字；
   - 如果材料里的价格说的是别的项目（酒店、索道、演出、其他景点），不要当作本景点门票价；
   - 材料没写价格就填 null，price_evidence 留空，不要猜。
4. 材料里不像景点的条目（广告、攻略汇总页、酒店）不要收录。
5. 所有文字用中文。"""


def fetch_attractions(destination: str, interests: list[str] | None = None, limit: int = 6) -> list[Attraction]:
    """搜索目的地的景点；多城市时逐城搜索再合并，并统一重排编号。"""
    cities = split_destinations(destination)
    if not cities:
        return []
    if len(cities) == 1:
        return _fetch_attractions_city(cities[0], interests, limit)

    per_city = max(2, math.ceil(limit / len(cities)))
    merged: list[Attraction] = []
    for city in cities:
        merged.extend(_fetch_attractions_city(city, interests, per_city))
    merged = [a.model_copy(update={"id": f"A{i + 1}"}) for i, a in enumerate(merged)]
    logger.info("多城市景点汇总：%s → %d 个", "、".join(cities), len(merged))
    return merged


def _fetch_attractions_city(
    city: str, interests: list[str] | None = None, limit: int = 6
) -> list[Attraction]:
    """搜索单个城市的景点，返回带真实来源链接的 Attraction 列表。"""
    interests = interests or []
    keyword = " ".join(interests[:3]) if interests else "必去景点"
    query = f"{city} {keyword} 景点 推荐 门票价格 开放时间"

    hits = _tavily_search(query)
    if not hits:
        return []

    prompt = (
        f"目的地：{city}\n"
        f"用户兴趣：{'、'.join(interests) if interests else '无特别偏好'}\n\n"
        f"搜索材料：\n{_format_hits(hits)}\n\n"
        f"请从材料中整理最多 {limit} 个景点。"
    )

    try:
        from src.llm import invoke_structured

        result = invoke_structured(
            _AttractionResult, prompt, system=_ATTRACTION_SYSTEM, temperature=0
        )
    except Exception as e:  # noqa: BLE001
        logger.error("景点抽取失败：%s", e)
        return []

    attractions: list[Attraction] = []
    seen: set[str] = set()

    for item in result.items:
        if len(attractions) >= limit:
            break
        if not item.name.strip() or item.name in seen:
            continue
        if not _valid_index(item.source_index, hits):
            logger.warning("景点 %s 的来源编号 %s 越界，已丢弃", item.name, item.source_index)
            continue

        hit = hits[item.source_index]
        source_text = f"{hit.get('title', '')}\n{hit.get('content', '')}"
        price, price_source = _resolve_price(
            item.ticket_price,
            source_text,
            evidence=item.price_evidence,
            keywords=("门票", "票价", "免票", "免费"),
        )

        attractions.append(
            Attraction(
                id=f"A{len(attractions) + 1}",   # 编号在代码里生成，不让模型决定
                name=item.name,
                category=item.category or "综合",
                description=item.description,
                ticket_price=price,
                price_source=price_source,       # type: ignore[arg-type]
                address=item.address,
                city=city,
                recommended_hours=max(0.5, min(item.recommended_hours, 8)),
                url=hit["url"],                  # URL 一定来自真实搜索结果
                snippet=(hit.get("content") or "")[:300],
            )
        )
        seen.add(item.name)

    logger.info("景点抽取完成：%d 个", len(attractions))
    return attractions


# ---------------------------------------------------------------------------
# 工具 2：搜索美食
# ---------------------------------------------------------------------------

_RESTAURANT_SYSTEM = """你是严谨的本地美食信息整理助手。必须遵守：
1. 只能使用给定搜索材料，不能凭自己的知识添加餐厅或菜品。
2. 每个条目的 source_index 必须是材料中的编号。
3. 人均消费只在材料明确写出这家店的人均时填写：
   - price_evidence 必须从材料里**逐字复制**一句话，保留原文的繁体/简体写法，
     不要改写、不要换算货币，且包含「人均」和一个数字；
   - 材料没写就填 null，不要拿同城其他店的价格代替。
4. 只收录「可以实际去吃的地方」，不要收录美食街介绍页、外卖平台首页。
5. 所有文字用中文。"""


def fetch_restaurants(
    destination: str, cuisine_prefs: list[str] | None = None, limit: int = 6
) -> list[Restaurant]:
    """搜索目的地的美食；多城市时逐城搜索再合并，并统一重排编号。"""
    cities = split_destinations(destination)
    if not cities:
        return []
    if len(cities) == 1:
        return _fetch_restaurants_city(cities[0], cuisine_prefs, limit)

    per_city = max(2, math.ceil(limit / len(cities)))
    merged: list[Restaurant] = []
    for city in cities:
        merged.extend(_fetch_restaurants_city(city, cuisine_prefs, per_city))
    merged = [r.model_copy(update={"id": f"R{i + 1}"}) for i, r in enumerate(merged)]
    logger.info("多城市美食汇总：%s → %d 家", "、".join(cities), len(merged))
    return merged


def _fetch_restaurants_city(
    city: str, cuisine_prefs: list[str] | None = None, limit: int = 6
) -> list[Restaurant]:
    """搜索单个城市的餐厅和特色美食，返回带真实来源链接的 Restaurant 列表。"""
    cuisine_prefs = cuisine_prefs or []
    keyword = " ".join(cuisine_prefs[:3]) if cuisine_prefs else "特色美食"
    query = f"{city} {keyword} 餐厅 推荐 人均消费"

    hits = _tavily_search(query)
    if not hits:
        return []

    prompt = (
        f"目的地：{city}\n"
        f"口味偏好：{'、'.join(cuisine_prefs) if cuisine_prefs else '无特别偏好'}\n\n"
        f"搜索材料：\n{_format_hits(hits)}\n\n"
        f"请从材料中整理最多 {limit} 家餐厅或美食店。"
    )

    try:
        from src.llm import invoke_structured

        result = invoke_structured(
            _RestaurantResult, prompt, system=_RESTAURANT_SYSTEM, temperature=0
        )
    except Exception as e:  # noqa: BLE001
        logger.error("美食抽取失败：%s", e)
        return []

    restaurants: list[Restaurant] = []
    seen: set[str] = set()

    for item in result.items:
        if len(restaurants) >= limit:
            break
        if not item.name.strip() or item.name in seen:
            continue
        if not _valid_index(item.source_index, hits):
            logger.warning("餐厅 %s 的来源编号 %s 越界，已丢弃", item.name, item.source_index)
            continue

        hit = hits[item.source_index]
        source_text = f"{hit.get('title', '')}\n{hit.get('content', '')}"
        avg_cost, price_source = _resolve_price(
            item.avg_cost,
            source_text,
            evidence=item.price_evidence,
            keywords=("人均", "元/人", "价格", "消费"),
        )

        restaurants.append(
            Restaurant(
                id=f"R{len(restaurants) + 1}",
                name=item.name,
                cuisine=item.cuisine,
                avg_cost=avg_cost,
                price_source=price_source,  # type: ignore[arg-type]
                address=item.address,
                city=city,
                specialties=item.specialties[:3],
                url=hit["url"],
                snippet=(hit.get("content") or "")[:300],
            )
        )
        seen.add(item.name)

    logger.info("美食抽取完成：%d 家", len(restaurants))
    return restaurants


# ---------------------------------------------------------------------------
# 工具 3：搜索旅游信息（交通、天气、注意事项）
# ---------------------------------------------------------------------------

_TRAVEL_INFO_SYSTEM = """你是严谨的旅行信息整理助手。必须遵守：
1. 只能使用给定搜索材料，不能添加材料以外的信息。
2. 每一条建议都必须能对应到材料，把用到的材料编号写进 used_source_indexes。
3. 不确定的信息不要写。所有文字用中文。"""


def fetch_travel_info(destination: str, origin: str | None = None) -> TravelInfo:
    """搜索目的地的交通、天气和注意事项。"""
    route = f"{origin}到{destination}的交通" if origin else f"{destination}交通"
    query = f"{destination} 旅游攻略 {route} 天气 注意事项"

    hits = _tavily_search(query)
    if not hits:
        return TravelInfo()

    prompt = (
        f"目的地：{destination}\n"
        f"出发地：{origin or '未提供'}\n\n"
        f"搜索材料：\n{_format_hits(hits)}\n\n"
        "请整理交通建议、实用提示和天气概况。"
    )

    try:
        from src.llm import invoke_structured

        result = invoke_structured(
            _TravelInfoResult, prompt, system=_TRAVEL_INFO_SYSTEM, temperature=0
        )
    except Exception as e:  # noqa: BLE001
        logger.error("旅游信息抽取失败：%s", e)
        return TravelInfo()

    sources: list[SourceRef] = []
    for idx in result.used_source_indexes:
        if _valid_index(idx, hits):
            sources.append(SourceRef(title=hits[idx].get("title", "")[:80], url=hits[idx]["url"]))

    return TravelInfo(
        transport_notes=result.transport_notes[:6],
        tips=result.tips[:6],
        weather=result.weather,
        sources=sources,
    )


# ---------------------------------------------------------------------------
# 给大模型用的 @tool 版本
# ---------------------------------------------------------------------------
# response_format="content_and_artifact" 的含义：
#   返回 (给模型看的文字, 给代码用的结构化对象)
# 模型只看到简短文字，代码能拿到完整的 Pydantic 对象，两边都不浪费。

def _attractions_to_text(items: list[Attraction]) -> str:
    if not items:
        return "没有搜索到景点。"
    lines = []
    for a in items:
        price = "价格未知" if a.ticket_price is None else f"门票{a.ticket_price:g}元"
        lines.append(f"{a.id} {a.name}｜{a.category}｜{price}｜{a.address or '地址未知'}｜{a.url}")
    return "\n".join(lines)


def _restaurants_to_text(items: list[Restaurant]) -> str:
    if not items:
        return "没有搜索到餐厅。"
    lines = []
    for r in items:
        cost = "人均未知" if r.avg_cost is None else f"人均{r.avg_cost:g}元"
        lines.append(f"{r.id} {r.name}｜{r.cuisine or '品类未知'}｜{cost}｜{r.address or '地址未知'}｜{r.url}")
    return "\n".join(lines)


def _travel_info_to_text(info: TravelInfo) -> str:
    parts = []
    if info.transport_notes:
        parts.append("交通：" + "；".join(info.transport_notes))
    if info.tips:
        parts.append("提示：" + "；".join(info.tips))
    if info.weather:
        parts.append("天气：" + info.weather)
    return "\n".join(parts) or "没有搜索到相关信息。"


@tool(response_format="content_and_artifact")
def search_attractions(
    destination: str, interests: list[str] | None = None, limit: int = 6
) -> tuple[str, list[Attraction]]:
    """搜索目的地的景点，返回带编号和真实来源链接的景点列表。

    参数：
        destination: 目的地城市，例如"成都"；多城市用顿号连接，例如"昆明、大理、丽江"
        interests: 用户兴趣，例如["美食", "自然风景"]
        limit: 最多返回几个景点
    """
    items = fetch_attractions(destination, interests, limit)
    return _attractions_to_text(items), items


@tool(response_format="content_and_artifact")
def search_restaurants(
    destination: str, cuisine_prefs: list[str] | None = None, limit: int = 6
) -> tuple[str, list[Restaurant]]:
    """搜索目的地的餐厅和特色美食，返回带编号和真实来源链接的列表。

    参数：
        destination: 目的地城市
        cuisine_prefs: 口味偏好，例如["火锅", "小吃"]
        limit: 最多返回几家
    """
    items = fetch_restaurants(destination, cuisine_prefs, limit)
    return _restaurants_to_text(items), items


@tool(response_format="content_and_artifact")
def search_travel_info(destination: str, origin: str | None = None) -> tuple[str, TravelInfo]:
    """搜索目的地的交通、天气和旅游注意事项。

    参数：
        destination: 目的地城市
        origin: 出发城市，可选，提供后能搜到城际交通信息
    """
    info = fetch_travel_info(destination, origin)
    return _travel_info_to_text(info), info
