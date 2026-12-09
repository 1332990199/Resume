"""
节点 ③：Travel Search（搜索节点）
==================================
这是全项目唯一真正发生 **Function Calling / Tool Calling** 的地方。

流程：
    需求 → 大模型（已绑定 3 个搜索工具）
           ├─ 模型决定：调 search_attractions("成都 美食 自然风景 景点")
           ├─ 代码执行工具，把结果作为 ToolMessage 回传
           ├─ 模型看到结果，决定：再调 search_restaurants(...)
           └─ 模型决定不再调用 → 循环结束
    → 把拿到的结构化对象（ToolMessage.artifact）汇总成 SearchBundle

关键点：
1. 搜什么由模型决定，不是写死的——这是 Agent 和普通管道的区别。
2. 执行工具的是代码，模型只负责发起请求和读结果，不负责"假装搜索"。
3. 有兜底：模型一轮都没调用工具时，代码直接调用三个工具各一次，
   保证后面的节点一定有数据可用。
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

import config
from src.llm import get_llm
from src.schemas import Attraction, Restaurant, SearchBundle, TravelInfo, TravelRequirements
from src.state import TravelState, make_log
from src.tools.executor import LLM_TOOLS, execute_tool_call
from src.tools.search import fetch_attractions, fetch_restaurants, fetch_travel_info

logger = logging.getLogger("agent.nodes.searcher")

STEP_NAME = "travel_search"

SYSTEM_PROMPT = """你是旅行信息搜集助手。你的任务只有一个：为用户的旅行收集资料。

你可以使用三个工具：
- search_attractions：搜索景点
- search_restaurants：搜索当地美食
- search_travel_info：搜索交通、天气和注意事项

必须遵守：
1. 根据用户的目的地和兴趣设计搜索词，搜索词要具体（带上城市名和兴趣关键词）。
2. 每个工具最多调用一次，总共最多调用 3 次。
3. 搜集完资料就停止，不要输出行程计划，不要写总结。
4. 如果某个工具返回"没有搜索到"，不要用同一参数反复重试。"""


def _build_task(requirements: TravelRequirements) -> str:
    parts = [
        f"目的地：{requirements.destination}",
        f"天数：{requirements.days} 天",
        f"人数：{requirements.travelers} 人",
        f"兴趣偏好：{'、'.join(requirements.interests) if requirements.interests else '无特别偏好'}",
    ]
    if requirements.budget:
        parts.append(f"总预算：{requirements.budget:g} 元")
    if requirements.origin:
        parts.append(f"出发城市：{requirements.origin}")

    return "请为下面这次旅行收集资料（景点、美食、交通信息）：\n" + "\n".join(parts)


def _collect(bucket: dict, message) -> int:
    """把一次工具调用的结构化结果收进桶里，返回本次新增的条目数。"""
    name = getattr(message, "name", "") or ""
    artifact = getattr(message, "artifact", None)

    if name == "search_attractions" and isinstance(artifact, list):
        bucket["attractions"].extend(artifact)
        return len(artifact)
    if name == "search_restaurants" and isinstance(artifact, list):
        bucket["restaurants"].extend(artifact)
        return len(artifact)
    if name == "search_travel_info" and isinstance(artifact, TravelInfo):
        if bucket["travel_info"] is None:
            bucket["travel_info"] = artifact
        return 1
    return 0


def _dedupe_by_name(items: list) -> list:
    """按名称去重，保持原有顺序。"""
    seen: set[str] = set()
    result = []
    for item in items:
        key = item.name.strip()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _build_bundle(
    destination: str, bucket: dict
) -> SearchBundle:
    """
    汇总搜索结果。
    重要：重新编号。模型可能调了两次 search_attractions，
    两次返回的编号都从 A1 开始，直接合并会出现重复编号。
    """
    attractions = _dedupe_by_name(bucket["attractions"])[:12]
    attractions = [a.model_copy(update={"id": f"A{i + 1}"}) for i, a in enumerate(attractions)]

    restaurants = _dedupe_by_name(bucket["restaurants"])[:10]
    restaurants = [r.model_copy(update={"id": f"R{i + 1}"}) for i, r in enumerate(restaurants)]

    return SearchBundle(
        destination=destination,
        attractions=attractions,
        restaurants=restaurants,
        travel_info=bucket["travel_info"] or TravelInfo(),
    )


def searcher_node(state: TravelState) -> dict:
    """LangGraph 节点：让模型自主调用搜索工具，汇总成 SearchBundle。"""
    requirements = state.get("requirements")
    if requirements is None or not requirements.destination:
        return {
            "error": "缺少目的地，无法搜索",
            "step": STEP_NAME,
            "execution_log": [make_log(STEP_NAME, "搜索失败", "缺少目的地", level="error")],
        }

    logs = []
    bucket: dict = {"attractions": [], "restaurants": [], "travel_info": None}
    tool_calls_made = 0

    # ---------- 让模型自主调用工具 ----------
    try:
        llm = get_llm(temperature=0).bind_tools(LLM_TOOLS)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=_build_task(requirements)),
        ]

        for round_no in range(1, config.MAX_TOOL_ROUNDS + 1):
            ai_message = llm.invoke(messages)
            messages.append(ai_message)

            calls = getattr(ai_message, "tool_calls", []) or []
            if not calls:
                logger.info("模型第 %d 轮不再调用工具，搜索结束", round_no)
                break

            logger.info("模型第 %d 轮发起 %d 次工具调用", round_no, len(calls))
            for call in calls:
                tool_message = execute_tool_call(call)
                messages.append(tool_message)

                added = _collect(bucket, tool_message)
                tool_calls_made += 1
                args_preview = str(call.get("args", {}))[:80]
                logs.append(
                    make_log(
                        STEP_NAME,
                        f"模型调用 {call.get('name')}",
                        f"参数 {args_preview} → 获得 {added} 条结果",
                    )
                )

    except Exception as e:  # noqa: BLE001
        # 工具调用循环失败不是致命的：下面有兜底，照样能拿到数据
        logger.exception("工具调用循环出错，转入兜底搜索")
        logs.append(
            make_log(STEP_NAME, "工具调用异常，改用直接搜索", str(e)[:120], level="warning")
        )

    # ---------- 兜底：哪一类没搜到，就代码直接调一次 ----------
    fallback_used = []
    if not bucket["attractions"]:
        bucket["attractions"] = fetch_attractions(
            requirements.destination, requirements.interests
        )
        fallback_used.append("景点")
    if not bucket["restaurants"]:
        bucket["restaurants"] = fetch_restaurants(
            requirements.destination, requirements.interests
        )
        fallback_used.append("美食")
    if bucket["travel_info"] is None:
        bucket["travel_info"] = fetch_travel_info(requirements.destination, requirements.origin)
        fallback_used.append("交通信息")

    if fallback_used:
        logs.append(
            make_log(
                STEP_NAME,
                "使用兜底搜索补齐资料",
                f"模型未获取到：{'、'.join(fallback_used)}",
                level="warning",
            )
        )

    bundle = _build_bundle(requirements.destination, bucket)

    if not bundle.attractions and not bundle.restaurants:
        return {
            "error": "没有搜索到任何景点和餐厅，可能是网络问题或搜索额度用尽，请稍后重试。",
            "search_results": bundle,
            "step": STEP_NAME,
            "execution_log": logs + [make_log(STEP_NAME, "搜索失败", "结果为空", level="error")],
        }

    summary = make_log(
        STEP_NAME,
        "资料搜集完成",
        f"模型发起 {tool_calls_made} 次工具调用；"
        f"共整理景点 {len(bundle.attractions)} 个、餐厅 {len(bundle.restaurants)} 家、"
        f"来源 {len(bundle.all_sources())} 条",
    )

    return {
        "search_results": bundle,
        "step": STEP_NAME,
        "execution_log": logs + [summary],
    }
