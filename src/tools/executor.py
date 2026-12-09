"""
工具注册表
===========
把工具分成两类，这个区别是本项目的核心设计之一：

1. LLM_TOOLS —— 大模型可以调用的工具（3 个搜索工具）
   模型通过 Function Calling 决定「搜什么、搜几次」。

2. CODE_TOOLS —— 只能由代码调用的工具（预算、行程组装）
   模型不能碰。预算必须算得准，行程必须符合结构，这些交给模型就是灾难。

注意：工具函数本身既可以给图里的节点直接调用，也可以给模型调用，
所以每个工具都能脱离 Agent 单独测试——这是阶段 2 的一部分。
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from langchain_core.messages import ToolMessage

from src.tools.budget import calculate_budget
from src.tools.itinerary import generate_itinerary
from src.tools.search import search_attractions, search_restaurants, search_travel_info

logger = logging.getLogger("agent.tools.executor")

# ---------------------------------------------------------------- 注册表

# 可以暴露给大模型的工具（配 bind_tools 使用）
LLM_TOOLS = [search_attractions, search_restaurants, search_travel_info]

# 名字 → 工具对象，执行 Tool Call 时用
LLM_TOOL_MAP = {t.name: t for t in LLM_TOOLS}

# 只给代码用的工具
CODE_TOOLS: dict[str, Callable[..., Any]] = {
    "calculate_budget": calculate_budget,
    "generate_itinerary": generate_itinerary,
}


def execute_tool_call(tool_call: dict) -> ToolMessage:
    """
    执行一条模型发起的 Tool Call，返回 ToolMessage。

    参数 tool_call 是模型输出的结构，长这样：
        {"name": "search_attractions", "args": {...}, "id": "call_abc", "type": "tool_call"}

    关键点：
    - ToolMessage 必须带上 tool_call_id，模型才知道这是对哪次调用的回应；
    - 工具抛异常时不要让它冒出去，包装成错误信息返回给模型，
      模型看到「搜索失败」会自己决定换关键词重试或放弃。
    """
    name = tool_call.get("name", "")
    args = tool_call.get("args", {}) or {}
    call_id = tool_call.get("id", "")

    tool = LLM_TOOL_MAP.get(name)
    if tool is None:
        logger.warning("模型请求了不存在的工具：%s", name)
        return ToolMessage(
            content=f"错误：没有名为 {name} 的工具。可用工具：{', '.join(LLM_TOOL_MAP)}",
            tool_call_id=call_id,
            name=name,
        )

    try:
        logger.info("执行工具 %s，参数：%s", name, args)
        # 传入完整的 tool_call（含 tool_call_id），这样返回的 ToolMessage 会自动关联
        return tool.invoke(tool_call)
    except Exception as e:  # noqa: BLE001
        logger.error("工具 %s 执行失败：%s", name, e)
        return ToolMessage(
            content=f"工具 {name} 执行失败：{type(e).__name__}: {e}",
            tool_call_id=call_id,
            name=name,
        )


def tool_catalog() -> str:
    """返回工具清单文本，写进系统提示词里，让模型知道自己有哪些工具。"""
    lines = []
    for t in LLM_TOOLS:
        first_line = (t.description or "").strip().splitlines()[0]
        lines.append(f"- {t.name}：{first_line}")
    return "\n".join(lines)
