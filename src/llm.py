"""
大模型工厂模块
===============
作用：统一创建 LLM 实例。所有节点都通过这里的函数拿模型，不要自己 new ChatOpenAI。

设计要点：
1. 用 lru_cache 缓存实例：同样的参数只创建一次，避免重复建立连接。
2. invoke_structured() 封装了「结构化输出 + 失败兜底」，
   节点里只需要写 `result = invoke_structured(Schema, prompt)`，
   不用每个节点都写一遍 try/except。
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

import config

logger = logging.getLogger("agent.llm")

T = TypeVar("T", bound=BaseModel)


@lru_cache(maxsize=4)
def get_llm(temperature: float = config.LLM_TEMPERATURE) -> ChatOpenAI:
    """
    创建一个连接 AGICTO 的 ChatOpenAI 实例。

    ChatOpenAI 虽然名字叫 OpenAI，但它就是一个「OpenAI 协议客户端」，
    只要服务端兼容这个协议（AGICTO / DeepSeek / 通义 都兼容），换 base_url 就能用。
    """
    if not config.AGICTO_API_KEY:
        raise RuntimeError("未配置 AGICTO_API_KEY，无法创建大模型实例")

    return ChatOpenAI(
        model=config.AGICTO_MODEL,
        api_key=config.AGICTO_API_KEY,
        base_url=config.AGICTO_BASE_URL,
        temperature=temperature,
        timeout=config.LLM_TIMEOUT,
        max_retries=2,  # 网络抖动时自动重试 2 次
    )


def get_structured_llm(schema: type[T], temperature: float = config.LLM_TEMPERATURE):
    """
    返回一个「输入文本 → 输出 Pydantic 对象」的可调用模型。

    底层使用的是模型的 Function Calling 能力：
    LangChain 会把 schema 转成工具定义，让模型按格式返回参数，再解析成对象。
    """
    return get_llm(temperature).with_structured_output(schema)


def invoke_structured(
    schema: type[T],
    prompt: str,
    *,
    system: str | None = None,
    temperature: float = config.LLM_TEMPERATURE,
) -> T:
    """
    调用模型并拿到结构化结果，带三层兜底。

    第 1 次：Function Calling 方式（最可靠）
    第 2 次：json_mode 方式（模型直接吐 JSON 字符串，我们手动解析）
    都失败：抛出 RuntimeError，由节点捕获后写入 state["error"]
    """
    if system:
        messages = [SystemMessage(content=system), HumanMessage(content=prompt)]
    else:
        messages = [HumanMessage(content=prompt)]

    # ---------- 第 1 次：Function Calling ----------
    try:
        result = get_structured_llm(schema, temperature).invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, str):
            # 有的模型不支持工具调用，会把 JSON 当普通文本返回，甚至包一层 ```json
            # 这种情况不用再调一次模型，直接剥掉代码块解析即可，省钱省时间
            logger.info("模型返回了文本而不是对象，按 JSON 解析")
            return schema.model_validate_json(_strip_code_fence(result))
        # 个别模型会返回 dict 而不是对象，这里统一转一下
        return schema.model_validate(result)
    except Exception as e:  # noqa: BLE001  # 包含 ValidationError / 网络错误 / 模型不支持
        logger.warning("结构化输出第 1 次失败（function_calling）：%s", e)

    # ---------- 第 2 次：json_mode ----------
    # json_mode 要求提示词里明确出现 "json" 字样，否则有些模型会拒绝
    json_schema = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    json_prompt = f"{prompt}\n\n请只输出一个 json 对象，不要输出任何解释，格式必须符合下面的 json schema：\n{json_schema}"
    if system:
        messages = [SystemMessage(content=system), HumanMessage(content=json_prompt)]
    else:
        messages = [HumanMessage(content=json_prompt)]

    try:
        llm = get_llm(temperature).bind(response_format={"type": "json_object"})
        raw = llm.invoke(messages).content
        return schema.model_validate_json(_strip_code_fence(str(raw)))
    except Exception as e:  # noqa: BLE001
        logger.error("结构化输出第 2 次失败（json_mode）：%s", e)
        raise RuntimeError(f"模型未能返回符合 {schema.__name__} 结构的合法数据") from e


def _strip_code_fence(text: str) -> str:
    """去掉模型可能包裹的 ```json ... ``` 代码块标记。"""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # 去掉第一行的 ```json 和最后一行的 ```
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        text = "\n".join(lines).strip()
    return text
