"""
阶段 0 验收脚本：环境自检
=========================
运行：
    .venv/Scripts/python.exe scripts/check_env.py

检查四件事：
1. config.py 能从环境变量 / .env 读到配置
2. src/logger.py 能正常写日志
3. src/llm.py 能调通大模型（普通对话 + 结构化输出）
4. Tavily 搜索能用，并且返回带 URL 的真实结果

四项全过，才进入阶段 1。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 让脚本能 import 到项目根目录下的 config / src
# （直接运行 scripts/xxx.py 时，Python 只把 scripts/ 加进搜索路径，不会加项目根目录）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field  # noqa: E402

import config  # noqa: E402
from src.llm import get_llm, invoke_structured  # noqa: E402
from src.logger import get_logger  # noqa: E402

logger = get_logger("check_env")

PASS = "[OK]  "
FAIL = "[FAIL]"


def section(title: str) -> None:
    print()
    print("=" * 64)
    print(title)
    print("=" * 64)


def check_config() -> bool:
    section("1. 配置检查 (config.py)")
    ok = True
    for name in ("AGICTO_API_KEY", "TAVILY_API_KEY"):
        value = getattr(config, name)
        if value:
            # 只打印长度，绝不打印 Key 内容
            print(f"{PASS} {name} 已读取，长度 {len(value)}")
        else:
            print(f"{FAIL} {name} 未读取到")
            ok = False
    print(f"      base_url = {config.AGICTO_BASE_URL}")
    print(f"      model    = {config.AGICTO_MODEL}")
    print(f"      max_revision = {config.MAX_REVISION}, "
          f"max_tool_rounds = {config.MAX_TOOL_ROUNDS}")
    return ok


def check_logger() -> bool:
    section("2. 日志检查 (src/logger.py)")
    try:
        logger.info("这是一条测试日志，应该同时出现在控制台和 logs/app.log")
        print(f"{PASS} 日志写入成功，日志文件：{config.LOG_DIR / 'app.log'}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} 日志异常：{type(e).__name__}: {e}")
        return False


class CityInfo(BaseModel):
    """测试用的结构化输出模型"""

    city: str = Field(description="城市名称")
    specialty: list[str] = Field(description="当地特产，最多 3 个")


def check_llm() -> bool:
    section("3. 大模型检查 (src/llm.py)")
    ok = True

    # 3.1 普通对话
    try:
        llm = get_llm()
        reply = llm.invoke("只回答两个字：你好")
        print(f"{PASS} 普通对话正常，回复：{reply.content!r}")
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} 普通对话失败：{type(e).__name__}: {e}")
        return False

    # 3.2 结构化输出（函数调用 + 兜底逻辑）
    try:
        result = invoke_structured(CityInfo, "成都有什么特产？")
        print(f"{PASS} 结构化输出正常：{result}")
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} 结构化输出失败：{type(e).__name__}: {e}")
        ok = False

    return ok


def check_tavily() -> bool:
    section("4. 搜索检查 (Tavily)")
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        resp = client.search("成都 宽窄巷子 门票价格 开放时间", max_results=2)
        results = resp.get("results", [])
        if not results:
            print(f"{FAIL} 搜索没有返回结果")
            return False
        for r in results:
            print(f"{PASS} {r['title'][:36]} -> {r['url']}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} Tavily 调用失败：{type(e).__name__}: {e}")
        return False


def main() -> int:
    print("LangGraph 旅行规划 Agent —— 环境自检")
    results = [
        check_config(),
        check_logger(),
        check_llm(),
        check_tavily(),
    ]
    section("结果")
    if all(results):
        print(f"{PASS} 全部通过，可以进入阶段 1（数据契约）")
        return 0
    print(f"{FAIL} 有检查未通过，请先解决上面的问题")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
