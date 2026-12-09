"""
全局配置模块
=============
作用：整个项目里所有 os.getenv() 都只在这个文件出现一次。
其他文件需要配置时，统一 `import config` 然后读 config.XXX。

好处：
1. 想换模型 / 换接口地址，只改这里或改 .env，不用全文搜索。
2. 有 Key 没 Key 一目了然，不会出现"某个文件偷偷写死了 Key"。
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（config.py 所在目录）。所有路径都基于它，避免"从哪个目录运行"导致的路径问题。
BASE_DIR = Path(__file__).resolve().parent

# 读取 .env 文件。注意：python-dotenv 默认不覆盖已经存在的系统环境变量，
# 所以你在系统环境变量里配的 Key 优先级更高，.env 只是本地开发的备选。
load_dotenv(BASE_DIR / ".env")


# ==================== 大模型配置 ====================
# AGICTO 平台（OpenAI 兼容接口），推理模型用 deepseek-v4-flash
AGICTO_API_KEY: str = os.getenv("AGICTO_API_KEY", "").strip()
AGICTO_BASE_URL: str = os.getenv("AGICTO_BASE_URL", "https://api.agicto.cn/v1").strip()
AGICTO_MODEL: str = os.getenv("AGICTO_MODEL", "deepseek-v4-flash").strip()

# 向量模型：v1 版本还用不到，先留着；v2 可以做「景点语义检索」扩展
AGICTO_EMBEDDING_MODEL: str = os.getenv("AGICTO_EMBEDDING_MODEL", "text-embedding-v4").strip()

# 温度：0 = 最稳定，适合抽取/计算类任务；0.7 = 更有文采，适合写文案
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
# 单次请求超时（秒）。大模型偶尔很慢，给足一点时间
LLM_TIMEOUT: int = int(os.getenv("LLM_TIMEOUT", "120"))


# ==================== 搜索配置 ====================
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "").strip()
# 每次搜索返回的最大结果数（Tavily 免费额度有限，别设太大）
SEARCH_MAX_RESULTS: int = int(os.getenv("SEARCH_MAX_RESULTS", "5"))


# ==================== Agent 运行参数 ====================
# 评审不通过时最多重排几次，防止无限循环
MAX_REVISION: int = int(os.getenv("MAX_REVISION", "2"))
# travel_search 节点里模型最多进行几轮工具调用
MAX_TOOL_ROUNDS: int = int(os.getenv("MAX_TOOL_ROUNDS", "3"))


# ==================== 日志与输出 ====================
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_DIR: Path = BASE_DIR / "logs"
OUTPUT_DIR: Path = BASE_DIR / "outputs"

LOG_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def missing_keys() -> list[str]:
    """返回缺失的必需环境变量名，供启动时统一检查。"""
    missing = []
    if not AGICTO_API_KEY:
        missing.append("AGICTO_API_KEY")
    if not TAVILY_API_KEY:
        missing.append("TAVILY_API_KEY")
    return missing


def assert_ready() -> None:
    """启动前置检查：缺少 Key 时给出一句人话，而不是等到调用时抛难懂的报错。"""
    missing = missing_keys()
    if missing:
        raise RuntimeError(
            "缺少环境变量：" + "、".join(missing) + "\n"
            "请检查：1) 系统环境变量是否生效（需要重开终端）"
            "  2) 或把 .env.example 复制为 .env 并填写"
        )
