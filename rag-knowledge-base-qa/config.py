"""
config.py —— 全项目唯一的配置入口

设计原则：
1. 所有配置都从"环境变量 / .env 文件"读取，代码里不写死任何密钥；
2. 其他模块统一 `from config import xxx`，想改参数只改这一处；
3. 路径统一使用 pathlib.Path，避免 Windows 下反斜杠转义的坑。
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------- 基础路径 ----------------
BASE_DIR = Path(__file__).resolve().parent       # 项目根目录
DATA_DIR = BASE_DIR / "data"                     # 数据目录
CHROMA_DIR = DATA_DIR / "chroma"                 # 向量库持久化目录

# 加载项目根目录下的 .env 文件。
# 注意：load_dotenv 默认不会覆盖"已经存在的系统环境变量"，
# 所以你在 Windows 里配好的 AGICTO_API_KEY 依然优先生效。
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    """读取环境变量，并去掉首尾空格（防止复制粘贴时带上空格）。"""
    return os.getenv(name, default).strip()


# ---------------- 大模型服务 ----------------
AGICTO_BASE_URL = _env("AGICTO_BASE_URL", "https://api.agicto.cn/v1")
AGICTO_API_KEY = _env("AGICTO_API_KEY")
CHAT_MODEL = _env("CHAT_MODEL", "deepseek-v4-flash")          # 对话模型
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "text-embedding-v4")  # 向量模型
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.3"))

# ---------------- 向量库 ----------------
COLLECTION_NAME = _env("COLLECTION_NAME", "knowledge_base")
EMBEDDING_BATCH_SIZE = 10  # 一次请求最多送多少段文本给向量模型

# ---------------- 文本切片 ----------------
CHUNK_SIZE = int(_env("CHUNK_SIZE", "500"))       # 每个文本片段的最大字符数
CHUNK_OVERLAP = int(_env("CHUNK_OVERLAP", "80"))  # 相邻片段重叠的字符数

# ---------------- 检索 ----------------
TOP_K = int(_env("TOP_K", "4"))  # 每次检索后交给大模型的文档片段数量

# ---------------- 混合检索 ----------------
# 向量检索负责"语义相近"，BM25 负责"关键词精确命中"，两路结果用 RRF 融合。
HYBRID_SEARCH = _env("HYBRID_SEARCH", "true").lower() not in {"0", "false", "off", "no"}
HYBRID_CANDIDATE_K = int(_env("HYBRID_CANDIDATE_K", "10"))  # 每路先各取多少条候选
RRF_K = int(_env("RRF_K", "60"))  # RRF 平滑常数，越大越削弱"排名第一"的优势

# ---------------- 文件上传 ----------------
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def check_config() -> None:
    """启动前检查关键配置。缺东西时给出人能看懂的提示，而不是一堆英文报错。"""
    if not AGICTO_API_KEY:
        raise RuntimeError(
            "没有找到 AGICTO_API_KEY。请任选一种方式配置：\n"
            "  1. 在 Windows 系统环境变量中新增 AGICTO_API_KEY=你的Key（推荐）\n"
            "  2. 在项目根目录的 .env 文件中写：AGICTO_API_KEY=你的Key"
        )
