"""LangGraph 智能旅行规划 Agent —— 核心代码包。"""

# 只要 import 了 src 下的任何模块，就自动初始化日志。
# 否则像 src/tools/search.py 这种直接用 logging.getLogger() 的模块，
# 日志只会被 Python 打印到 stderr，不会写进 logs/app.log。
from src.logger import setup_logging

setup_logging()

