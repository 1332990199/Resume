"""
日志模块
=========
用法：
    from src.logger import get_logger
    logger = get_logger(__name__)
    logger.info("开始搜索 %s 的景点", destination)

日志同时输出到控制台和 logs/app.log，方便出问题时回看。
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

import config

_configured = False


def setup_logging() -> None:
    """初始化日志（只执行一次，重复调用会直接返回）。"""
    global _configured
    if _configured:
        return

    level = getattr(logging, config.LOG_LEVEL, logging.INFO)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    root = logging.getLogger("agent")
    root.setLevel(level)
    root.propagate = False  # 不要重复往 root logger 输出

    # 1) 控制台输出
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    # 2) 文件输出：单个文件最大 2MB，保留 3 个备份，UTF-8 编码避免中文乱码
    file_handler = RotatingFileHandler(
        config.LOG_DIR / "app.log",
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    # 第三方库的日志太吵，只保留警告以上
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """获取带 'agent.' 前缀的 logger，保证所有日志落在同一个 handler 上。"""
    setup_logging()
    if not name.startswith("agent"):
        name = f"agent.{name}"
    return logging.getLogger(name)
