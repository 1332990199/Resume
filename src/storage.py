"""
存储模块
=========
把生成的旅行计划保存到 outputs/ 目录，一份 Markdown 给人看，一份 JSON 方便程序读。

文件名的格式：20261208-153000_成都_3_日旅行计划.md
带时间戳是为了同名计划不会互相覆盖。
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import config
from src.schemas import TravelPlan

logger = logging.getLogger("agent.storage")


def _safe_filename(text: str) -> str:
    """去掉文件名里不能用的字符（Windows 下 \\ / : * ? " < > | 都不行）。"""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", text).strip("_")
    return cleaned[:50] or "plan"


def save_plan(plan: TravelPlan) -> tuple[Path, Path]:
    """保存计划，返回 (Markdown 路径, JSON 路径)。"""
    stamp = plan.generated_at.strftime("%Y%m%d-%H%M%S")
    base = f"{stamp}_{_safe_filename(plan.title)}"

    md_path = config.OUTPUT_DIR / f"{base}.md"
    json_path = config.OUTPUT_DIR / f"{base}.json"

    md_path.write_text(plan.markdown, encoding="utf-8")
    json_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    logger.info("计划已保存：%s", md_path.name)
    return md_path, json_path


def list_saved_plans() -> list[Path]:
    """按时间倒序列出已保存的 Markdown 计划。"""
    return sorted(config.OUTPUT_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)


def load_plan(json_path: Path) -> TravelPlan:
    """从 JSON 文件恢复计划，前端"查看历史计划"会用到。"""
    return TravelPlan.model_validate_json(json_path.read_text(encoding="utf-8"))
