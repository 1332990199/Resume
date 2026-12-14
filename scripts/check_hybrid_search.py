"""
混合检索自检脚本（不会清空知识库）。

运行（在项目根目录下）：
    .venv\\Scripts\\python.exe scripts\\check_hybrid_search.py

对同一个问题分别看三路结果：
    向量检索（语义） / BM25（关键词） / RRF 融合后的最终结果
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import SUPPORTED_EXTENSIONS
from src.bm25_search import bm25_search
from src.document_loader import DocumentParseError
from src.hybrid_search import hybrid_search
from src.ingest import ingest_document
from src.vector_store import list_documents, search

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"


def ensure_documents() -> None:
    """补齐示例文档（已存在的内容自动跳过）。"""
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            ingest_document(path.read_bytes(), path.name)
        except DocumentParseError as exc:
            print(f"  ❌ {path.name}: {exc}")
    print(f"知识库当前共 {len(list_documents())} 个文档")


def label(doc) -> str:
    page = doc.metadata.get("page", 0)
    source = doc.metadata.get("source", "未知文件")
    return f"{source} 第{page}页" if page else source


def show(title: str, results, score_text) -> None:
    print(f"\n  {title}")
    if not results:
        print("    （没有结果）")
        return
    for doc, score in results:
        preview = doc.page_content[:60].replace("\n", " ")
        print(f"    [{label(doc)}] {score_text(doc, score)}  {preview}...")


def main() -> None:
    print("=" * 60)
    print("混合检索自检：向量 + BM25 → RRF 融合")
    print("=" * 60)
    ensure_documents()

    queries = [
        "400-800-1234 客服电话",       # 精确数字：BM25 的强项
        "笔记本进水了还能保修吗",        # 语义表述：向量检索的强项
        "X1 Air 的重量",               # 型号 + 参数
        "星核 M3 有几个核心",           # 型号 + 专有名词
    ]

    for query in queries:
        print("\n" + "=" * 60)
        print(f"❓ {query}")
        print("-" * 60)

        vector_results = search(query, k=3)
        bm25_results = bm25_search(query, k=3)
        hybrid_results = hybrid_search(query, k=4)

        show("向量检索（距离越小越好）：", vector_results, lambda d, s: f"距离={s:.4f}")
        show("BM25 检索（得分越高越好）：", bm25_results, lambda d, s: f"得分={s:.4f}")
        show(
            "RRF 混合检索（最终结果）：",
            hybrid_results,
            lambda d, s: (
                f"融合分={s:.4f} 命中={' + '.join(d.metadata.get('retrievers', []))}"
            ),
        )

    print("\n" + "=" * 60)
    print("完成。重点看两件事：")
    print("1. BM25 是否让精确词（电话、型号）排到前面；")
    print("2. 融合结果是否同时包含两路各自的强项。")
    print("=" * 60)


if __name__ == "__main__":
    main()
