"""
BM25 关键词检索自检脚本（不会清空知识库）。

运行（在项目根目录下）：
    .venv\\Scripts\\python.exe scripts\\check_bm25.py

脚本会把 data/samples 里还没入库的示例文档补进去，然后对比
BM25 和向量检索的结果，方便你直观看到两种方式的差别。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import SUPPORTED_EXTENSIONS
from src.bm25_search import bm25_search, tokenize
from src.document_loader import DocumentParseError
from src.ingest import ingest_document
from src.vector_store import list_documents, search

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"


def step_ingest() -> None:
    """补齐示例文档（已存在的内容会自动跳过，不动你已有的数据）。"""
    print("\n[1/3] 检查示例文档入库情况")
    print("-" * 50)
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            result = ingest_document(path.read_bytes(), path.name)
        except DocumentParseError as exc:
            print(f"  ❌ {path.name}: {exc}")
            continue
        if result["status"] == "added":
            print(f"  ✅ {result['filename']}: 新增 {result['chunks']} 个片段")
        else:
            print(f"  ⏭  {result['filename']}: 已存在，跳过")

    documents = list_documents()
    print(f"\n  当前知识库共 {len(documents)} 个文档：")
    for doc in documents:
        print(f"    📄 {doc['source']}（{doc['chunks']} 个片段）")


def step_tokens() -> None:
    print("\n[2/3] 中文分词效果")
    print("-" * 50)
    for text in ["X1 Air 的重量是多少？", "400-800-1234 客服电话", "星核 M3 处理器"]:
        print(f"  「{text}」→ {tokenize(text)}")


def show_results(title: str, results) -> None:
    print(f"\n  {title}")
    if not results:
        print("    （没有结果）")
        return
    for doc, score in results:
        page = doc.metadata.get("page", 0)
        source = doc.metadata.get("source", "未知文件")
        label = f"{source} 第{page}页" if page else source
        preview = doc.page_content[:70].replace("\n", " ")
        print(f"    [{label}] 得分={score:.4f}  {preview}...")


def step_compare() -> None:
    print("\n[3/3] BM25 与向量检索结果对比（各取前 3 条）")
    print("-" * 50)
    queries = [
        "400-800-1234 客服电话",
        "X1 Air 的重量",
        "笔记本进水了还能保修吗",
        "星核 M3 处理器有几个核心",
    ]
    for query in queries:
        print(f"\n❓ {query}")
        bm25_results = bm25_search(query, k=3)
        show_results("BM25 关键词检索：", bm25_results)

        # 向量检索的距离越小越相似，显示时不用和 BM25 的得分直接比大小
        vector_results = search(query, k=3)
        show_results("向量相似度检索（距离越小越好）：", vector_results)


def main() -> None:
    print("=" * 50)
    print("BM25 关键词检索自检")
    print("=" * 50)
    step_ingest()
    step_tokens()
    step_compare()
    print("\n" + "=" * 50)
    print("完成。注意 BM25 得分越高越好，向量检索距离越小越好，两者不能直接比较。")
    print("=" * 50)


if __name__ == "__main__":
    main()
