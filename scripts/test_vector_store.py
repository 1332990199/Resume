"""
阶段 3 验收脚本：切片 → 向量入库 → 检索 → 删除。

运行（在项目根目录下）：
    .venv\\Scripts\\python.exe scripts\\test_vector_store.py

⚠️ 脚本开始时会清空知识库（目前里面只有测试数据，不影响）。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import SUPPORTED_EXTENSIONS
from src.document_loader import DocumentParseError
from src.ingest import ingest_document
from src.vector_store import clear_all, delete_document, list_documents, search

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"


def step_ingest() -> None:
    print("\n[1/4] 清空知识库并入库示例文档")
    print("-" * 50)
    clear_all()

    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            result = ingest_document(path.read_bytes(), path.name)
        except DocumentParseError as exc:
            print(f"  ❌ {path.name}: {exc}")
            continue

        if result["status"] == "added":
            print(f"  ✅ {result['filename']}: {result['chunks']} 个片段，{result['chars']} 字符")
        else:
            print(f"  ⏭  {result['filename']}: 内容已存在，跳过")


def step_list(title: str) -> None:
    print(f"\n{title}")
    print("-" * 50)
    documents = list_documents()
    if not documents:
        print("  （知识库为空）")
        return
    for doc in documents:
        pages = f"，{doc['pages']} 页" if doc["pages"] else ""
        print(f"  📄 {doc['source']}（{doc['file_type']}{pages}，{doc['chunks']} 个片段）")


def step_search() -> None:
    print("\n[3/4] 相似度检索测试")
    print("-" * 50)
    queries = [
        "笔记本的电池续航是多久？",
        "笔记本进水了怎么办？",
        "客服电话是多少？",
    ]
    for query in queries:
        print(f"\n  ❓ {query}")
        results = search(query, k=3)
        for doc, distance in results:
            page = doc.metadata.get("page", 0)
            label = f"{doc.metadata.get('source')} 第{page}页" if page else doc.metadata.get("source")
            preview = doc.page_content[:80].replace("\n", " ")
            print(f"     [{label}] 距离={distance:.4f}")
            print(f"     {preview}...")


def step_delete() -> None:
    print("\n[4/4] 删除文档测试")
    print("-" * 50)
    target = next((d for d in list_documents() if d["source"] == "示例文本_gbk.txt"), None)
    if not target:
        print("  没有找到要删除的文档，跳过")
        return
    delete_document(target["doc_id"])
    print(f"  已删除：{target['source']}")
    print("  删除后再看文档列表：")
    for doc in list_documents():
        print(f"    📄 {doc['source']}")


def main() -> None:
    print("=" * 50)
    print("阶段 3 验收：切片 + 向量入库 + 检索")
    print("=" * 50)
    step_ingest()
    step_list("[2/4] 文档列表")
    step_search()
    step_delete()
    print("\n" + "=" * 50)
    print("完成。检索结果中距离越小，说明片段和问题越相关。")
    print("=" * 50)


if __name__ == "__main__":
    main()
