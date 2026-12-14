"""
RAG 问答自检脚本：单轮问答、拒答与多轮追问。

运行（在项目根目录下）：
    .venv\\Scripts\\python.exe scripts\\test_qa.py

测试内容：
1. 普通单轮问答（答案应来自文档，并带引用编号）
2. 超出知识库范围的问题（应拒绝回答，不能编造）
3. 多轮追问（"它的保修期是多久？"需要结合上一轮理解）
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import SUPPORTED_EXTENSIONS
from src.ingest import ingest_document
from src.qa_chain import make_history, stream_answer
from src.vector_store import list_documents

SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"


def ensure_documents() -> None:
    """如果知识库是空的，先把示例文档入库，保证脚本可以直接运行。"""
    if list_documents():
        print("知识库已有文档，直接开始测试。")
        return
    print("知识库为空，正在入库示例文档……")
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            result = ingest_document(path.read_bytes(), path.name)
            print(f"  {result['status']}: {result['filename']}")


def ask(question: str, history: list[dict] | None = None, title: str = "") -> dict:
    """问一个问题，流式打印答案，最后打印引用。"""
    print("\n" + "=" * 50)
    print(title or f"❓ {question}")
    print("-" * 50)

    try:
        sources, stream, _ = stream_answer(question, make_history(history or []))
        print("💬 回答（流式输出）：")
        parts: list[str] = []
        for piece in stream:
            print(piece, end="", flush=True)
            parts.append(piece)
        print()
        answer = "".join(parts)
    except Exception as exc:
        print(f"❌ 调用失败：{type(exc).__name__}: {exc}")
        return {}

    print("\n📚 引用片段：")
    for source in sources:
        preview = source["content"][:70].replace("\n", " ")
        hits = " + ".join(source.get("retrievers", [])) or "向量"
        print(f"  [{source['index']}] {source['location']}（融合得分 {source['score']}，命中 {hits}）")
        print(f"      {preview}...")

    return {"answer": answer, "sources": sources}


def main() -> None:
    print("=" * 50)
    print("RAG 问答")
    print("=" * 50)
    ensure_documents()

    # ---------- 1. 普通问答 ----------
    ask("星河智能笔记本 X1 的电池续航是多久？")

    # ---------- 2. 超出知识库范围 ----------
    ask("今天北京的天气怎么样？", title="❓ 今天北京的天气怎么样？（知识库外的知识）")

    # ---------- 3. 多轮追问 ----------
    history: list[dict] = []
    first = ask("星河智能笔记本 X1 的处理器是什么？", title="❓ 第一轮：X1 的处理器是什么？")
    if first:
        history.append({"role": "user", "content": "星河智能笔记本 X1 的处理器是什么？"})
        history.append({"role": "assistant", "content": first["answer"]})

    second = ask("它的保修期是多久？", history=history, title="❓ 第二轮（追问）：它的保修期是多久？")

    print("\n" + "=" * 50)
    print("测试结束。重点检查：")
    print("1. 答案是否来自文档而不是编造；")
    print("2. 引用编号是否能对应到上面的片段；")
    print("3. 第二轮追问是否理解了“它”指笔记本。")
    print("=" * 50)


if __name__ == "__main__":
    main()
