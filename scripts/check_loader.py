"""
文档解析自检脚本：检查 PDF / TXT / DOCX 的解析效果。

用法（在项目根目录下）：
    .venv\\Scripts\\python.exe scripts\\test_loader.py data\\samples\\示例.pdf
    .venv\\Scripts\\python.exe scripts\\test_loader.py data\\samples

不传参数时，默认解析 data\\samples 目录。
"""

import sys
from pathlib import Path

# 让脚本能 import 到项目根目录下的模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import SUPPORTED_EXTENSIONS
from src.document_loader import DocumentParseError, load_document


def collect_files(target: Path) -> list[Path]:
    """输入文件或目录，返回待解析的文件列表。"""
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    raise FileNotFoundError(f"路径不存在：{target}")


def show_file(path: Path) -> bool:
    """解析并打印一个文件的结果。返回是否成功。"""
    print(f"\n📄 {path.name}")
    print("-" * 50)
    try:
        documents = load_document(path.read_bytes(), path.name)
    except DocumentParseError as exc:
        print(f"❌ {exc}")
        return False
    except Exception as exc:
        print(f"❌ 意外错误：{type(exc).__name__}: {exc}")
        return False

    total_chars = sum(len(d.page_content) for d in documents)
    print(f"✅ 解析成功：{len(documents)} 个片段，共 {total_chars} 个字符")

    # 打印每个片段（PDF 是每页一个）的元数据和开头内容
    for doc in documents[:3]:
        page = doc.metadata.get("page", 0)
        label = f"第 {page} 页" if page else "全文"
        encoding = doc.metadata.get("encoding")
        extra = f"，编码 {encoding}" if encoding else ""
        preview = doc.page_content[:200].replace("\n", " ")
        print(f"\n   [{label}] {len(doc.page_content)} 字符{extra}")
        print(f"   预览：{preview}{'...' if len(doc.page_content) > 200 else ''}")

    if len(documents) > 3:
        print(f"\n   ……其余 {len(documents) - 3} 个片段省略")
    return True


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "data" / "samples"
    print("=" * 50)
    print("文档解析测试")
    print("=" * 50)

    try:
        files = collect_files(target)
    except FileNotFoundError as exc:
        print(f"❌ {exc}")
        return

    if not files:
        print(f"目录 {target} 里没有可解析的文件（支持 PDF / TXT / DOCX）")
        return

    results = [show_file(path) for path in files]

    print("\n" + "=" * 50)
    print(f"完成：{sum(results)} 成功 / {len(results) - sum(results)} 失败")
    print("=" * 50)


if __name__ == "__main__":
    main()
