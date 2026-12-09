"""
document_loader.py —— 文档解析模块

职责：把用户上传的 PDF / TXT / DOCX 文件，解析成 LangChain 的 Document 列表。
每个 Document 包含：
    page_content : 一段文本
    metadata     : 来源信息（文件名、页码、文件类型）

metadata 后面会跟着文本片段一起存进向量库，
回答问题时就能显示"这段内容来自哪个文件的第几页"。
"""

import io
from pathlib import Path

import pymupdf  # PDF 解析（PyMuPDF 2.x 的新导入方式，旧的 fitz 已弃用）
from docx import Document as DocxDocument  # DOCX 解析
from langchain_core.documents import Document

from config import SUPPORTED_EXTENSIONS


class DocumentParseError(Exception):
    """文档解析失败时抛出，message 直接展示给用户看。"""


# TXT 文件可能是各种编码，按常见程度依次尝试。
# gb18030 是 GBK 的超集，Windows 中文系统的记事本常用它。
TXT_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5")


def load_document(data: bytes, filename: str) -> list[Document]:
    """解析入口：根据文件扩展名，分发到对应的解析函数。"""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentParseError(
            f"不支持的文件格式：{suffix or '无扩展名'}，目前只支持 PDF / TXT / DOCX"
        )

    try:
        if suffix == ".pdf":
            return _load_pdf(data, filename)
        if suffix == ".txt":
            return _load_txt(data, filename)
        return _load_docx(data, filename)
    except DocumentParseError:
        raise  # 已经是我们写好的友好提示，直接往上抛
    except Exception as exc:
        # 其他意外错误统一包装，避免页面上出现一大段英文堆栈
        raise DocumentParseError(f"解析文件「{filename}」失败：{exc}") from exc


def _load_pdf(data: bytes, filename: str) -> list[Document]:
    """按页解析 PDF，每一页生成一个 Document，便于后续引用时标注页码。"""
    documents: list[Document] = []

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise DocumentParseError(f"「{filename}」是加密 PDF，请先取消密码保护")

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue  # 空白页跳过
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "file_type": "pdf",
                        "page": page_number,
                    },
                )
            )

    if not documents:
        raise DocumentParseError(
            f"「{filename}」没有提取到文字。如果它是扫描版 PDF（整页是图片），需要 OCR 才能识别"
        )
    return documents


def _load_txt(data: bytes, filename: str) -> list[Document]:
    """解析纯文本，自动识别编码。"""
    if not data.strip():
        raise DocumentParseError(f"「{filename}」是空文件")

    text, encoding = _decode_bytes(data)
    # 统一换行符，避免 Windows(\r\n) 和 Linux(\n) 混用导致切片混乱
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise DocumentParseError(f"「{filename}」没有可读的文字内容")

    return [
        Document(
            page_content=text,
            metadata={
                "source": filename,
                "file_type": "txt",
                "page": 0,  # TXT 没有页码，0 表示"全文"
                "encoding": encoding,
            },
        )
    ]


def _decode_bytes(data: bytes) -> tuple[str, str]:
    """依次尝试各种编码，返回 (解码后的文本, 实际使用的编码)。"""
    for encoding in TXT_ENCODINGS:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    # 所有编码都失败时兜底：忽略坏字符，至少让用户看到大部分内容
    return data.decode("utf-8", errors="replace"), "utf-8(部分乱码)"


def _load_docx(data: bytes, filename: str) -> list[Document]:
    """解析 Word 文档：提取全部段落，再提取表格内容。"""
    with io.BytesIO(data) as buffer:
        doc = DocxDocument(buffer)

    parts: list[str] = []

    # 1) 正文段落
    for paragraph in doc.paragraphs:
        line = paragraph.text.strip()
        if line:
            parts.append(line)

    # 2) 表格：每一行拼成 "单元格1 | 单元格2 | ..."
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    text = "\n".join(parts)
    if not text.strip():
        raise DocumentParseError(f"「{filename}」没有可读的文字内容")

    return [
        Document(
            page_content=text,
            metadata={
                "source": filename,
                "file_type": "docx",
                "page": 0,  # DOCX 没有可靠的页码概念
            },
        )
    ]
