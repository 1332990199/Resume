"""
ingest.py —— 文档入库流程

把"解析 → 切片 → 写入向量库"串成一个函数，
app.py 和测试脚本都只需要调用 ingest_document()。
"""

import hashlib
from pathlib import Path

from src.document_loader import load_document
from src.text_splitter import split_documents
from src.vector_store import add_chunks, document_exists


def compute_doc_id(data: bytes) -> str:
    """用文件内容的 MD5 作为文档唯一 ID：相同内容重复上传时可以直接识别。"""
    return hashlib.md5(data).hexdigest()


def ingest_document(data: bytes, filename: str) -> dict:
    """
    解析并入库一个文档。

    返回示例：
        {"status": "added", "doc_id": "...", "filename": "手册.pdf", "chunks": 12, "chars": 5800}
        {"status": "exists", ...}  # 内容相同的文件之前已经入库，本次跳过
    """
    filename = Path(filename).name  # 只保留文件名，去掉可能存在的路径
    doc_id = compute_doc_id(data)

    if document_exists(doc_id):
        return {
            "status": "exists",
            "doc_id": doc_id,
            "filename": filename,
            "chunks": 0,
            "chars": 0,
        }

    # 1) 解析：PDF/TXT/DOCX → Document 列表
    documents = load_document(data, filename)

    # 2) 切片：每个片段都继承原文档的 metadata（来源、页码）
    chunks = split_documents(documents)

    # 3) 补充 metadata：文档 ID 和片段序号
    for index, chunk in enumerate(chunks):
        chunk.metadata["doc_id"] = doc_id
        chunk.metadata["chunk_index"] = index

    # 4) 写入向量库。ID 用"{doc_id}_{序号}"，同一文档的片段成组管理
    ids = [f"{doc_id}_{index}" for index in range(len(chunks))]
    add_chunks(chunks, ids)

    return {
        "status": "added",
        "doc_id": doc_id,
        "filename": filename,
        "chunks": len(chunks),
        "chars": sum(len(chunk.page_content) for chunk in chunks),
    }
