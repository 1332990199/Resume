"""
vector_store.py —— 向量库模块

职责：
- 创建 Embedding 模型对象（把文本变成向量）
- 连接持久化到磁盘的 Chroma 数据库
- 写入片段、相似度检索、按文档删除、清空知识库

Chroma 的数据存在 data/chroma/ 目录下，程序关掉后数据还在。
"""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

import config


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """创建向量模型对象。lru_cache 保证整个程序只创建一次，避免重复初始化。"""
    return OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        base_url=config.AGICTO_BASE_URL,
        api_key=config.AGICTO_API_KEY,
        check_embedding_ctx_length=False,  # 关闭 tiktoken 预编码，兼容只接受原始文本的 OpenAI 兼容接口
        chunk_size=config.EMBEDDING_BATCH_SIZE,
        request_timeout=60,
    )


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """连接（不存在则创建）Chroma 集合。"""
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        # 文本向量检索通常使用余弦相似度
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[Document], ids: list[str]) -> int:
    """把切片写入向量库。ids 与 chunks 一一对应，方便后续按 ID 管理。"""
    if not chunks:
        return 0
    get_vector_store().add_documents(chunks, ids=ids)
    _invalidate_bm25()
    return len(chunks)


def document_exists(doc_id: str) -> bool:
    """判断这个文档是否已经入库（用文件内容 MD5 判断）。"""
    result = get_vector_store().get(where={"doc_id": doc_id}, limit=1, include=[])
    return len(result["ids"]) > 0


def list_documents() -> list[dict]:
    """从向量库的 metadata 里汇总出"已入库文档"列表。"""
    result = get_vector_store().get(include=["metadatas"])
    summary: dict[str, dict] = {}

    for meta in result.get("metadatas") or []:
        doc_id = meta.get("doc_id")
        if not doc_id:
            continue
        item = summary.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "source": meta.get("source", "未知文件"),
                "file_type": meta.get("file_type", ""),
                "chunks": 0,
                "pages": set(),
            },
        )
        item["chunks"] += 1
        page = meta.get("page", 0)
        if page:
            item["pages"].add(page)

    documents = []
    for item in summary.values():
        item["pages"] = len(item["pages"])  # PDF 的页数；TXT/DOCX 为 0
        documents.append(item)

    return sorted(documents, key=lambda d: d["source"])


def delete_document(doc_id: str) -> None:
    """删除某个文档的全部片段。Chroma 支持按 metadata 条件删除。"""
    get_vector_store().delete(where={"doc_id": doc_id})
    _invalidate_bm25()


def clear_all() -> None:
    """清空知识库：删掉整个集合，下次访问时会自动重建。"""
    get_vector_store().delete_collection()
    get_vector_store.cache_clear()  # 让下次调用重新创建空集合
    _invalidate_bm25()


def _invalidate_bm25() -> None:
    """通知 BM25 模块重建索引。延迟导入避免循环依赖（bm25 模块要导入本模块）。"""
    from src.bm25_search import invalidate_bm25_index

    invalidate_bm25_index()


def search(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """
    相似度检索：返回 [(文档片段, 距离), ...]。
    距离越小越相似（余弦距离：0 最相似）。
    """
    return get_vector_store().similarity_search_with_score(query, k=k or config.TOP_K)
