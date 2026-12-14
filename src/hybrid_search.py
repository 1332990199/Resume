"""
hybrid_search.py —— 混合检索：向量 + BM25 融合

两路检索各有短板：
- 向量检索懂"意思"，但型号、电话、专有名词容易漏；
- BM25 擅长精确词，但同义词、换一种说法就匹配不上。

所以先各取一批候选，再用 RRF（Reciprocal Rank Fusion）合并：
    某个片段在一路里排第 1，得 1/(60+1) 分；
    在另一路里排第 3，再得 1/(60+3) 分；两路得分相加。
最后按总分取前 TOP_K 条。

RRF 只看"排名"不看原始分数，所以不用操心余弦距离和 BM25 得分量纲不同。
"""

from langchain_core.documents import Document

import config
from src.bm25_search import bm25_search
from src.vector_store import search as vector_search


def _doc_key(doc: Document) -> str | tuple:
    """
    给片段一个唯一标识，用于两路结果去重。

    Chroma 里的片段 ID 是 "{doc_id}_{chunk_index}"，但向量检索返回的结果
    不带 ID，只能从 metadata 里拼回来。
    """
    meta = doc.metadata
    if meta.get("chunk_id"):
        return meta["chunk_id"]
    doc_id, chunk_index = meta.get("doc_id"), meta.get("chunk_index")
    if doc_id is not None and chunk_index is not None:
        return f"{doc_id}_{chunk_index}"
    # 兜底：正常入库的片段不会走到这里
    return (meta.get("source", ""), meta.get("page", 0), doc.page_content[:80])


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[tuple[Document, float]]]],
    k: int | None = None,
    rrf_k: int | None = None,
) -> list[tuple[Document, float]]:
    """
    RRF 融合：ranked_lists 是 [("vector", 结果列表), ("bm25", 结果列表)]。

    返回 [(文档片段, 融合得分), ...]，得分越高越相关。
    每个片段的 metadata 会补上：
        retrievers —— 被哪几路检索命中（用于界面展示）
        rrf_score  —— 融合得分（方便调试）
    """
    smooth = rrf_k or config.RRF_K
    scores: dict = {}
    docs: dict = {}
    hits: dict[str, set[str]] = {}

    for name, results in ranked_lists:
        for rank, (doc, _raw_score) in enumerate(results, start=1):
            key = _doc_key(doc)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (smooth + rank)
            hits.setdefault(key, set()).add(name)

    order = sorted(scores, key=scores.get, reverse=True)[: k or config.TOP_K]

    fused: list[tuple[Document, float]] = []
    for key in order:
        doc = docs[key]
        doc.metadata["retrievers"] = sorted(hits[key])
        doc.metadata["rrf_score"] = round(scores[key], 4)
        fused.append((doc, scores[key]))
    return fused


def hybrid_search(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """
    混合检索入口。关闭 HYBRID_SEARCH 时退化成纯向量检索。
    """
    final_k = k or config.TOP_K

    if not config.HYBRID_SEARCH:
        return vector_search(query, k=final_k)

    candidate_k = max(config.HYBRID_CANDIDATE_K, final_k)
    return reciprocal_rank_fusion(
        [
            ("vector", vector_search(query, k=candidate_k)),
            ("bm25", bm25_search(query, k=candidate_k)),
        ],
        k=final_k,
    )
