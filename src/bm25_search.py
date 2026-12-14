"""
bm25_search.py —— BM25 关键词检索模块

为什么要加 BM25？
向量检索擅长"意思相近"，但遇到型号、电话号码、专有名词这类精确词，
反而不如关键词匹配可靠。BM25 就是按"词出现了几次、这个词有多稀有"打分。

流程：
    Chroma 里的所有片段
      → 中文分词（jieba）
      → 建立 BM25 索引（缓存在内存里）
      → 查询时给每个片段打分，取前 k 个

索引什么时候重建？
文档增删后旧索引就不准了，所以 vector_store 在写库/删除/清空时会调用
invalidate_bm25_index() 把缓存清掉，下次查询自动重建。
"""

import logging
import re
from functools import lru_cache

import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Plus

import config
from src.vector_store import get_vector_store

# jieba 首次运行会打印很多日志，调成只显示警告
jieba.setLogLevel(logging.WARNING)

# 只保留中文、英文、数字。标点和空白对 BM25 没有意义，先去掉
TOKEN_PATTERN = re.compile(r"[一-鿿A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """
    把一句话切成 BM25 能用的词列表。

    中文没有空格，直接用 split 分不开，所以用 jieba 分词；
    英文和数字保持原样，并统一转小写（让 "X1" 和 "x1" 算同一个词）。
    """
    text = text.lower()
    tokens: list[str] = []
    for piece in TOKEN_PATTERN.findall(text):
        if re.fullmatch(r"[一-鿿]+", piece):
            # 纯中文片段继续细分：星河智能 → ["星河", "智能"]
            tokens.extend(t for t in jieba.lcut(piece) if t.strip())
        else:
            # 英文/数字原样保留：400-800-1234 在正则里会被拆成 400 800 1234，
            # 没关系，BM25 依然能匹配上这几个数字
            tokens.append(piece)
    return tokens


# 内存缓存：索引 + 片段列表。None 表示还没建或已失效
# 用 BM25Plus 而不是常见的 BM25Okapi：Okapi 的权重公式在语料很少时
# 容易把分数算成 0，Plus 版加了平滑项，小知识库也能正常排序。
_index: BM25Plus | None = None
_documents: list[Document] = []


def invalidate_bm25_index() -> None:
    """清掉缓存。文档增删后必须调用，否则 BM25 会继续用旧数据。"""
    global _index, _documents
    _index = None
    _documents = []


def _load_corpus() -> tuple[list[Document], list[list[str]]]:
    """从 Chroma 读出全部片段，并转成 (文档列表, 分词后的词列表)。"""
    data = get_vector_store().get(include=["documents", "metadatas"])
    documents: list[Document] = []
    corpus: list[list[str]] = []

    for chunk_id, text, meta in zip(
        data.get("ids") or [],
        data.get("documents") or [],
        data.get("metadatas") or [],
    ):
        if not text:
            continue
        metadata = dict(meta or {})
        metadata["chunk_id"] = chunk_id  # 留着给后面的混合检索去重
        documents.append(Document(page_content=text, metadata=metadata))
        corpus.append(tokenize(text))

    return documents, corpus


def _ensure_index() -> None:
    """索引不存在（首次查询或刚失效）时重建。"""
    global _index, _documents
    if _index is not None:
        return

    documents, corpus = _load_corpus()
    if not documents or not any(corpus):
        _index = None
        _documents = []
        return

    _index = BM25Plus(corpus)
    _documents = documents


def bm25_search(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """
    BM25 检索：返回 [(文档片段, 得分), ...]，得分越高越相关。

    排序只看相对高低，不设绝对阈值：BM25Plus 会给所有片段一个基础分，
    所以前 k 条即使分低也可能只是勉强沾边，最终由混合检索阶段再筛。
    """
    _ensure_index()
    if _index is None:
        return []

    tokens = tokenize(query)
    if not tokens:
        return []

    scores = _index.get_scores(tokens)
    top_k = k or config.TOP_K

    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(_documents[i], float(scores[i])) for i in ranked if scores[i] > 0]
