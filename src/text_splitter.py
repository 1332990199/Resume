"""
text_splitter.py —— 文本切片模块

为什么要切片？
1. 大模型一次能处理的文字有限，不能把整本书塞进去；
2. 检索粒度越细，越容易精准找到与问题相关的段落。

参数怎么定？
- CHUNK_SIZE=500：每个片段约一段话，信息量够用又不会太杂；
- CHUNK_OVERLAP=80：相邻片段重叠一部分，避免一句话被切断后两边都不完整。
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

# 中文句子之间没有空格，所以把中文标点也加进分隔符，
# 让切分尽量落在句子边界上，而不是硬切在句子中间。
SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def split_documents(documents: list[Document]) -> list[Document]:
    """把解析出的 Document 切成更小的片段，metadata 会自动保留。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=SEPARATORS,
        length_function=len,  # 按字符数计算长度，对中文更直观
    )
    chunks = splitter.split_documents(documents)

    # 去掉纯空白片段，并清理首尾空白
    cleaned: list[Document] = []
    for chunk in chunks:
        text = chunk.page_content.strip()
        if text:
            chunk.page_content = text
            cleaned.append(chunk)
    return cleaned
