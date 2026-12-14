"""
qa_chain.py —— RAG 问答链（项目核心）

流程：
    用户问题
      → 混合检索：向量语义检索 + BM25 关键词检索，RRF 融合
      → 拼提示词：把片段作为"参考资料"放进提示词
      → 大模型：只能依据参考资料回答，并标注引用编号
      → 返回：答案 + 引用来源列表

为什么不能直接问大模型？
大模型没见过你的文档，直接问只会编造。RAG 的思路是：
先把相关资料"喂"给模型，让它基于资料回答，这样答案才可信、可追溯。
"""

from collections.abc import Iterator
from functools import lru_cache

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

import config
from src.hybrid_search import hybrid_search

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。你只能依据用户消息中提供的"参考资料"回答问题，并遵守以下规则：
1. 如果参考资料不足以回答问题，请直接说"根据现有文档，我无法回答这个问题"，绝不能编造，也不要使用资料以外的知识。
2. 回答简洁、准确，使用中文。
3. 引用参考资料时，在相应句子末尾标注编号，例如 [1]、[2]，编号必须与参考资料一致。
4. 结合历史对话理解用户的追问。"""


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """创建对话模型对象（整个程序只创建一次）。"""
    return ChatOpenAI(
        model=config.CHAT_MODEL,
        base_url=config.AGICTO_BASE_URL,
        api_key=config.AGICTO_API_KEY,
        temperature=config.LLM_TEMPERATURE,
        timeout=120,
    )


# 提示词模板：系统规则 + 历史对话 + 本轮参考资料和问题
PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "参考资料：\n{context}\n\n问题：{question}"),
    ]
)

# LCEL 写法：提示词 → 大模型 → 取纯文本。| 表示把上一步的输出传给下一步
CHAIN = PROMPT | get_llm() | StrOutputParser()


def build_search_query(question: str, history: list[BaseMessage]) -> str:
    """
    构造检索用的查询词。

    追问经常省略主语，比如上一句问"X1 的处理器是什么"，下一句问"它保修多久？"。
    只用"它保修多久"去检索，效果很差。把上一个问题拼进来，能显著改善检索命中。
    注意：这只影响"检索"，真正发给大模型的问题仍然是原始问题。
    """
    for message in reversed(history):
        if isinstance(message, HumanMessage):
            return f"{message.content}\n{question}"
    return question


def format_context(docs_with_scores) -> tuple[str, list[dict]]:
    """把检索结果整理成：(给大模型看的资料文本, 给界面显示的引用列表)。"""
    blocks: list[str] = []
    sources: list[dict] = []

    for index, (doc, score) in enumerate(docs_with_scores, start=1):
        meta = doc.metadata
        page = meta.get("page", 0)
        filename = meta.get("source", "未知文件")
        location = f"{filename} 第{page}页" if page else filename

        blocks.append(f"[{index}] 来源：{location}\n{doc.page_content}")
        sources.append(
            {
                "index": index,
                "source": filename,
                "page": page,
                "location": location,
                "content": doc.page_content,
                "score": round(score, 4),
                "retrievers": meta.get("retrievers", []),
            }
        )

    return "\n\n".join(blocks), sources


def stream_answer(
    question: str, history: list[BaseMessage] | None = None
) -> tuple[list[dict], Iterator[str], str]:
    """
    流式回答：先检索，再返回 (引用列表, 文本流, 实际检索词)。

    文本流是一个生成器：每迭代一次就产出一小段文字，
    界面可以边接收边显示，不用等整段答案生成完。

    参数：
        question: 用户本轮的问题
        history : 之前的多轮对话（HumanMessage / AIMessage 列表），可为空
    """
    history = history or []

    # 1) 检索相关片段（这一步必须先完成，才能开始生成）
    search_query = build_search_query(question, history)
    docs_with_scores = hybrid_search(search_query, k=config.TOP_K)

    if not docs_with_scores:
        return [], iter(["知识库中还没有相关文档，请先上传文档。"]), search_query

    # 2) 整理参考资料
    context, sources = format_context(docs_with_scores)

    # 3) 流式生成：每次产出一小段文字，而不是等全部生成完
    stream = CHAIN.stream(
        {"context": context, "history": history, "question": question}
    )

    return sources, stream, search_query


def answer_question(question: str, history: list[BaseMessage] | None = None) -> dict:
    """
    一次性拿到完整答案（脚本测试、不需要流式时使用）。

    返回：
        {"answer": 答案文本, "sources": [引用信息, ...], "search_query": 实际检索词}
    """
    sources, stream, search_query = stream_answer(question, history)
    return {
        "answer": "".join(stream),
        "sources": sources,
        "search_query": search_query,
    }


def make_history(history: list[dict]) -> list[BaseMessage]:
    """把 Streamlit 里保存的 [{"role": "user"/"assistant", "content": ...}] 转成 LangChain 消息。"""
    messages: list[BaseMessage] = []
    for item in history:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["content"]))
        else:
            messages.append(AIMessage(content=item["content"]))
    return messages
