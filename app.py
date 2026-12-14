"""
app.py —— Streamlit 前端入口

启动方式（在项目根目录下）：
    .venv\\Scripts\\streamlit.exe run app.py
"""

import streamlit as st

import config
from src.document_loader import DocumentParseError
from src.ingest import ingest_document
from src.qa_chain import make_history, stream_answer
from src.vector_store import clear_all, delete_document, list_documents

# 页面基础设置（必须是第一个 Streamlit 命令）
st.set_page_config(page_title="智能知识库问答", page_icon="📚", layout="wide")


def add_flash(level: str, text: str) -> None:
    """记录一条提示，刷新页面后再显示（因为入库完成后要 st.rerun 才能刷新文档列表）。"""
    st.session_state.setdefault("flashes", []).append((level, text))


def render_flashes() -> None:
    for level, text in st.session_state.pop("flashes", []):
        getattr(st, level)(text)


RETRIEVER_LABELS = {"vector": "向量", "bm25": "BM25"}


def show_sources(sources: list[dict]) -> None:
    """在回答下方展示引用来源，默认折叠。"""
    if not sources:
        return
    with st.expander(f"📚 引用来源（{len(sources)} 段）"):
        for i, source in enumerate(sources):
            title = f"**[{source['index']}] {source['location']}**"
            # 兼容旧会话：改混合检索前存下的引用只有 distance，没有 score
            if "score" in source:
                title += f" · 融合得分 {source['score']}"
            elif "distance" in source:
                title += f" · 距离 {source['distance']}"
            if source.get("retrievers"):
                hits = " + ".join(
                    RETRIEVER_LABELS.get(name, name) for name in source["retrievers"]
                )
                title += f" · 命中 {hits}"
            st.markdown(title)
            content = source["content"]
            st.caption(content[:400] + ("……" if len(content) > 400 else ""))
            if i < len(sources) - 1:
                st.divider()


def render_sidebar(documents: list[dict]) -> None:
    with st.sidebar:
        st.title("📚 知识库管理")
        render_flashes()

        # ---------- 上传 ----------
        st.subheader("上传文档")
        uploaded_files = st.file_uploader(
            "支持 PDF / TXT / DOCX，可多选",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("开始入库", type="primary", width="stretch"):
            progress = st.progress(0.0, text="正在解析并写入向量库……")
            for i, file in enumerate(uploaded_files):
                try:
                    result = ingest_document(file.getvalue(), file.name)
                    if result["status"] == "added":
                        add_flash(
                            "success",
                            f"✅ {result['filename']}：{result['chunks']} 个片段",
                        )
                    else:
                        add_flash("info", f"⏭ {result['filename']}：内容已存在，跳过")
                except DocumentParseError as exc:
                    add_flash("error", f"❌ {file.name}：{exc}")
                except Exception as exc:
                    add_flash("error", f"❌ {file.name}：入库失败（{exc}）")
                progress.progress((i + 1) / len(uploaded_files))
            st.rerun()

        # ---------- 文档列表 ----------
        st.divider()
        st.subheader(f"已入库文档（{len(documents)}）")
        if not documents:
            st.caption("暂无文档")
        for doc in documents:
            info = f"{doc['file_type']} · {doc['chunks']} 段"
            if doc["pages"]:
                info += f" · {doc['pages']} 页"
            col1, col2 = st.columns([4, 1], vertical_alignment="center")
            with col1:
                st.markdown(f"**{doc['source']}**")
                st.caption(info)
            with col2:
                if st.button("删除", key=f"delete_{doc['doc_id']}"):
                    delete_document(doc["doc_id"])
                    add_flash("success", f"已删除：{doc['source']}")
                    st.rerun()

        # ---------- 清空知识库 ----------
        st.divider()
        with st.expander("⚠️ 危险操作"):
            confirmed = st.checkbox("我确认要清空全部文档", key="confirm_clear")
            if st.button("清空知识库", disabled=not confirmed, width="stretch"):
                clear_all()
                add_flash("success", "知识库已清空")
                st.rerun()

        # ---------- 对话管理 ----------
        st.divider()
        if st.button("清空对话记录", width="stretch"):
            st.session_state.messages = []
            st.rerun()
        st.caption(
            f"对话模型：{config.CHAT_MODEL}  \n向量模型：{config.EMBEDDING_MODEL}"
        )


def main() -> None:
    try:
        config.check_config()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    try:
        documents = list_documents()
    except Exception as exc:
        st.error(f"读取知识库失败：{exc}")
        documents = []

    render_sidebar(documents)

    # ==================== 主界面：聊天 ====================
    st.title("📚 基于 RAG 的智能知识库问答")
    st.caption("上传文档后，AI 会只根据你的文档内容回答问题，并标注引用来源。")

    if not documents:
        st.info("知识库还是空的，请在左侧上传 PDF / TXT / DOCX 文档并点击「开始入库」。")

    # 渲染历史对话
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            show_sources(message.get("sources") or [])

    question = st.chat_input("输入你的问题……")
    if not question:
        return

    # 历史对话要在加入本轮问题之前准备好
    history = make_history(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    sources: list[dict] = []
    answer = ""
    with st.chat_message("assistant"):
        try:
            with st.spinner("正在检索知识库……"):
                sources, stream, _ = stream_answer(question, history)
            answer = st.write_stream(stream)
            show_sources(sources)
        except Exception as exc:
            st.error(f"回答失败：{type(exc).__name__}: {exc}")

    if answer:
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


if __name__ == "__main__":
    main()
