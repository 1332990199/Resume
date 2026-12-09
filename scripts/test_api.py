"""
阶段 1 验收脚本：检查配置是否生效、模型 API 是否能正常调用。

运行方式（在项目根目录下）：
    .venv\\Scripts\\python.exe scripts\\test_api.py

它会依次测试：
1. 对话模型（deepseek-v4-flash）能否正常回答；
2. 向量模型（text-embedding-v4）能否正常生成向量。
"""

import sys
from pathlib import Path

# 把项目根目录加入模块搜索路径，这样脚本在任何位置运行都能 import config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Windows 控制台默认编码可能不是 UTF-8，先切一下，避免中文乱码
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import config


def test_chat() -> bool:
    """测试对话模型。"""
    print(f"\n[1/2] 测试对话模型：{config.CHAT_MODEL}")
    print("-" * 50)
    try:
        llm = ChatOpenAI(
            model=config.CHAT_MODEL,
            base_url=config.AGICTO_BASE_URL,
            api_key=config.AGICTO_API_KEY,
            temperature=0,
            timeout=60,
        )
        reply = llm.invoke([HumanMessage(content="请用一句话介绍你自己。")])
        print("✅ 对话模型返回：", reply.content)
        return True
    except Exception as exc:
        print("❌ 对话模型调用失败：", type(exc).__name__)
        print("   详细信息：", exc)
        return False


def test_embedding() -> bool:
    """测试向量模型（单条 + 批量）。"""
    print(f"\n[2/2] 测试向量模型：{config.EMBEDDING_MODEL}")
    print("-" * 50)
    try:
        embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            base_url=config.AGICTO_BASE_URL,
            api_key=config.AGICTO_API_KEY,
            # 关键参数：关闭"先用 tiktoken 把文本转成 token 再发送"的行为。
            # 很多国内 OpenAI 兼容接口不认识 token 数组，必须直接发原始文本。
            check_embedding_ctx_length=False,
            chunk_size=config.EMBEDDING_BATCH_SIZE,
            request_timeout=60,
        )
        vector = embeddings.embed_query("今天天气不错，适合学习。")
        print(f"✅ 单条向量生成成功，维度 = {len(vector)}")

        # 批量接口后面入库会用到，一并验证
        vectors = embeddings.embed_documents(["第一段文本", "第二段文本"])
        print(f"✅ 批量向量生成成功，共 {len(vectors)} 条")
        return True
    except Exception as exc:
        print("❌ 向量模型调用失败：", type(exc).__name__)
        print("   详细信息：", exc)
        return False


def main() -> None:
    print("=" * 50)
    print("阶段 1 验收：配置与 API 连通性检查")
    print("=" * 50)
    print("接口地址：", config.AGICTO_BASE_URL)
    print("API Key ：", "已读取" if config.AGICTO_API_KEY else "未配置")

    config.check_config()

    ok_chat = test_chat()
    ok_emb = test_embedding()

    print("\n" + "=" * 50)
    if ok_chat and ok_emb:
        print("🎉 全部通过！可以进入阶段 2 了。")
    else:
        print("⚠️  有测试未通过，请把上面的报错信息发给我。")
    print("=" * 50)


if __name__ == "__main__":
    main()
