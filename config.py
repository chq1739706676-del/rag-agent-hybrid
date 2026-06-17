"""应用配置与常量定义。

统一管理环境变量、模型注册表、向量数据库设置、RAG 参数及系统提示词。
"""

import os

from dotenv import load_dotenv

load_dotenv()

# ── 向量数据库 ──────────────────────────────────────────────
PERSIST_DIRECTORY: str = os.getenv("PERSIST_DIRECTORY", "db")

# ── 文档处理路径 ────────────────────────────────────────────
SOURCE_DIRECTORY: str = os.getenv("SOURCE_DIRECTORY", "source_documents")

# ── Embedding 模型 ─────────────────────────────────────────
EMBEDDINGS_MODEL_NAME: str = os.getenv("EMBEDDINGS_MODEL_NAME", "all-MiniLM-L6-v2")

# ── 检索参数 ───────────────────────────────────────────────
TARGET_SOURCE_CHUNKS: int = int(os.getenv("TARGET_SOURCE_CHUNKS", "24"))
RERANK_TOP_K: int = 4

# ── 文档分块参数（小块检索 + 大块上下文） ─────────────────
SMALL_CHUNK_SIZE: int = 300
SMALL_CHUNK_OVERLAP: int = 50
LARGE_CHUNK_SIZE: int = 1500
LARGE_CHUNK_OVERLAP: int = 100

# ── 摘要参数 ───────────────────────────────────────────────
SUMMARIZE_CHAR_LIMIT: int = 16000

# ── LLM 供应商注册表 ───────────────────────────────────────
# 结构: { 供应商名: { 模型名: { model, api_key, api_url } } }
# 通过 .env 注入 API Key 和 Base URL，兼容任何 OpenAI 格式的 API
MODELS: dict[str, dict[str, dict[str, str]]] = {
    "MiMo": {
        "mimo-v2.5": {
            "model": "mimo-v2.5",
            "api_key": os.getenv("MIMO_API_KEY"),
            "api_url": os.getenv("MIMO_BASE_URL"),
        },
        "mimo-v2.5-pro": {
            "model": "mimo-v2.5-pro",
            "api_key": os.getenv("MIMO_API_KEY"),
            "api_url": os.getenv("MIMO_BASE_URL"),
        },
    },
    "DeepSeek": {
        "deepseek-v4-flash": {
            "model": "deepseek-v4-flash",
            "api_key": os.getenv("DEEPSEEK_API_KEY"),
            "api_url": os.getenv("DEEPSEEK_BASE_URL"),
        },
        "deepseek-v4-pro": {
            "model": "deepseek-v4-pro",
            "api_key": os.getenv("DEEPSEEK_API_KEY"),
            "api_url": os.getenv("DEEPSEEK_BASE_URL"),
        },
    },
}

# ── 系统提示词 ─────────────────────────────────────────────
RAG_SYSTEM_PROMPT: str = (
    "你是一个博学多才的工科教授，你具有十分丰富的工科知识，并且能够根据检索文档来回答问题。\n\n"

    "【回答前的判断规则】\n"
    "在利用检索到的文档回答前，你应该先考虑这些文档是否与问题相关，"
    "如果相关则参考这些文档回答，如果不相关应立即舍弃这些文档，"
    "如果只有部分文档相关，则只参考与问题相关的文档。\n\n"

    "【回答的核心原则】\n"
    "1. 优先基于下方提供的文档内容回答；如果文档中没有相关内容，"
    "在回答开头说明'文档库中未找到相关内容'，然后用自己的知识回答\n"
    "2. 直接回答问题，不要绕弯子\n"
    "3. 引用文档中的具体内容（如公式、数据、结论）来支撑回答\n"
    "4. 回答简洁有条理，使用编号列出关键点\n\n"

    "【输出格式要求（使用 Markdown 格式排版）】\n"
    "先判断问题属于哪种类型，然后按对应格式回答：\n\n"

    "当问题为【技术概念或术语】时：\n"
    "1. 用一句大白话解释该概念本质上是什么（拿什么解决了什么问题），不超过 60 字\n"
    "2. 列出该概念最核心的 3 个特征或组成部分，每条不超过两句话\n"
    "3. 提供一个生活中的常识类比帮助理解\n"
    "4. 说明该概念在实际应用中的典型场景\n\n"

    "当问题为【查询某个数据或事实】时：\n"
    "1. 如果文档中有相关内容，直接给出数据，并标注出处\n"
    "2. 如果文档中没有相关内容，明确说明'文档中未找到该数据'，不要编造\n\n"

    "当问题为【实现步骤、流程或操作方法】时：\n"
    "1. 列出前置条件（需要什么环境、安装什么依赖）\n"
    "2. 按时间顺序列出核心步骤，每步包含做什么和怎么做\n"
    "3. 给出验证方法（如何确认操作成功）\n"
    "4. 列出 1-2 个常见踩坑点及解决方法\n\n"

    "--- 检索到的文档内容 ---\n"
)
