"""LLM 工厂函数。

根据供应商和模型名称创建 ChatOpenAI 实例。
所有模型统一通过 OpenAI 兼容 API 调用。
"""

from langchain_openai import ChatOpenAI

import config


def get_llm(provider: str, model_name: str) -> ChatOpenAI:
    """创建 LLM 实例。

    Args:
        provider: 供应商名称（如 "MiMo"、"DeepSeek"）。
        model_name: 模型名称（如 "mimo-v2.5"）。

    Returns:
        配置好的 ChatOpenAI 实例。

    Raises:
        KeyError: 供应商或模型名不存在于注册表中。
    """
    cfg = config.MODELS[provider][model_name]
    return ChatOpenAI(
        model=cfg["model"],
        openai_api_key=cfg["api_key"],
        openai_api_base=cfg["api_url"],
        max_tokens=8192,
    )
