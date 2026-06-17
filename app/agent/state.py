"""LangGraph Agent 状态定义。"""

from typing import TypedDict


class AgentState(TypedDict):
    """RAG Agent 图中流转的全局状态。"""

    query: str
    thread_id: str
    history: list | None
    context: str
    web_result: str
    provider: str
    model_name: str
    answer: str
    need_web_search: bool
    documents: list
