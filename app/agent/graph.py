"""LangGraph Agent 图编排。

将各节点函数组装为完整的 RAG 工作流图：
retrieve → router → (web_search | answer) → END

对话历史由 history.py 统一管理，不经过图。
"""

from functools import partial

from langgraph.graph import StateGraph, END

from app.agent.state import AgentState
from app.agent.nodes import (
    retrieve_node,
    router_node,
    should_search,
    web_search_node,
    answer_node,
)


def build_graph(hybrid_retriever, reranker, get_llm, tavily_init):
    """编排 LangGraph 工作流图。

    Args:
        hybrid_retriever: 混合检索器实例。
        reranker: 重排序器实例。
        get_llm: LLM 工厂函数。
        tavily_init: Tavily 搜索工具工厂函数。

    Returns:
        编译后的 LangGraph 可执行图。
    """
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", partial(retrieve_node, hybrid_retriever=hybrid_retriever, reranker=reranker))
    graph.add_node("router", partial(router_node, get_llm=get_llm))
    graph.add_node("web_search", partial(web_search_node, tavily_init=tavily_init))
    graph.add_node("answer", partial(answer_node, get_llm=get_llm))

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "router")
    graph.add_conditional_edges(
        "router", should_search,
        {"web_search": "web_search", "answer": "answer"},
    )
    graph.add_edge("web_search", "answer")
    graph.add_edge("answer", END)

    return graph.compile()
