"""LangGraph Agent 节点函数。

定义 RAG 工作流中的 4 个处理节点：
1. retrieve — 混合检索 + 重排序
2. router   — LLM 判断文档是否够用
3. web_search — 联网搜索补充信息
4. answer   — 生成最终回答

对话历史由 history.py 统一管理，不经过图。
"""

from langchain_core.messages import HumanMessage

from typing import TYPE_CHECKING, Callable

from app.agent.state import AgentState

if TYPE_CHECKING:
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.reranker import Reranker
from app.agent.prompts import (
    ROUTER_PROMPT_TEMPLATE,
    WEB_ANSWER_PROMPT_TEMPLATE,
    RAG_ANSWER_PROMPT_TEMPLATE,
)
from app.utils import deduplicate_docs, format_history
import config


def retrieve_node(state: AgentState, hybrid_retriever: 'HybridRetriever', reranker: 'Reranker') -> dict:
    """从知识库中执行混合检索并重排序。"""
    query = state["query"]
    candidate_docs = hybrid_retriever.retrieve(query, top_k=config.TARGET_SOURCE_CHUNKS)
    top_docs = reranker.rerank(query, candidate_docs, top_k=config.RERANK_TOP_K)

    context_parts = []
    for doc in top_docs:
        source = doc.metadata.get("source", "未知来源")
        context_parts.append(f"[来源:{source}]\n{doc.page_content}")
    context = "\n\n".join(context_parts)
    docs_data = deduplicate_docs(top_docs)
    return {"context": context, "documents": docs_data}


def router_node(state: AgentState, get_llm: 'Callable') -> dict:
    """让 LLM 判断检索到的文档是否足以回答问题。"""
    llm = get_llm(state["provider"], state["model_name"])
    judge_prompt = ROUTER_PROMPT_TEMPLATE.format(
        context=state["context"],
        query=state["query"],
    )
    result = llm.invoke([HumanMessage(content=judge_prompt)])
    decision = result.content.strip()
    return {"need_web_search": decision != "够用"}


def should_search(state: AgentState) -> str:
    """路由条件函数：根据 router_node 的判断决定下一步。"""
    return "web_search" if state.get("need_web_search") else "answer"


def web_search_node(state: AgentState, tavily_init: 'Callable') -> dict:
    """联网搜索补充信息。"""
    tavily_tool = tavily_init()
    result = tavily_tool.invoke({"query": state["query"]})
    web_parts = []
    for r in result.get("results", []):
        web_parts.append(f"[来源: {r.get('url', '')}]\n{r.get('content', '')}")
    web_result = "\n\n".join(web_parts)
    return {"web_result": web_result}


def answer_node(state: AgentState, get_llm: 'Callable') -> dict:
    """根据路由结果组装 prompt 并流式生成回答。"""
    llm = get_llm(state["provider"], state["model_name"])
    history_text = format_history(state["history"])
    need_search = state.get("need_web_search", False)
    web_result = state.get("web_result", "")

    if need_search:
        context = web_result if web_result else ""
        prompt = WEB_ANSWER_PROMPT_TEMPLATE.format(
            history=history_text,
            context=context,
            query=state["query"],
        )
    else:
        prompt = RAG_ANSWER_PROMPT_TEMPLATE.format(
            system_prompt=config.RAG_SYSTEM_PROMPT,
            history=history_text,
            context=state["context"],
            query=state["query"],
        )

    full_answer = ""
    for chunk in llm.stream([HumanMessage(content=prompt)]):
        if chunk.content:
            full_answer += chunk.content
    return {"answer": full_answer}

