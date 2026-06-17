"""Chat endpoints.

Three chat modes:
- /ask         -- RAG retrieval + streaming answer (via LangGraph Agent)
- /chat        -- plain chat (no retrieval, sync)
- /chat_stream -- plain chat streaming (optional web search)

All modes share the same history store (history.py).
"""

import json
import time
import traceback

from fastapi import APIRouter, Request, HTTPException, Depends
from fastapi.responses import StreamingResponse

from langchain_core.messages import HumanMessage

from app.models import ChatRequest
from app.deps import get_graph_builder
from app.services.llm import get_llm
from app.services.history import load_history, save_to_history
from app.utils import format_history
from Tools.Search import tavily_init

router = APIRouter(tags=["chat"])


@router.post("/ask")
async def ask_question(request: Request, build_graph=Depends(get_graph_builder)):
    """RAG retrieval + streaming answer via LangGraph Agent."""
    try:
        data = await request.json()
        query = data.get("query")
        thread_id = data.get("thread_id", "default")
        provider = data.get("provider")
        model_name = data.get("model")
        if not query:
            raise HTTPException(status_code=400, detail="Missing query")
        if not provider or not model_name:
            raise HTTPException(status_code=400, detail="Missing provider or model")

        return StreamingResponse(
            _rag_query_stream(build_graph, query, provider, model_name, thread_id),
            media_type="text/event-stream",
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ASK ERROR] {type(e).__name__}: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Request failed")


async def _rag_query_stream(build_graph, query: str, provider: str, model_name: str, thread_id: str):
    """Stream RAG answer: load history from shared store, run graph, save back."""
    try:
        graph = build_graph()
    except Exception as e:
        yield f"data:[ERROR] Graph initialization failed: {e}\n\n"
        yield "data:[DONE]\n\n"
        return

    full_answer = ""
    used_web_search = False
    web_result = ""
    docs = []
    current_node = None

    # Load history from the shared store (same as /chat_stream)
    history = load_history(thread_id)

    init_state = {
        "query": query, "thread_id": thread_id, "history": history,
        "context": "", "web_result": "", "provider": provider,
        "model_name": model_name, "answer": "", "need_web_search": False,
        "documents": [],
    }

    try:
        async for event in graph.astream_events(init_state, version="v2"):
            if event["event"] == "on_chain_start" and "name" in event:
                current_node = event["name"]
            if event["event"] == "on_chain_end" and "name" in event:
                if event["name"] == "router":
                    used_web_search = event["data"].get("output", {}).get("need_web_search", False)
                if event["name"] == "retrieve":
                    docs = event["data"].get("output", {}).get("documents", [])
                if event["name"] == "web_search":
                    web_result = event["data"].get("output", {}).get("web_result", "")
                if event["name"] == current_node:
                    current_node = None

            if event["event"] == "on_chat_model_stream" and current_node == "answer":
                chunk = event["data"]["chunk"]
                if chunk.content:
                    full_answer += chunk.content
                    yield f"data:{chunk.content}\n\n"
    except Exception as e:
        print(f"[RAG STREAM ERROR] {type(e).__name__}: {e}")
        yield f"data:[ERROR] {e}\n\n"
        yield "data:[DONE]\n\n"
        return

    # Save history to the shared store
    save_to_history(thread_id, query, full_answer)

    if used_web_search:
        sources = [{"source": "web search", "content": web_result}] if web_result else []
    else:
        sources = docs

    yield f"data:[SOURCES]{json.dumps(sources, ensure_ascii=False)}\n\n"
    yield "data:[DONE]\n\n"


@router.post("/chat")
def chat(req: ChatRequest):
    """Plain chat: no retrieval, sync response."""
    try:
        start = time.time()
        format_hist = format_history(req.history)
        prompt = f"{format_hist}\nUser: {req.query}\nAssistant:"
        llm = get_llm(req.provider, req.model)
        result = llm.invoke([HumanMessage(content=prompt)])
        end = time.time()
        return {"query": req.query, "answer": result.content, "time_taken": end - start}
    except Exception as e:
        print(f"[CHAT ERROR] {type(e).__name__}: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Request failed")


@router.post("/chat_stream")
async def chat_stream(request: Request):
    """Streaming chat with optional web search."""
    try:
        data = await request.json()
        query = data.get("query")
        thread_id = data.get("thread_id", "default")
        provider = data.get("provider")
        model_name = data.get("model")
        if not query:
            raise HTTPException(status_code=400, detail="Missing query")
        if not provider or not model_name:
            raise HTTPException(status_code=400, detail="Missing provider or model")

        history = load_history(thread_id)
        llm = get_llm(provider, model_name)

        from app.agent.prompts import CHAT_STREAM_JUDGE_PROMPT
        judge_prompt = CHAT_STREAM_JUDGE_PROMPT.format(query=query)
        judge_result = llm.invoke([HumanMessage(content=judge_prompt)])
        web_context = ""
        print(f"[CHAT] Search decision: {judge_result.content}")
        if "\u9700\u8981" in judge_result.content and "\u4e0d\u9700\u8981" not in judge_result.content:
            tavily_tool = tavily_init()
            search_result = tavily_tool.invoke({"query": query})
            web_parts = []
            for r in search_result.get("results", []):
                web_parts.append(f"[Source: {r.get('url', '')}]\n{r.get('content', '')}")
            web_context = "\n\n--- Web Search Results ---\n" + "\n\n".join(web_parts)

        format_hist = format_history(history) if history else ""
        prompt = f"{format_hist}\nUser: {query}{web_context}\nAssistant: "

        def generate():
            full_answer = ""
            for chunk in llm.stream([HumanMessage(content=prompt)]):
                if chunk.content:
                    full_answer += chunk.content
                    yield f"data:{chunk.content}\n\n"
            yield "data:[DONE]\n\n"
            save_to_history(thread_id, query, full_answer)

        return StreamingResponse(generate(), media_type="text/event-stream")
    except Exception as e:
        print(f"[CHAT_STREAM ERROR] {type(e).__name__}: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Request failed")
