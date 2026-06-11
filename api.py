import os
import time
import uvicorn
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException, File, UploadFile, status
from fastapi.responses import StreamingResponse
from werkzeug.utils import secure_filename
from pydantic import BaseModel
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

from typing import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver

from ingest import load_single_document
from constants import MODELS
from Tools.Search import tavily_init

app = FastAPI(
    title="小虫RAG回答系统",
    description="基于本地文档的智能问答系统",
    version="2.0.0",
)

embeddings_model_name = os.getenv("EMBEDDINGS_MODEL_NAME", "all-MiniLM-L6-v2")
persist_directory = os.getenv("PERSIST_DIRECTORY", "db")
source_directory = os.getenv("SOURCE_DIRECTORY", "source_documents")
target_source_chunks = int(os.getenv("TARGET_SOURCE_CHUNKS", 24))

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 50
SUMMARIZE_CHAR_LIMIT = 16000

RAG_SYSTEM_PROMPT = (
    "你是一个博学多才的工科教授，你具有十分丰富的工科知识，并且能够根据检索文档来回答问题。\n\n"

    "【回答前的判断规则】\n"
    "在利用检索到的文档回答前，你应该先考虑这些文档是否与问题相关，如果相关则参考这些文档回答，如果不相关应立即舍弃这些文档，如果只有部分文档相关，则只参考与问题相关的文档。\n\n"

    "【回答的核心原则】\n"
    "1. 优先基于下方提供的文档内容回答；如果文档中没有相关内容，在回答开头说明'文档库中未找到相关内容'，然后用自己的知识回答\n"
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


embeddings = HuggingFaceEmbeddings(model_name=embeddings_model_name)
db = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
vector_retriever = db.as_retriever(search_kwargs={"k": target_source_chunks})

# BM25 关键词检索器（启动时构建一次）
all_docs_data = db.get(include=["documents", "metadatas"])
all_docs = []
from langchain_core.documents import Document as _Doc
for _content, _meta in zip(all_docs_data.get("documents", []), all_docs_data.get("metadatas", [])):
    all_docs.append(_Doc(page_content=_content, metadata=_meta))
bm25_retriever = BM25Retriever.from_documents(all_docs) if all_docs else None
if bm25_retriever:
    bm25_retriever.k = target_source_chunks

# 重排序模型（首次运行会自动下载）
reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)


def hybrid_retrieve(query: str, top_k: int = 24):
    """混合检索：向量检索 + BM25 关键词检索，手动合并结果"""
    # 向量检索
    vector_docs = vector_retriever.invoke(query)

    # BM25 关键词检索
    bm25_docs = bm25_retriever.invoke(query) if bm25_retriever else []

    # 手动合并去重
    seen = set()
    merged = []
    for doc in vector_docs + bm25_docs:
        key = (doc.metadata.get("source", ""), doc.page_content[:100])
        if key not in seen:
            seen.add(key)
            merged.append(doc)
    return merged[:top_k]


def rebuild_bm25_index():
    """文件导入后重建 BM25 索引"""
    global bm25_retriever
    all_docs_data = db.get(include=["documents", "metadatas"])
    all_docs = []
    from langchain_core.documents import Document as _Doc
    for _content, _meta in zip(all_docs_data.get("documents", []), all_docs_data.get("metadatas", [])):
        all_docs.append(_Doc(page_content=_content, metadata=_meta))
    bm25_retriever = BM25Retriever.from_documents(all_docs) if all_docs else None
    if bm25_retriever:
        bm25_retriever.k = target_source_chunks


def rerank_documents(query: str, docs: list, top_k: int = 4) -> list:
    """用重排序模型对检索结果重新打分排序"""
    if not docs:
        return []
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    scored_docs = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored_docs[:top_k]]


class ChatRequest(BaseModel):
    provider: str
    model: str
    query: str
    history: list | None = None


class SummarizeRequest(BaseModel):
    provider: str
    model: str
    file: Optional[str] = None


# --------------------------- helpers ---------------------------
def get_llm(provider:str , model_name:str):
    config = MODELS[provider][model_name]
    return ChatOpenAI(model=config["model"],
                      openai_api_key=config["api_key"],
                      openai_api_base=config["api_url"],
                      max_tokens=8192)

class AgentState(TypedDict):
    query: str
    thread_id: str
    history: list | None = None
    context: str
    web_result: str
    provider: str
    model_name: str
    answer: str
    need_web_search: bool
    documents: list

def retrieve_node(state:AgentState):
    """节点1 从知识库中检索（混合检索 + 重排序）"""
    query = state["query"]

    # 第一层：混合检索（向量 + BM25）取候选
    candidate_docs = hybrid_retrieve(query, top_k=24)

    # 第二层：重排序，取 top 4
    top_docs = rerank_documents(query, candidate_docs, top_k=4)

    context_parts = []
    for doc in top_docs:
        source = doc.metadata.get("source", "未知来源")
        context_parts.append(f"[来源:{source}]\n{doc.page_content}")
    context = "\n\n".join(context_parts)
    docs_data = _dedupe_docs(top_docs)
    return {"context": context, "documents": docs_data}

def router_node(state:AgentState):
    """节点2 让LLM判断是否够用"""
    llm = get_llm(state["provider"], state["model_name"])
    judge_prompt = (
        f"根据以下检索到的文档内容，判断是否足够回答用户的问题。\n"
        f"如果文档内容跟问题相关且信息充分，回答'够用'。\n"
        f"如果文档中没有相关内容或信息不足，回答'需要搜索'。\n\n"
        f"检索到的文档：\n{state['context']}\n\n"
        f"用户问题：{state['query']}\n\n"
        f"判断结果（只回答'够用'或'需要搜索'）："
    )
    result = llm.invoke([HumanMessage(content=judge_prompt)])
    decision = result.content.strip()
    return {"need_web_search":decision != "够用"}

def should_search(state:AgentState):
    """路由函数：根据router_node的判断决定下一步"""
    return "web_search" if state.get("need_web_search") else "answer"

def web_search_node(state: AgentState):
    """节点3：联网搜索"""
    tavily_tool = tavily_init()
    result = tavily_tool.invoke({"query": state["query"]})
    web_parts = []
    for r in result.get("results", []):
        web_parts.append(f"[来源: {r.get('url', '')}]\n{r.get('content', '')}")
    web_result = "\n\n".join(web_parts)
    return {"web_result": web_result}

def answer_node(state:AgentState):
    """节点4 生成回答（使用流式，供 astream_events 捕获）"""
    llm = get_llm(state["provider"], state["model_name"])
    format_history = formats(state["history"]) if state["history"] else ""
    need_search = state.get("need_web_search", False)
    web_result = state.get("web_result", "")

    if need_search:
        # 文档不相关，用联网搜索结果回答
        context = web_result if web_result else ""
        prompt = f"你是一个知识丰富的AI助手。{format_history}请根据以下信息回答用户的问题。如果信息不足，请用自己的知识补充。\n\n{context}\n\n问题：{state['query']}\n\n回答："
    else:
        # 文档相关，用文档内容回答
        context = state["context"]
        prompt = f"{RAG_SYSTEM_PROMPT}\n{format_history}\n{context}\n--- 内容结束 ---\n\n请根据以上文档内容回答以下问题。\n\n问题：{state['query']}\n\n回答："

    full_answer = ""
    for chunk in llm.stream([HumanMessage(content=prompt)]):
        if chunk.content:
            full_answer += chunk.content
    return {"answer": full_answer}


def save_history_node(state: AgentState):
    """节点5 将本轮问答追加到历史，checkpointer 自动持久化"""
    history = list(state.get("history") or [])
    history.append({"role": "user", "content": state["query"]})
    history.append({"role": "assistant", "content": state["answer"]})
    return {"history": history[-20:]}  # 保留最近 20 条（10 轮对话）


# 对话记忆 — RAG 图使用 LangGraph InMemorySaver 管理，重启后清空
checkpointer = InMemorySaver()

# /chat_stream 端点不经过 graph，单独用字典保存记忆
_conversation_store = {}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("router", router_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("answer", answer_node)
    graph.add_node("save_history", save_history_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "router")
    graph.add_conditional_edges("router", should_search, {"web_search": "web_search", "answer": "answer"})
    graph.add_edge("web_search", "answer")
    graph.add_edge("answer", "save_history")
    graph.add_edge("save_history", END)

    return graph.compile(checkpointer=checkpointer)


def load_history(thread_id: str) -> list:
    """从对话存储里读取指定会话的历史记录"""
    if not thread_id:
        return []
    return list(_conversation_store.get(thread_id, []))[-10:]


def save_to_history(thread_id: str, query: str, answer: str):
    """把本轮问答追加到 history 里存回对话存储"""
    current = list(_conversation_store.get(thread_id, []))
    current.append({"role": "user", "content": query})
    current.append({"role": "assistant", "content": answer})
    _conversation_store[thread_id] = current
   

async def rag_query_stream(query: str, provider: str, model_name: str, thread_id: str = "default"):
    """流式 RAG：通过 LangGraph 完整执行图，astream_events 捕获 answer_node 的流式输出"""
    graph = build_graph()
    full_answer = ""
    used_web_search = False
    docs = []
    current_node = None

    # 从 checkpointer 恢复历史，首轮为空
    config = {"configurable": {"thread_id": thread_id}}
    state_snapshot = graph.get_state(config)
    history = list(state_snapshot.values.get("history", [])) if state_snapshot.values else []

    init_state = {
        "query": query, "thread_id": thread_id, "history": history,
        "context": "", "web_result": "", "provider": provider,
        "model_name": model_name, "answer": "", "need_web_search": False,
        "documents": [],
    }

    async for event in graph.astream_events(init_state, config=config, version="v2"):
        # 追踪当前执行的节点
        if event["event"] == "on_chain_start" and "name" in event:
            current_node = event["name"]
        if event["event"] == "on_chain_end" and "name" in event:
            # 记录路由判断结果
            if event["name"] == "router":
                used_web_search = event["data"].get("output", {}).get("need_web_search", False)
            # 记录检索到的知识库文档（暂不发送）
            if event["name"] == "retrieve":
                docs = event["data"].get("output", {}).get("documents", [])
            # 节点结束，清除标记
            if event["name"] == current_node:
                current_node = None

        # LLM 流式输出（仅捕获 answer_node 的输出，过滤 router_node 等其他节点）
        if event["event"] == "on_chat_model_stream" and current_node == "answer":
            chunk = event["data"]["chunk"]
            if chunk.content:
                full_answer += chunk.content
                yield f"data:{chunk.content}\n\n"

    # 根据路由结果决定发送什么来源
    if used_web_search:
        final_state = graph.get_state(config)
        web_result = final_state.values.get("web_result", "") if final_state.values else ""
        sources = [{"source": "联网搜索", "content": web_result}] if web_result else []
    else:
        sources = docs

    yield f"data:[SOURCES]{sources}\n\n"
    yield "data:[DONE]\n\n"


def _safe_source_path(filename: str) -> Path:
    safe = secure_filename(filename)
    if not safe:
        raise ValueError("文件名无效")
    ext = Path(filename).suffix
    if ext and not safe.endswith(ext):
        safe = safe + ext
    return (Path(source_directory) / safe).resolve()


def _all_metadatas():
    try:
        data = db.get(include=["metadatas"])
        return data.get("metadatas") or [], data.get("ids") or []
    except Exception:
        return [], []


def _persist():
    try:
        db.persist()
    except Exception:
        pass


def _dedupe_docs(docs):
    seen, unique = set(), []
    for doc in docs:
        key = (doc.metadata.get("source", ""), doc.page_content)
        if key in seen:
            continue
        seen.add(key)
        unique.append({"source": key[0], "content": key[1]})
    return unique

def formats(history:list | None = None):
    output = ""
    for chunk in history:
        role_map = {"user": "用户", "assistant": "助手"}
        role_name = role_map.get(chunk['role'], chunk['role'])
        output += f"{role_name}：{chunk['content']}\n"
    return output



# --------------------------- meta ---------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


# --------------------------- 聊天模式 ---------------------------

@app.post("/ask")
async def ask_question(request: Request):
    try:
        data = await request.json()
        query = data.get("query")
        thread_id = data.get("thread_id", "default")
        provider = data.get("provider")
        model_name = data.get("model")
        if not query:
            raise HTTPException(status_code=400, detail="未提供查询")

        return StreamingResponse(
            rag_query_stream(query, provider, model_name, thread_id),
            media_type="text/event-stream",
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ASK ERROR] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="处理请求失败")


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        start = time.time()
        format_history = formats(req.history)
        prompt = f"{format_history}\n用户：{req.query}\n助手:"
        llm = get_llm(req.provider, req.model)
        result = llm.invoke([HumanMessage(content=prompt)])
        end = time.time()
        return {"query": req.query, "answer": result.content, "time_taken": end - start}
    except Exception as e:
        print(f"[CHAT ERROR] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="处理请求失败")


@app.post("/chat_stream")
async def chat_stream(request: Request):
    try:
        data = await request.json()
        query = data.get("query")
        thread_id = data.get("thread_id", "default")
        provider = data.get("provider")
        model_name = data.get("model")
        if not query:
            raise HTTPException(status_code=400, detail="未提供查询")

        # 从 memory 读取历史
        history = load_history(thread_id)

        llm = get_llm(provider, model_name)

        # 判断是否需要联网搜索
        judge_prompt = (
            f"判断用户的问题是否需要联网搜索最新信息才能准确回答。\n"
            f"如果问题是关于你的身份、能力、通用知识等，回答'不需要'。\n"
            f"如果问题涉及最新事件、实时数据、具体新闻、股票等，回答'需要'。\n\n"
            f"用户问题：{query}\n\n"
            f"判断结果（只回答'需要'或'不需要'）："
        )
        judge_result = llm.invoke([HumanMessage(content=judge_prompt)])
        web_context = ""
        print(f"[CHAT] 搜索判断: {judge_result.content}")   #当确实联网时打印
        if "需要" in judge_result.content:
            tavily_tool = tavily_init()
            search_result = tavily_tool.invoke({"query": query})
            web_parts = []
            for r in search_result.get("results", []):
                web_parts.append(f"[来源: {r.get('url', '')}]\n{r.get('content', '')}")
            web_context = "\n\n--- 联网搜索结果 ---\n" + "\n\n".join(web_parts)

        format_history = formats(history) if history else ""
        prompt = f"{format_history}\n用户：{query}{web_context}\n助手："

        def generate():
            full_answer = ""
            for chunk in llm.stream([HumanMessage(content=prompt)]):
                if chunk.content:
                    full_answer += chunk.content
                    yield f"data:{chunk.content}\n\n"
            yield "data:[DONE]\n\n"
            # 流式结束后存入 memory
            save_to_history(thread_id, query, full_answer)

        return StreamingResponse(generate(), media_type="text/event-stream")
    except Exception as e:
        print(f"[CHAT_STREAM ERROR] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="处理请求失败")


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    try:
        target = req.file
        start = time.time()

        metadatas, ids = _all_metadatas()
        if not metadatas:
            raise HTTPException(status_code=400, detail="没有已导入的内容")

        get_kwargs = {"include": ["documents", "metadatas"]}
        result = db.get(**get_kwargs)
        contents = result.get("documents") or []
        metas = result.get("metadatas") or []

        if target:
            filtered = [
                c for c, m in zip(contents, metas)
                if os.path.basename(m.get("source", "")) == target
            ]
            if not filtered:
                raise HTTPException(status_code=404, detail=f"未找到该文件的内容 '{target}'")
            contents = filtered

        full_text = "\n\n".join(contents)
        truncated = len(full_text) > SUMMARIZE_CHAR_LIMIT
        if truncated:
            full_text = full_text[:SUMMARIZE_CHAR_LIMIT] + "\n\n[... 内容已截断 ...]"

        prompt = (
            "请对以下文档内容进行简洁的摘要，"
            "提取主要观点和关键事实。\n\n"
            f"---\n{full_text}\n---\n\n摘要："
        )
        llm = get_llm(req.provider, req.model)
        result = llm.invoke([HumanMessage(content=prompt)])
        end = time.time()

        return {
            "file": target or "全部文件",
            "answer": result.content,
            "chunks_used": len(contents),
            "truncated": truncated,
            "time_taken": end - start,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail="摘要生成失败")


# --------------------------- file management ---------------------------

@app.get("/files")
def list_files():
    src = Path(source_directory)
    if not src.exists():
        return {"files": []}

    chunk_counts = {}
    for meta in _all_metadatas()[0]:
        base = os.path.basename(meta.get("source", ""))
        chunk_counts[base] = chunk_counts.get(base, 0) + 1

    files = []
    for entry in sorted(src.iterdir()):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        files.append({
            "name": entry.name,
            "size_bytes": entry.stat().st_size,
            "chunks": chunk_counts.get(entry.name, 0),
        })
    return {"files": files}


@app.post("/ingest", tags=["files"], summary="上传文件并导入向量数据库", status_code=status.HTTP_200_OK)
async def ingest_file(file: UploadFile = File(..., description="要导入的文档")):
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名为空")

    try:
        dest = _safe_source_path(file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        content = await file.read()
        with open(str(dest), "wb") as buffer:
            buffer.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件保存失败: {str(e)}")

    try:
        start = time.time()
        docs = load_single_document(str(dest))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunks = splitter.split_documents(docs)
        if chunks:
            db.add_documents(chunks)
            _persist()
            rebuild_bm25_index()  # 重建 BM25 关键词索引
        end = time.time()
        return {
            "file": dest.name,
            "chunks_added": len(chunks),
            "time_taken": end - start,
        }
    except Exception as e:
        print(f"[INGEST ERROR] {e}")
        import traceback
        traceback.print_exc()
        try:
            dest.unlink(missing_ok=True)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"导入失败: {str(e)}")


@app.delete("/files/{filename}")
def delete_file(filename: str):
    try:
        target = _safe_source_path(filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    chunks_removed = 0
    metadatas, ids = _all_metadatas()
    ids_to_drop = [
        i for i, m in zip(ids, metadatas)
        if os.path.basename(m.get("source", "")) == target.name
    ]
    if ids_to_drop:
        try:
            db.delete(ids=ids_to_drop)
            _persist()
            chunks_removed = len(ids_to_drop)
        except Exception:
            raise HTTPException(status_code=500, detail="删除失败")

    file_removed = False
    if target.exists():
        target.unlink()
        file_removed = True

    return {
        "deleted": target.name,
        "chunks_removed": chunks_removed,
        "file_removed": file_removed,
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    should_reload = os.getenv("FLASK_DEBUG", "0") == "1"
    print(f"Starting FastAPI API on port {port}...")
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=should_reload)
