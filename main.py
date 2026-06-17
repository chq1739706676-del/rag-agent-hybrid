"""FastAPI application entry point.

Initializes FastAPI app and mounts route modules.
Heavy components (Embedding, vector store, reranker) are loaded at startup
in the lifespan handler (main thread) to avoid PyTorch conflicts.

IMPORTANT: Route modules MUST be imported AFTER embedding model is loaded,
otherwise PyTorch conflicts from sentence_transformers will crash the process.
"""

import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

import config


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load heavy components in main thread, then register routes."""
    # -- Import and initialize retrieval (embedding model loads here)
    from app.retrieval.vector import VectorRetriever
    from app.retrieval.bm25 import BM25
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.reranker import Reranker

    print("[init] Loading embedding model and vector store...", flush=True)
    vector_retriever = VectorRetriever()
    db = vector_retriever.db
    print("[init] Vector store ready", flush=True)

    print("[init] Building BM25 index...", flush=True)
    bm25 = BM25(db)
    print("[init] BM25 index ready", flush=True)

    hybrid_retriever = HybridRetriever(vector_retriever, bm25)

    print("[init] Loading reranker model...", flush=True)
    reranker = Reranker()
    print("[init] Reranker ready", flush=True)

    # -- NOW import routes (safe after embedding is loaded)
    from app.routes.health import router as health_router
    from app.routes.chat import router as chat_router
    from app.routes.files import router as files_router
    from app.routes.summarize import router as summarize_router
    from app.deps import get_db, get_hybrid_retriever, get_reranker, get_graph_builder

    # -- Store on app.state for Depends injection
    application.state.db = lambda: db
    application.state.hybrid_retriever = lambda: hybrid_retriever
    application.state.reranker = lambda: reranker
    application.state.build_graph = lambda: _build_graph(hybrid_retriever, reranker)

    # -- Mount routes
    application.include_router(health_router)
    application.include_router(chat_router)
    application.include_router(files_router)
    application.include_router(summarize_router)

    print("[init] All components ready!", flush=True)
    yield


def _build_graph(hybrid_retriever, reranker):
    """Create a compiled LangGraph."""
    from app.services.llm import get_llm
    from app.agent.graph import build_graph
    from Tools.Search import tavily_init
    return build_graph(hybrid_retriever, reranker, get_llm, tavily_init)


app = FastAPI(
    title="RAG Agent Hybrid",
    description="Local document Q&A system",
    version="2.0.0",
    lifespan=lifespan,
)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    should_reload = os.getenv("UVICORN_RELOAD", "0") == "1"
    print(f"Starting FastAPI API on port {port}...", flush=True)
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=should_reload)
