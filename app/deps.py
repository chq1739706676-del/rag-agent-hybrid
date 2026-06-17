"""FastAPI dependency injection functions.

Access shared instances via app.state getters set in main.py lifespan.
"""

from fastapi import Request


def get_db(request: Request):
    """Get the vector database instance (lazy-initialized)."""
    return request.app.state.db()


def get_hybrid_retriever(request: Request):
    """Get the hybrid retriever instance (lazy-initialized)."""
    return request.app.state.hybrid_retriever()


def get_reranker(request: Request):
    """Get the reranker instance (lazy-initialized)."""
    return request.app.state.reranker()


def get_graph_builder(request: Request):
    """Get the LangGraph build_graph function."""
    return request.app.state.build_graph
