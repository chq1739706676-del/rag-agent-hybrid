"""CrossEncoder reranker.

Reranks candidate documents from hybrid retrieval using fine-grained relevance scoring.
Falls back to no-op if the model cannot be loaded (e.g. environment issues).
"""

import traceback

from langchain_core.documents import Document

import config


class Reranker:
    """Document reranking based on BGE-Reranker. Disabled if model fails to load."""

    def __init__(self) -> None:
        self._model = None
        try:
            from sentence_transformers import CrossEncoder
            print("[reranker] Loading CrossEncoder...", flush=True)
            self._model = CrossEncoder(
                "BAAI/bge-reranker-base",
                max_length=512,
                trust_remote_code=True,
            )
            print("[reranker] CrossEncoder loaded", flush=True)
        except Exception as e:
            print(f"[reranker] Load failed, reranker disabled: {e}")
            traceback.print_exc()

    @property
    def available(self) -> bool:
        return self._model is not None

    def rerank(
        self, query: str, docs: list[Document], top_k: int | None = None
    ) -> list[Document]:
        if not docs:
            return []
        if self._model is None:
            return docs[:top_k or config.RERANK_TOP_K]
        if top_k is None:
            top_k = config.RERANK_TOP_K
        pairs = [(query, doc.page_content) for doc in docs]
        scores = self._model.predict(pairs)
        scored_docs = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored_docs[:top_k]]
