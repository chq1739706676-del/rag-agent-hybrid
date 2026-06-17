"""混合检索器。

合并向量语义检索与 BM25 关键词检索的结果，去重后返回候选文档。
命中小块后自动替换为其父级大块，提供完整上下文。
"""

from langchain_core.documents import Document

from app.retrieval.bm25 import BM25
from app.retrieval.vector import VectorRetriever


class HybridRetriever:
    """组合向量检索与 BM25 检索，手动合并去重，支持小块到大块扩展。"""

    def __init__(self, vector: VectorRetriever, bm25: BM25) -> None:
        self._vector = vector
        self._bm25 = bm25
        self._parent_store: dict[str, str] | None = None

    def retrieve(self, query: str, top_k: int = 24) -> list[Document]:
        """混合检索：向量检索 + BM25 关键词检索，合并去重。

        命中的小块会自动替换为其父级大块内容，
        为 LLM 提供更完整的上下文。

        Args:
            query: 用户查询文本。
            top_k: 返回的最大文档数。

        Returns:
            去重后的候选文档列表（已扩展为大块）。
        """
        vector_docs = self._vector.retrieve(query)
        bm25_docs = self._bm25.retrieve(query)

        seen: set[tuple[str, str]] = set()
        merged: list[Document] = []
        for doc in vector_docs + bm25_docs:
            key = (doc.metadata.get("source", ""), doc.page_content[:100])
            if key not in seen:
                seen.add(key)
                merged.append(doc)

        # Expand small chunks to parent (large) chunks
        expanded = self._expand_to_parents(merged)
        return expanded[:top_k]

    def _expand_to_parents(self, docs: list[Document]) -> list[Document]:
        """Replace small chunks with their parent large chunks for richer context."""
        if self._parent_store is None:
            from app.retrieval.chunk_store import load_parent_chunks
            self._parent_store = load_parent_chunks()

        parent_store = self._parent_store
        if not parent_store:
            return docs

        seen_parent_ids: set[str] = set()
        seen_contents: set[str] = set()
        result: list[Document] = []

        for doc in docs:
            parent_id = doc.metadata.get("parent_id")
            if parent_id and parent_id in parent_store and parent_id not in seen_parent_ids:
                seen_parent_ids.add(parent_id)
                result.append(Document(
                    page_content=parent_store[parent_id],
                    metadata={**doc.metadata, "expanded_from": "small_chunk"},
                ))
            else:
                if doc.page_content not in seen_contents:
                    seen_contents.add(doc.page_content)
                    result.append(doc)

        return result

    def rebuild_bm25(self) -> None:
        """代理 BM25 索引重建，同时刷新父块缓存。"""
        self._bm25.rebuild()
        self._parent_store = None
