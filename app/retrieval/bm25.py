"""BM25 关键词检索器。

从向量数据库中读取全部文档，构建 BM25 索引，提供关键词匹配检索。
文件导入后需要调用 rebuild 以保持索引同步。
"""

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

import config


class BM25:
    """封装 BM25 索引的构建、检索与重建。"""

    def __init__(self, db: Chroma) -> None:
        self._db = db
        self._retriever: BM25Retriever | None = None
        self._build()

    def _build(self) -> None:
        """从向量数据库读取全部文档，构建 BM25 索引。"""
        data = self._db.get(include=["documents", "metadatas"])
        docs = [
            Document(page_content=content, metadata=meta)
            for content, meta in zip(
                data.get("documents", []), data.get("metadatas", [])
            )
        ]
        if docs:
            self._retriever = BM25Retriever.from_documents(docs)
            self._retriever.k = config.TARGET_SOURCE_CHUNKS
        else:
            self._retriever = None

    def rebuild(self) -> None:
        """文件导入后重建 BM25 索引。"""
        self._build()

    def retrieve(self, query: str) -> list[Document]:
        """执行 BM25 关键词检索，无索引时返回空列表。"""
        if self._retriever is None:
            return []
        return self._retriever.invoke(query)
