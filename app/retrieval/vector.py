"""向量检索器。

基于 Chroma 向量数据库和 HuggingFace Embedding 模型，提供语义相似度检索。
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

import config


class VectorRetriever:
    """封装 Chroma 向量数据库的初始化与检索逻辑。"""

    def __init__(self) -> None:
        self._embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDINGS_MODEL_NAME,
        )
        self._db = Chroma(
            persist_directory=config.PERSIST_DIRECTORY,
            embedding_function=self._embeddings,
        )
        self._retriever = self._db.as_retriever(
            search_kwargs={"k": config.TARGET_SOURCE_CHUNKS},
        )

    @property
    def db(self) -> Chroma:
        """暴露数据库实例，供文件管理等模块直接操作。"""
        return self._db

    def retrieve(self, query: str) -> list[Document]:
        """执行向量相似度检索。"""
        return self._retriever.invoke(query)
