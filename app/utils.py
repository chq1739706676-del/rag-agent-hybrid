"""共享工具函数。

提供文件路径安全校验、向量数据库元数据查询、文档去重、
历史记录格式化等被多个路由模块复用的辅助逻辑。
"""

import os
import re
from pathlib import Path

import config

# 不安全的文件名字符：路径分隔符、空字节、通配符等
_UNSAFE_CHARS = re.compile(r'[\x00-\x1f\\/:*?"<>|\x7f]+')
_MAX_FILENAME_LEN = 200


def safe_source_path(filename: str) -> Path:
    """将用户上传的文件名转为安全的存储路径。

    保留中文等 Unicode 字符，仅去除路径注入相关的危险字符。

    Raises:
        ValueError: 文件名经安全处理后为空。
    """
    name = os.path.basename(filename).strip()
    name = _UNSAFE_CHARS.sub("_", name)
    name = name.strip(". ")
    if not name or len(name) > _MAX_FILENAME_LEN:
        raise ValueError("文件名无效")
    return (Path(config.SOURCE_DIRECTORY) / name).resolve()


def get_all_metadatas(db) -> tuple[list, list]:
    """从向量数据库中获取全部元数据和对应 ID。"""
    try:
        data = db.get(include=["metadatas"])
        return data.get("metadatas") or [], data.get("ids") or []
    except Exception:
        return [], []


def persist_db(db) -> None:
    """尝试将向量数据库落盘。"""
    try:
        db.persist()
    except Exception:
        pass


def deduplicate_docs(docs: list) -> list[dict]:
    """对检索结果按 (source, content) 去重，返回精简字典列表。"""
    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for doc in docs:
        key = (doc.metadata.get("source", ""), doc.page_content)
        if key in seen:
            continue
        seen.add(key)
        unique.append({"source": key[0], "content": key[1]})
    return unique


def format_history(history: list | None = None) -> str:
    """将对话历史格式化为可拼入 prompt 的文本。"""
    if not history:
        return ""
    output = ""
    role_map = {"user": "用户", "assistant": "助手"}
    for msg in history:
        role_name = role_map.get(msg["role"], msg["role"])
        output += f"{role_name}：{msg['content']}\n"
    return output


def dual_chunk_document(
    docs: list,
    small_size: int,
    small_overlap: int,
    large_size: int,
    large_overlap: int,
) -> tuple[list, dict[str, str]]:
    """对文档执行双层切块：小块用于检索，大块用于上下文。

    Args:
        docs: LangChain Document 列表。
        small_size/overlap: 小块参数。
        large_size/overlap: 大块参数。

    Returns:
        (small_chunks, parent_store) 元组。
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from app.retrieval.chunk_store import make_parent_id

    small_splitter = RecursiveCharacterTextSplitter(
        chunk_size=small_size, chunk_overlap=small_overlap,
    )
    large_splitter = RecursiveCharacterTextSplitter(
        chunk_size=large_size, chunk_overlap=large_overlap,
    )

    small_chunks: list = []
    parent_store: dict[str, str] = {}

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        large_parts = large_splitter.split_documents([doc])
        for li, large_chunk in enumerate(large_parts):
            parent_id = make_parent_id(source, li)
            parent_store[parent_id] = large_chunk.page_content
            parts = small_splitter.split_documents([large_chunk])
            for p in parts:
                p.metadata["parent_id"] = parent_id
                small_chunks.append(p)

    return small_chunks, parent_store
