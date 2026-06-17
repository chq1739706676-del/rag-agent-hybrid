"""对话历史管理。

统一的内存级会话存储。

/ask 和 /chat_stream 两个端点共用此模块管理对话历史。
"""

import threading
from collections import OrderedDict

# 最多保留的会话数，超出时淘汰最旧会话，防止内存无限增长
_MAX_SESSIONS = 500

# { thread_id: [ {role, content}, ... ] }
_conversation_store: OrderedDict[str, list[dict]] = OrderedDict()
_lock = threading.Lock()


def load_history(thread_id: str) -> list[dict]:
    """读取指定会话的最近 10 条历史记录。"""
    if not thread_id:
        return []
    with _lock:
        return list(_conversation_store.get(thread_id, []))[-10:]


def save_to_history(thread_id: str, query: str, answer: str) -> None:
    """将本轮问答追加到会话历史，超出上限时淘汰最旧会话。"""
    with _lock:
        if thread_id in _conversation_store:
            _conversation_store.move_to_end(thread_id)

        current = list(_conversation_store.get(thread_id, []))
        current.append({"role": "user", "content": query})
        current.append({"role": "assistant", "content": answer})
        _conversation_store[thread_id] = current

        while len(_conversation_store) > _MAX_SESSIONS:
            _conversation_store.popitem(last=False)
