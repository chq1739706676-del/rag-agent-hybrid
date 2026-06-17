"""Parent chunk storage for small-to-large chunk retrieval.

Small chunks are embedded in Chroma for precise retrieval.
Large (parent) chunks are stored here for providing full context to the LLM.

Storage: pickle file in the same directory as the Chroma DB.
"""

import hashlib
import os
import pickle

import config

_STORE_FILENAME = "parent_chunks.pkl"


def _store_path() -> str:
    """Return the path to the parent chunks pickle file."""
    return os.path.join(config.PERSIST_DIRECTORY, _STORE_FILENAME)


def make_parent_id(source: str, large_idx: int) -> str:
    """Generate a deterministic parent chunk ID from source and index."""
    source_hash = hashlib.md5(source.encode()).hexdigest()[:12]
    return f"{source_hash}_L{large_idx}"


def save_parent_chunks(store: dict[str, str]) -> None:
    """Persist the parent chunk store to disk."""
    path = _store_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(store, f)


def load_parent_chunks() -> dict[str, str]:
    """Load the parent chunk store from disk. Returns empty dict if not found or corrupted."""
    path = _store_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
            if not isinstance(data, dict):
                return {}
            return data
    except (pickle.UnpicklingException, EOFError, OSError):
        return {}


def merge_parent_chunks(new_store: dict[str, str]) -> None:
    """Merge new parent chunks into the existing store and persist."""
    existing = load_parent_chunks()
    existing.update(new_store)
    save_parent_chunks(existing)
