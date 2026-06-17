"""Document summarization endpoint."""

import os
import time

from fastapi import APIRouter, HTTPException, Depends
from langchain_core.messages import HumanMessage

from app.models import SummarizeRequest
from app.deps import get_db
from app.services.llm import get_llm
import config

router = APIRouter(tags=["summarize"])


@router.post("/summarize")
def summarize(req: SummarizeRequest, db=Depends(get_db)) -> dict:
    try:
        target = req.file
        start = time.time()

        result = db.get(include=["documents", "metadatas"])
        raw_contents = result.get("documents") or []
        metas = result.get("metadatas") or []
        if not raw_contents:
            raise HTTPException(status_code=400, detail="No content imported yet")

        # Expand small chunks to parent (large) chunks for richer summarization
        from app.retrieval.chunk_store import load_parent_chunks
        parent_store = load_parent_chunks()

        seen_parents: set[str] = set()
        contents: list[str] = []
        for c, m in zip(raw_contents, metas):
            if target and os.path.basename(m.get("source", "")) != target:
                continue
            parent_id = m.get("parent_id")
            if parent_id and parent_id in parent_store and parent_id not in seen_parents:
                seen_parents.add(parent_id)
                contents.append(parent_store[parent_id])
            elif c not in seen_parents:
                seen_parents.add(c)
                contents.append(c)

        if not contents:
            raise HTTPException(status_code=404, detail=f"Content not found for '{target or 'all files'}'")

        full_text = "\n\n".join(contents)
        truncated = len(full_text) > config.SUMMARIZE_CHAR_LIMIT
        if truncated:
            full_text = full_text[:config.SUMMARIZE_CHAR_LIMIT] + "\n\n[... truncated ...]"

        prompt = (
            "Please provide a concise summary of the following document content, "
            "extracting main points and key facts.\n\n"
            f"---\n{full_text}\n---\n\nSummary:"
        )
        llm = get_llm(req.provider, req.model)
        llm_result = llm.invoke([HumanMessage(content=prompt)])
        end = time.time()

        return {
            "file": target or "All files",
            "answer": llm_result.content,
            "chunks_used": len(contents),
            "truncated": truncated,
            "time_taken": end - start,
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Summary generation failed")
