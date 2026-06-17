"""File management endpoints.

Provides listing, upload/ingest, and single-file deletion for source documents.
"""

import os
import time
import traceback
from pathlib import Path

from fastapi import APIRouter, HTTPException, File, UploadFile, status, Depends
import config
from app.deps import get_db, get_hybrid_retriever
from app.utils import safe_source_path, get_all_metadatas, persist_db

router = APIRouter(tags=["files"])


@router.get("/files")
def list_files(db=Depends(get_db)) -> dict:
    src = Path(config.SOURCE_DIRECTORY)
    if not src.exists():
        return {"files": []}

    chunk_counts: dict[str, int] = {}
    for meta in get_all_metadatas(db)[0]:
        base = os.path.basename(meta.get("source", ""))
        chunk_counts[base] = chunk_counts.get(base, 0) + 1

    files = []
    for entry in sorted(src.iterdir()):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        files.append({
            "name": entry.name,
            "size_bytes": entry.stat().st_size,
            "chunks": chunk_counts.get(entry.name, 0),
        })
    return {"files": files}


@router.post("/ingest", tags=["files"], summary="Upload and ingest a file", status_code=status.HTTP_200_OK)
async def ingest_file(
    file: UploadFile = File(..., description="File to ingest"),
    db=Depends(get_db),
    hybrid_retriever=Depends(get_hybrid_retriever),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Empty filename")

    try:
        dest = safe_source_path(file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        content = await file.read()
        with open(str(dest), "wb") as buffer:
            buffer.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File save failed: {str(e)}")

    try:
        from ingest import load_single_document
        from app.utils import dual_chunk_document
        from app.retrieval.chunk_store import merge_parent_chunks

        start = time.time()
        docs = load_single_document(str(dest))

        small_chunks, parent_store = dual_chunk_document(
            docs,
            small_size=config.SMALL_CHUNK_SIZE,
            small_overlap=config.SMALL_CHUNK_OVERLAP,
            large_size=config.LARGE_CHUNK_SIZE,
            large_overlap=config.LARGE_CHUNK_OVERLAP,
        )

        if small_chunks:
            db.add_documents(small_chunks)
            merge_parent_chunks(parent_store)
            persist_db(db)
            hybrid_retriever.rebuild_bm25()
        end = time.time()
        return {
            "file": dest.name,
            "chunks_added": len(small_chunks),
            "time_taken": end - start,
        }
    except Exception as e:
        print(f"[INGEST ERROR] {e}")
        traceback.print_exc()
        try:
            dest.unlink(missing_ok=True)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Ingest failed: {str(e)}")


@router.delete("/files/{filename}")
def delete_file(filename: str, db=Depends(get_db), hybrid_retriever=Depends(get_hybrid_retriever)) -> dict:
    try:
        target = safe_source_path(filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    chunks_removed = 0
    metadatas, ids = get_all_metadatas(db)
    ids_to_drop = [
        i for i, m in zip(ids, metadatas)
        if os.path.basename(m.get("source", "")) == target.name
    ]
    if ids_to_drop:
        try:
            orphaned_parents = {
                m.get("parent_id") for m in metadatas
                if os.path.basename(m.get("source", "")) == target.name
                and m.get("parent_id")
            }

            db.delete(ids=ids_to_drop)
            persist_db(db)
            hybrid_retriever.rebuild_bm25()
            chunks_removed = len(ids_to_drop)

            if orphaned_parents:
                from app.retrieval.chunk_store import load_parent_chunks, save_parent_chunks
                parent_store = load_parent_chunks()
                for pid in orphaned_parents:
                    parent_store.pop(pid, None)
                save_parent_chunks(parent_store)
        except Exception:
            raise HTTPException(status_code=500, detail="Delete failed")

    file_removed = False
    if target.exists():
        target.unlink()
        file_removed = True

    return {
        "deleted": target.name,
        "chunks_removed": chunks_removed,
        "file_removed": file_removed,
    }
