#!/bin/bash
# Container entrypoint:
#   1. Ingest source_documents/ if non-empty and no db/ yet
#   2. Launch the API on :5001 and Streamlit UI on :8501
set -euo pipefail

if [ -n "$(ls -A /app/source_documents 2>/dev/null | grep -v '^\.gitkeep$' || true)" ] \
   && [ ! -d /app/db ]; then
  echo "[entrypoint] ingesting source_documents/ into Chroma db/"
  python3 /app/ingest.py
else
  echo "[entrypoint] skipping ingest (no source documents or db/ already exists)"
fi

python3 /app/main.py &
API_PID=$!

# Wait for the API to be ready before starting the UI
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:5001/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

streamlit run /app/ui/streamlit_app.py \
  --server.port 8501 --server.address 0.0.0.0 &
UI_PID=$!

trap 'kill $API_PID $UI_PID 2>/dev/null || true' EXIT INT TERM
wait -n $API_PID $UI_PID
