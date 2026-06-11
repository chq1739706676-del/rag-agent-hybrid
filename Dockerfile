# Multi-arch base (works on linux/amd64 and linux/arm64).
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# System deps:
#   curl       — health-poll the API daemon
#   ca-certs   — TLS to huggingface, cloud APIs, etc.
#   git        — some Python packages still need it
#   build-ess. — wheels that lack ARM/x86 prebuilt binaries
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        git \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so iterating on code doesn't bust the layer cache.
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# Copy the rest of the project. .dockerignore keeps db/, .venv, .git, etc. out.
COPY . /app

RUN chmod +x /app/docker-entrypoint.sh

# API (5001), Streamlit UI (8501)
EXPOSE 5001 8501

CMD ["/app/docker-entrypoint.sh"]
