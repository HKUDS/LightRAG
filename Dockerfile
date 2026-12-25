# syntax=docker/dockerfile:1

# Frontend build stage
# Build frontend assets on the native build platform to avoid
# cross-architecture emulation issues during multi-platform builds.
FROM --platform=$BUILDPLATFORM oven/bun:1 AS frontend-builder

WORKDIR /app

# Copy frontend source code
COPY lightrag_webui/ ./lightrag_webui/

# Build frontend assets for inclusion in the API package
RUN --mount=type=cache,target=/root/.bun/install/cache \
    cd lightrag_webui \
    && bun install --frozen-lockfile \
    && bun run build

# Python build stage - using uv for faster package installation
FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV UV_SYSTEM_PYTHON=1
ENV UV_COMPILE_BYTECODE=1
# The cache mounts below hold uv's cache; it cannot hardlink across them.
ENV UV_LINK_MODE=copy

WORKDIR /app

# Install system deps (Rust is required by some wheels)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        build-essential \
        pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

ENV PATH="/root/.cargo/bin:/root/.local/bin:${PATH}"

# Copy project metadata and sources
COPY pyproject.toml .
COPY setup.py .
COPY uv.lock .
# The lightrag-cli workspace member: its metadata here, its sources below
COPY lightrag-cli/pyproject.toml ./lightrag-cli/

# Install base, API, offline, and observability extras without the workspace projects (lightrag-hku, lightrag-cli) to improve caching
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra api --extra offline --extra observability --no-install-workspace --no-editable

# Copy project sources after dependency layer
COPY lightrag/ ./lightrag/
COPY lightrag-cli/ ./lightrag-cli/

# Include pre-built frontend assets from the previous stage
COPY --from=frontend-builder /app/lightrag/api/webui ./lightrag/api/webui

# Sync project in non-editable mode and ensure pip is available for runtime installs.
# --reinstall-package rebuilds the workspace projects themselves: uv keys its cached wheel of a
# local project on pyproject.toml / setup.py only, so with the cache mount a
# source-only change would otherwise install the previous build's code.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra api --extra offline --extra observability --no-editable \
        --reinstall-package lightrag-hku --reinstall-package lightrag-cli \
    && /app/.venv/bin/python -m ensurepip --upgrade

# Prepare offline cache directory, pre-populate tiktoken data, and download the
# pinned spaCy model wheels for the docx smart_heading engine parameter.
# Use uv run to execute commands from the virtual environment; --no-sync keeps
# it from re-syncing the project, editable, over the --no-editable install above.
RUN mkdir -p /app/data/tiktoken \
    && uv run --no-sync lightrag-download-cache --cache-dir /app/data/tiktoken --spacy-dir /app/spacy_models || status=$?; \
    if [ -n "${status:-}" ] && [ "$status" -ne 0 ] && [ "$status" -ne 2 ]; then exit "$status"; fi

# Bundle the pinned Hugging Face tokenizer files (BAAI/bge-m3) so that
# EMBEDDING_TOKENIZER=hf:BAAI/bge-m3 works without a mount. Each file is
# verified against its pinned SHA-256; any failure fails the build.
RUN uv run --no-sync lightrag-download-cache --tokenizer-dir /app/data/tokenizers

# Install the pinned spaCy model wheels (docx smart_heading) into the venv. They
# MUST come after the last uv sync: sync is exact and would remove packages that
# are not in the lock.
RUN /app/.venv/bin/python -m pip install --no-index --no-cache-dir \
        --find-links=/app/spacy_models zh_core_web_sm en_core_web_sm

# Final stage
# Pin to trixie: keeps Python 3.12 (venv compat with the builder stage) and
# aligns the final Debian release with the builder (also trixie). bookworm is
# under LTS and carries unfixed findings; trixie's perl has the CVE-2026-12087 fix.
FROM python:3.12-slim-trixie

WORKDIR /app

# Install uv for package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_SYSTEM_PYTHON=1

# Create a non-root user (CIS Docker 4.1) and install gosu for privilege drop.
# Fixed UID/GID 1000 gives predictable ownership for bind-mounts / PVCs.
# libcairo2 is the native library cairosvg (SVG->PNG rasterization for native
# markdown images) binds to via cffi at runtime; cairosvg installs fine without
# it but svg2png() fails with "no library called cairo-2 was found".
# The user exists before the COPYs below so that they hand /app to it with
# --chown: the venv (pipmaster installs packages at runtime), data dirs, and the
# tiktoken cache must be writable, and a chown -R in a later layer would store
# every file of the venv a second time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gosu libcairo2 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 1000 lightrag \
    && useradd -u 1000 -g lightrag -m -d /home/lightrag -s /usr/sbin/nologin lightrag

# Copy installed packages and application code. The venv is complete: the
# builder stage synced it, installed pip and the spaCy model wheels.
COPY --from=builder --chown=lightrag:lightrag /app/.venv /app/.venv
COPY --from=builder --chown=lightrag:lightrag /app/lightrag ./lightrag
COPY --chown=lightrag:lightrag pyproject.toml .
COPY --chown=lightrag:lightrag setup.py .
COPY --chown=lightrag:lightrag uv.lock .

# Ensure the installed scripts are on PATH
ENV PATH=/app/.venv/bin:$PATH

# Create persistent data directories AFTER package installation
RUN mkdir -p /app/data/rag_storage /app/data/inputs /app/data/prompts /app/data/tiktoken \
    && chown lightrag:lightrag /app /app/data /app/data/rag_storage /app/data/inputs \
        /app/data/prompts /app/data/tiktoken

# Copy offline cache into the newly created directory
COPY --from=builder --chown=lightrag:lightrag /app/data/tiktoken /app/data/tiktoken
COPY --from=builder --chown=lightrag:lightrag /app/data/tokenizers /app/data/tokenizers

# Point to the prepared cache
ENV TIKTOKEN_CACHE_DIR=/app/data/tiktoken
ENV WORKING_DIR=/app/data/rag_storage
ENV INPUT_DIR=/app/data/inputs
ENV PROMPT_DIR=/app/data/prompts
ENV TOKENIZER_DIR=/app/data/tokenizers

# HOME and cache dirs for the non-root user so pipmaster's runtime pip installs
# never fall back to an unwritable /root or a missing HOME.
ENV HOME=/home/lightrag \
    XDG_CACHE_HOME=/home/lightrag/.cache \
    PIP_CACHE_DIR=/home/lightrag/.cache/pip \
    UV_CACHE_DIR=/home/lightrag/.cache/uv

# Entrypoint starts as root, fixes mount ownership, then drops to lightrag.
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# Expose API port
EXPOSE 9621

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["python", "-m", "lightrag.api.lightrag_server"]
