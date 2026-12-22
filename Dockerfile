FROM python:3.13-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock LICENSE NOTICE README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev --no-editable

# Environment of the masked review study. REVIEW_EXTRA=models adds the image models.
FROM builder AS review-builder
ARG REVIEW_EXTRA=review
RUN uv sync --frozen --no-dev --no-editable --extra ${REVIEW_EXTRA}

FROM python:3.13-slim-bookworm AS base

ENV ZESB_OFFLINE_ONLY=1 \
    OPENCV_LOG_LEVEL=SILENT \
    OPENCV_FFMPEG_LOGLEVEL=-8 \
    HOME=/tmp \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app /input /models /output \
    && chown -R 65532:65532 /app /input /models /output

WORKDIR /app

COPY --chown=65532:65532 configs /app/configs
COPY LICENSE NOTICE /app/

USER 65532:65532

# docker build --target review -t zesb-review .
FROM base AS review

ENV HF_HUB_OFFLINE=1
COPY --from=review-builder --chown=65532:65532 /app/.venv /app/.venv
EXPOSE 8080
ENTRYPOINT ["zesb", "review"]

FROM base AS runtime

COPY --from=builder --chown=65532:65532 /app/.venv /app/.venv

VOLUME ["/input", "/models", "/output"]

ENTRYPOINT ["zesb", "evaluate"]
