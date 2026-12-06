FROM python:3.12.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-spa \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /usr/local/bin/uv

RUN useradd --create-home --uid 1000 verificador && mkdir /app && chown verificador /app
USER verificador
WORKDIR /app

COPY --chown=verificador pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/home/verificador/.cache/uv,uid=1000 \
    uv sync --frozen --no-dev --no-install-project

COPY --chown=verificador src ./src
COPY --chown=verificador artefactos ./artefactos
RUN --mount=type=cache,target=/home/verificador/.cache/uv,uid=1000 \
    uv sync --frozen --no-dev

CMD verificador simulador --host 0.0.0.0 --puerto ${PORT:-8080}
