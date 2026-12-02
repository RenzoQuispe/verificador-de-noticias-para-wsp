# Imagen de la aplicación (API del webhook y trabajador). Los modelos no se copian: se montan
# desde ./artefactos en solo lectura, para no reconstruir la imagen tras cada entrenamiento.
FROM python:3.12.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# Tesseract con el paquete de español para el OCR opcional de capturas.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-spa \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /usr/local/bin/uv

# El usuario se crea antes de instalar: así los archivos nacen con su dueño y no hace falta un
# "chown -R" que duplicaría en otra capa todo el entorno virtual (unos 1,8 GB).
RUN useradd --create-home --uid 1000 verificador && mkdir /app && chown verificador /app
USER verificador
WORKDIR /app

# Primero solo las dependencias: esta capa se reutiliza mientras uv.lock no cambie. La caché de
# uv se monta fuera de la imagen para no guardar en ella las descargas (otros 1,6 GB).
COPY --chown=verificador pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/home/verificador/.cache/uv,uid=1000 \
    uv sync --frozen --no-dev --no-install-project

COPY --chown=verificador src ./src
COPY --chown=verificador alembic.ini ./
COPY --chown=verificador migraciones ./migraciones
RUN --mount=type=cache,target=/home/verificador/.cache/uv,uid=1000 \
    uv sync --frozen --no-dev

CMD ["verificador", "--help"]
