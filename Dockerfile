# Suchitra.ai - production image.
# Data is NOT baked in: the database, search index and uploads are mounted at runtime
# (docker-compose.yml locally, a persistent disk on Render), so rebuilds never touch them.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/app
# Indexing runs in a background thread; glibc gives each thread its own memory arena, which
# fragments badly under the embedding model. Two arenas keep the process well within 512 MB.
ENV MALLOC_ARENA_MAX=2

WORKDIR /app
# /app is created by root; the unprivileged user must own it to create staticfiles/ during the build.
RUN useradd --create-home --uid 1000 app && chown app:app /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app . .
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# Build steps run as the unprivileged user.
USER app
# Bake the local embedding model (~80 MB) into the image so the first question doesn't wait for a download.
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2 as E; E()(['warm up'])"
# Static files are collected at build time and served by WhiteNoise.
RUN DEBUG=false SECRET_KEY=build-only-not-secret python manage.py collectstatic --noinput

# The entrypoint starts as root only to fix ownership of mounted data, then drops to "app".
USER root
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os,urllib.request,sys; p=os.environ.get('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/health/', timeout=4).status == 200 else 1)"

ENTRYPOINT ["docker-entrypoint.sh"]
# Listens on $PORT (Render sets it, usually 10000), or 8000 when it isn't set (docker compose).
# One worker process on purpose: Chroma's local store and SQLite are not safe with
# several processes writing at once. Threads still serve requests concurrently.
CMD ["sh", "-c", "exec gunicorn config.wsgi:application --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 8 --timeout 120 --access-logfile -"]
