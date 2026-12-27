FROM node:24-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/var/lib/modelatlas \
    MODELATLAS_CACHE_DIR=/var/lib/modelatlas/cache

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && install -d -o 10001 -g 10001 /var/lib/modelatlas /var/lib/modelatlas/cache
COPY backend/ ./backend/
COPY deploy/asgi.py ./modelatlas_asgi.py
COPY --from=frontend /build/dist ./frontend/dist/

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/health', timeout=3).close()"]
CMD ["uvicorn", "modelatlas_asgi:app", "--host", "0.0.0.0", "--port", "8000"]
