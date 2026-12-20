# Stage 1: Build React + Vite Dashboard
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Python 3.11 CPU Runtime (FastAPI + APScheduler + DuckDB)
FROM python:3.11-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY app/ ./app/
COPY data_pipeline/ ./data_pipeline/
COPY models/ ./models/
COPY training/ ./training/
COPY checkpoints/ ./checkpoints/
COPY data/market_ncm.duckdb ./data/market_ncm.duckdb
COPY data/backtest_summary.json ./data/backtest_summary.json
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
