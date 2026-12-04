FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first (cached layer); every version is pinned, wheels only.
COPY requirements.txt .
RUN pip install --only-binary=:all: -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY pyproject.toml ./

EXPOSE 8000
# Default: run the full pipeline (prints the benchmark report), then serve the UI on :8000.
CMD ["python", "-m", "shadowmark", "serve", "--port", "8000"]
