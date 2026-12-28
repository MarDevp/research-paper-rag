FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first: this layer is rebuilt only when pyproject.toml or constraints.txt
# change, not on every source edit. The empty package lets pip resolve the dependencies.
COPY pyproject.toml constraints.txt README.md ./
RUN mkdir -p src/rag \
    && touch src/rag/__init__.py \
    && pip install -c constraints.txt .

# Application code
COPY src/ src/
RUN pip install --no-deps --force-reinstall .
COPY app/ app/
COPY scripts/download_papers.py scripts/

# Run as an unprivileged user that owns only the data folder
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data \
    && chown appuser:appuser /app/data
USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
