FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN adduser --disabled-password --gecos "" appuser

COPY pyproject.toml README.md streamlit_app.py ./
COPY app ./app
COPY docs ./docs
COPY data/eval ./data/eval

RUN python -m pip install --upgrade pip && \
    python -m pip install .

RUN mkdir -p /app/data/chroma /app/data/manifests /app/data/observability /workspace/host && \
    chown -R appuser:appuser /app /workspace

USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
