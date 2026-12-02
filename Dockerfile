FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    DISTILLER_REGISTRY_DIR=/app/registry \
    DISTILLER_ONNX_THREADS=1

WORKDIR /app
COPY pyproject.toml constraints.txt ./
COPY src ./src
RUN pip install --constraint constraints.txt ".[serve]"

# Bake in the embedding model so cold starts do not download it.
RUN python -c "from llm_to_ml_distiller.ml import EMBEDDING_MODEL as m; from fastembed import TextEmbedding; TextEmbedding(m)" \
    && chmod -R a+rX /opt/fastembed

# The promoted model ships with the image: each promotion is a new, rollback-able revision.
COPY registry ./registry

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8080')+'/readyz',timeout=4)"
CMD ["sh", "-c", "exec uvicorn llm_to_ml_distiller.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
