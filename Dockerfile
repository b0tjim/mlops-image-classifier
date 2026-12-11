# syntax=docker/dockerfile:1

# ---- builder: install dependencies into a virtualenv ----
FROM python:3.13-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
COPY pyproject.toml README.md ./
COPY app ./app
COPY training ./training
# The PyPI tensorflow wheel is CPU-only on Linux (GPU needs tensorflow[and-cuda]).
# Uninstall our own package afterwards: the source is copied to /srv instead so
# app/model_loader.py finds models/ next to it.
RUN pip install . && pip uninstall -y mlops-image-classifier

# ---- runtime: only the venv, the source and the model artifacts ----
FROM python:3.13-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MODEL_VERSION=v0
RUN useradd --system --uid 10001 --no-create-home appuser
COPY --from=builder /opt/venv /opt/venv
WORKDIR /srv
COPY app ./app
COPY training ./training
COPY models ./models
USER appuser
EXPOSE 8000
# TensorFlow import + model load takes a while, hence the longer start period.
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
