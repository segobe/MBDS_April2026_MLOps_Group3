# Dockerfile: the serving image of the bike demand API (FastAPI: /health, /predict, /docs)
# Serves only: no training code, no tests, no data. The model that passed the gate is baked in at
# models/model.joblib (MODEL_VERSION names its W&B version); keys arrive at run time from Render's environment.
#
# Build (Apple chip laptops too: Render and CI are x86-64):
#   docker build --platform linux/amd64 -t bike-api \
#     --build-arg GIT_COMMIT=$(git rev-parse HEAD) --build-arg MODEL_VERSION=v0 .
# Run:
#   docker run --platform linux/amd64 -p 8000:8000 -e WANDB_MODE=disabled bike-api

# ---------- Stage 1: builder: exact versions from conda-lock.yml, then drop what serving does not need ----------
FROM mambaorg/micromamba:2.10.0-debian13-slim AS builder

USER root
COPY conda-lock.yml /tmp/conda-lock.yml
COPY scripts/prune_env.py /tmp/prune_env.py

# Packages src/api.py and the modules it imports need directly; everything they depend on is kept too
ARG SERVING_PACKAGES="python pandas numpy scikit-learn joblib pyyaml python-dotenv wandb fastapi uvicorn pydantic"

# One layer: install the lock, remove dev tools (pytest, flake8, dvc, matplotlib, Jupyter, conda-lock)
# and their dependencies, then strip caches, headers, static libraries and docs
RUN micromamba create --yes --prefix /opt/env --file /tmp/conda-lock.yml \
    && /opt/env/bin/python /tmp/prune_env.py /opt/env ${SERVING_PACKAGES} > /tmp/remove.txt \
    && micromamba remove --yes --prefix /opt/env --force $(cat /tmp/remove.txt) \
    && micromamba clean --all --yes \
    && find /opt/env -name "__pycache__" -type d -prune -exec rm -rf {} + \
    && find /opt/env -name "*.a" -type f -delete \
    && rm -rf /opt/env/include /opt/env/share/doc /opt/env/share/man /opt/env/share/info /opt/env/conda-meta

# ---------- Stage 2: runtime: a slim Debian with the pruned environment and only the serving files ----------
FROM debian:trixie-slim

ARG GIT_COMMIT=unknown
ARG MODEL_VERSION=local

# GIT_COMMIT and MODEL_VERSION appear in /health; PORT is set by Render (8000 locally).
# SSL_CERT_FILE: the W&B uploader (wandb-core, a Go program) only trusts system certificates, which slim Debian
# does not have; without it, prediction batches fail with "x509: certificate signed by unknown authority".
ENV PATH=/opt/env/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GIT_COMMIT=${GIT_COMMIT} \
    MODEL_VERSION=${MODEL_VERSION} \
    PORT=8000 \
    SSL_CERT_FILE=/opt/env/ssl/cacert.pem

LABEL org.opencontainers.image.title="bike-demand-api" \
      org.opencontainers.image.source="https://github.com/segobe/MBDS_April2026_MLOps_Group3" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.version="${MODEL_VERSION}"

# A non-root user owns /app: the API writes logs/, wandb/ (prediction batches) and models/ (MODEL_SOURCE=wandb).
# Created here on purpose: WORKDIR alone would make /app owned by root, and the first log line would fail.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/logs /app/models \
    && chown -R app:app /app
WORKDIR /app

COPY --from=builder /opt/env /opt/env
COPY --chown=app:app config.yaml ./
COPY --chown=app:app src/ ./src/
COPY --chown=app:app models/model.joblib ./models/model.joblib

USER app

# Fails the build if a serving module or package is missing (the model is loaded at start-up, not here)
RUN python -c "import src.api"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health', timeout=4)"

# exec: uvicorn becomes process 1 and receives Render's stop signal directly
CMD ["sh", "-c", "exec uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
