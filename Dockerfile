# Production image for the FastAPI + ML service (Railway, or any container host).
#
# Everything the service needs at runtime is baked in at build time:
#   - CPU-only PyTorch (the default Linux wheel ships ~2 GB of CUDA libraries)
#   - the spaCy en_core_web_lg model (pinned wheel in requirements.txt)
#   - the bi-encoder and cross-encoder weights from Hugging Face
#   - the three readiness models, trained from the seeded synthetic data
#     (app/ml/trained_models is gitignored, so they are produced here;
#     training is deterministic with seed 42)
# so the container never downloads anything after it starts.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    ENVIRONMENT=production

WORKDIR /app

# CPU-only torch first; requirements.txt pins torch==2.14.0, which the
# 2.14.0+cpu build satisfies, so pip keeps it.
RUN pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY tests ./tests

# Pre-download the transformer models into the image.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Generate the synthetic training data and train the three readiness models.
RUN python tests/test_synthetic_data_manual.py \
 && python app/ml/train_shortlisting_model.py \
 && python app/ml/train_technical_model.py \
 && python app/ml/train_offer_model.py \
 && ls -l app/ml/trained_models

RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
# Railway sets $PORT. One worker: the models take ~1.5 GB of RAM per process.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
