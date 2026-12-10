# AI Data Analysis Agent – FastAPI backend + static web UI (web/)
# Works on Hugging Face Spaces (Docker SDK, port 7860) and anywhere Docker runs.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    HOST=0.0.0.0 \
    PORT=7860 \
    RELOAD=false

# Non-root user (required by Hugging Face Spaces, good practice elsewhere)
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# CPU-only torch (~200 MB instead of ~2 GB), then the rest
COPY --chown=user requirements-deploy.txt .
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -r requirements-deploy.txt

# Bake the embedding + reranker models into the image (no cold-start download)
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY --chown=user . .
RUN mkdir -p .chats .uploads .app_state .faiss_cache .chat_history logs

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:%s/api/health'%os.getenv('PORT','7860'))" || exit 1

CMD ["python", "run.py"]
