FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES="" \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    HOME=/home/acot \
    PORT=8080 \
    HF_HOME=/app/.hf-cache

COPY requirements.txt .

# 1) CPU torch first
# 2) app deps (sentence-transformers will reuse installed torch if compatible)
# 3) force CPU torch again in case a dep pulled the CUDA wheel from PyPI
# Without this, Linux builds pull multi-GB NVIDIA packages and the image
# will not fit / pull cleanly on a ~30GB VM root disk.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --force-reinstall --no-deps torch \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip uninstall -y \
        nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime \
        nvidia-cudnn-cu13 nvidia-cufft nvidia-cufile nvidia-curand \
        nvidia-cusolver nvidia-cusparse nvidia-cusparselt-cu13 \
        nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx \
        cuda-toolkit cuda-bindings cuda-pathfinder triton \
        2>/dev/null || true \
    && python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# Headless browser for "Import from link" (reads a listing page and its network JSON).
# Install browsers into a world-readable path so the non-root runtime user can launch Chromium.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libatomic1 \
    && python -m playwright install --with-deps --only-shell chromium \
    && chmod -R a+rX /ms-playwright \
    && rm -rf /var/lib/apt/lists/*

# Bake the embedding model into the image so cold starts don't hit HuggingFace.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

COPY . .

RUN groupadd --gid 1000 acot \
    && useradd --uid 1000 --gid 1000 --home-dir /home/acot --create-home --shell /usr/sbin/nologin acot \
    && chown -R acot:acot /app /home/acot \
    && chmod -R a+rX /ms-playwright

USER 1000:1000

EXPOSE 8080

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT}"]
