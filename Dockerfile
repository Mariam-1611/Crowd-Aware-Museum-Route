FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    HOME=/tmp \
    HF_HOME=/tmp/hf \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    NUMBA_CACHE_DIR=/tmp/numba

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements-docker.txt

COPY pyproject.toml README.md README_PHASE2.md app.py ./
COPY configs ./configs
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY docs ./docs
COPY results ./results
COPY results_phase2 ./results_phase2

RUN pip install --no-cache-dir --no-deps -e . \
    && useradd -m -u 10001 runner \
    && chown -R runner:runner /app

USER runner
EXPOSE 8501

ENTRYPOINT ["streamlit", "run", "/app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
