FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    KMP_DUPLICATE_LIB_OK=TRUE

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY pyproject.toml README.md README_PHASE2.md ./
COPY configs ./configs
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY docs ./docs
COPY results ./results
COPY results_phase2 ./results_phase2

RUN pip install --no-cache-dir --no-deps -e .

CMD ["python", "scripts/docker_eval.py"]
