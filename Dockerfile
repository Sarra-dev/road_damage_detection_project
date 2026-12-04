# Road damage detection: tooling image (CPU). Runs MLflow, run logging/comparison, evaluation.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

# libs needed by OpenCV (ultralytics)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first (the default wheel is several GB because of CUDA)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY params*.yaml dvc.yaml ./

EXPOSE 8000

# default: show the available comparison tool. Override the command in docker-compose or `docker run`.
CMD ["python", "src/compare_runs_mlflow.py", "--help"]
