# CUDA build for GPU hosts; the same image also runs on CPU-only machines (GitHub Codespaces default, CI).
ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs make wget curl unzip ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt pyproject.toml ./
RUN pip install -r requirements.txt

COPY . .
RUN pip install -e . --no-deps

CMD ["python", "-m", "surge3d.cli", "smoke"]
