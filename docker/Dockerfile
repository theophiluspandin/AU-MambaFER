# syntax=docker/dockerfile:1.7
# Build:  docker compose build            (from the repository root)
# Weights, datasets, caches and runs are mounted at run time, never copied into the image.

ARG CUDA_VERSION=12.8.1
ARG UBUNTU=ubuntu24.04

# ---------- build stage: Python packages into /opt/venv ----------
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS build
ARG WITH_MAMBA=0
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev git build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0 torchvision==0.24.0
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
# Optional reference kernels (only for the S6-vs-kernel test); compiled for Blackwell only.
RUN if [ "$WITH_MAMBA" = "1" ]; then \
        TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=8 pip install --no-build-isolation \
            causal-conv1d==1.6.2.post1 mamba-ssm==2.3.2.post1 ; \
    fi

# ---------- runtime stage ----------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU} AS runtime
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH HF_HUB_OFFLINE=1 HF_HOME=/hf_home \
    FER_ROOT=/fer FER_PYTHON=/opt/venv/bin/python TMPDIR=/tmp
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
RUN useradd --create-home --uid 1000 --shell /bin/bash app 2>/dev/null \
    || useradd --create-home --shell /bin/bash app
WORKDIR /fer/github
COPY --chown=app:app . /fer/github
USER app
CMD ["python", "-c", "import torch; print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.is_available())"]
