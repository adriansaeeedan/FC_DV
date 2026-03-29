# fc-vision Docker image
# Supports two build targets:
#   cpu   — PyTorch CPU-only (default, smaller image)
#   gpu   — PyTorch with CUDA 12.1 (requires NVIDIA runtime)
#
# Build examples:
#   docker build --target cpu -t fc-vision:cpu .
#   docker build --target gpu -t fc-vision:gpu .
#
# Run examples:
#   docker run --rm fc-vision:cpu python -m pytest tests/
#   docker run --rm --gpus all fc-vision:gpu python -m fc_vision.tools.train --config ...

# ─────────────────────────────────────────────
# Stage 1 (cpu): lightweight CPU-only image
# ─────────────────────────────────────────────
FROM python:3.11-slim AS cpu

LABEL maintainer="fc-vision"
LABEL description="fc-vision – modular PyTorch computer vision framework (CPU)"

# System deps needed to build pycocotools / opencv headless
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        libgl1 \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install PyTorch CPU wheel first (avoids pulling the CUDA variant)
RUN pip install --no-cache-dir \
    torch==2.3.1+cpu \
    torchvision==0.18.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Copy project and install with all optional extras
COPY pyproject.toml .
COPY fc_vision/ fc_vision/

RUN pip install --no-cache-dir -e ".[detection,tracking,logging,dev]"

# Verify the install is sane
RUN python -c "import fc_vision; fc_vision.autodiscover(); print('fc-vision OK')"

# Default: run the test suite
CMD ["python", "-m", "pytest", "tests/", "-q"]


# ─────────────────────────────────────────────
# Stage 2 (gpu): CUDA 12.1 image
# ─────────────────────────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS gpu

LABEL maintainer="fc-vision"
LABEL description="fc-vision – modular PyTorch computer vision framework (GPU/CUDA 12.1)"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3-pip \
        build-essential \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        libgl1 \
        git \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/pip3 /usr/bin/pip

WORKDIR /workspace

# Install PyTorch with CUDA 12.1 support
RUN pip install --no-cache-dir \
    torch==2.3.1 \
    torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cu121

# Copy project and install with all optional extras
COPY pyproject.toml .
COPY fc_vision/ fc_vision/

RUN pip install --no-cache-dir -e ".[detection,tracking,logging,dev]"

# Verify the install
RUN python -c "import fc_vision; fc_vision.autodiscover(); print('fc-vision OK')"

CMD ["python", "-m", "pytest", "tests/", "-q"]
