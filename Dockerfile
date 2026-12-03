# Two-stage InfiniteTalk image.
# The build stage compiles SageAttention 2 for compute capability 12.0 and
# installs ComfyUI. The runtime stage only keeps the libraries cv2 needs.
# Weights are not copied into either stage.

FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        build-essential \
        ninja-build \
        ca-certificates \
        ffmpeg \
        aria2 \
        wget \
        curl \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY scripts /workspace/scripts
RUN chmod +x /workspace/scripts/setup-prod.sh /workspace/scripts/boot.sh \
    && IT_ENV_ONLY=1 bash /workspace/scripts/setup-prod.sh \
    && /workspace/venv/bin/python -c "import sageattention" \
    && /workspace/venv/bin/python -c "import hf_xet"

FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/workspace/venv/bin:${PATH}" \
    PYTHONPATH="/workspace/scripts" \
    COMFYUI_DIR="/workspace/ComfyUI" \
    WORKSPACE_DIR="/workspace"

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ffmpeg \
        aria2 \
        wget \
        curl \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY --from=build /workspace /workspace
COPY scripts /workspace/scripts
RUN chmod +x /workspace/scripts/setup-prod.sh /workspace/scripts/boot.sh \
    && /workspace/venv/bin/python -c "import cv2"

LABEL org.opencontainers.image.source="https://github.com/henrikandabusiness-jpg/infinitetalk" \
      org.opencontainers.image.title="infinitetalk-comfy"

EXPOSE 8189
ENTRYPOINT ["/workspace/scripts/boot.sh"]
