FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PYTHONPATH=/app:/opt/Spark-TTS \
    BASE_MODEL_DIR=/app/models/Spark-TTS-0.5B \
    FINETUNED_MODEL_DIR=/app/models/khmer_sparktts/final \
    DATA_DIR=/app/data \
    HF_HOME=/app/models/hf_cache

# System dependencies for audio decoding, cloning Spark-TTS, and healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libsndfile1 \
        ffmpeg \
        sox \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Pin Spark-TTS to the exact commit validated in the notebook
RUN git clone https://github.com/SparkAudio/Spark-TTS.git /opt/Spark-TTS \
    && git -C /opt/Spark-TTS checkout --quiet 2f1ea9082400547242641f5271b6f941c9f439d1

WORKDIR /app

# ---------------- Serving Dependencies Stage ----------------
FROM base AS api-deps

COPY requirements.txt /app/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import torch, torchaudio; print('torch==' + torch.__version__.split('+')[0]); print('torchaudio==' + torchaudio.__version__.split('+')[0])" > /tmp/torch-constraints.txt \
    && PIP_NO_CACHE_DIR=0 pip install --retries 10 --timeout 60 -c /tmp/torch-constraints.txt -r /app/requirements.txt \
    && python -c "import torch, torchaudio, transformers, fastapi, einx, omegaconf, soundfile, librosa; from sparktts.models.bicodec import BiCodec; print('Serving deps OK:', torch.__version__, transformers.__version__)"

# ---------------- Serving API Stage ----------------
FROM api-deps AS api

COPY src /app/src
COPY scripts /app/scripts

RUN mkdir -p /app/models /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------- Optional Local Training Stage ----------------
FROM api-deps AS trainer

COPY requirements-train.txt /app/requirements-train.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_NO_CACHE_DIR=0 pip install --retries 10 --timeout 60 -c /tmp/torch-constraints.txt -r /app/requirements-train.txt \
    && python -c "import bitsandbytes, datasets, peft; print('Training deps OK:', bitsandbytes.__version__, datasets.__version__, peft.__version__)"

COPY src /app/src
COPY scripts /app/scripts

RUN mkdir -p /app/models /app/data
