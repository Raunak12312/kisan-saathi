# Kisan Saathi voice server: FastAPI + faster-whisper (CUDA) + Piper (CUDA).
# The CUDA runtime comes from pip wheels (nvidia-cublas/cudnn), so a slim
# Python base image is enough; the GPU driver is provided by the host.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /srv

COPY requirements.txt requirements-gpu.txt ./
# piper-tts pulls in the CPU build of onnxruntime; swap it for the CUDA 12 GPU
# build so the voices also run on the GPU (both use the module name onnxruntime).
RUN pip install -r requirements.txt -r requirements-gpu.txt \
 && pip uninstall -y onnxruntime \
 && pip install --force-reinstall --no-deps onnxruntime-gpu==1.26.0

# Let CTranslate2 find cuBLAS and cuDNN from the pip wheels.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib

COPY server ./server
COPY web ./web
COPY config ./config

RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8600
# "/" serves the static page, so the check works even when API_TOKEN is set.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8600/', timeout=4)"

CMD ["uvicorn", "server.main:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8600"]
