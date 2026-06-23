FROM python:3.11-slim

WORKDIR /app

# curl for healthcheck; libs for Pillow image decoding
RUN apt-get update && apt-get install -y --no-install-recommends curl libjpeg62-turbo zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY inference_service/requirements.txt ./inference_service/requirements.txt
# CPU-only torch keeps the image small (no CUDA wheels)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r inference_service/requirements.txt

COPY inference_service/app ./inference_service/app
COPY training/dataset.py training/evaluate.py training/model.py training/train_multitask.py ./training/
COPY training/class_maps.json ./training/class_maps.json

WORKDIR /app/inference_service

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl --fail http://localhost:8001/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
