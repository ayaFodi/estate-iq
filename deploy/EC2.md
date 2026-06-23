# EC2 deployment — Docker Hub + Docker Compose

Production target: **AWS EC2** (Ubuntu). Images are built locally, pushed to **Docker Hub**, and pulled on EC2. The GGUF model lives on the EC2 host at `/opt/models/` — it is **not** in Git, **not** in Docker Hub images, and **not** baked into the container.

## Overview

```mermaid
flowchart LR
  devMachine[Dev machine] -->|build tag push| dockerHub[Docker Hub]
  dockerHub -->|pull| ec2[EC2]
  ec2 --> volumes[Host volumes]
  volumes --> gguf["/opt/models/model.gguf"]
  volumes --> chroma[chroma_db]
  volumes --> ckpt[best.pt]
  volumes --> testData[data/test]
```

| Service | Port | Docker Hub image |
|---------|------|------------------|
| streamlit_app | 8501 | `${DOCKERHUB_USER}/realestate-streamlit:${IMAGE_TAG}` |
| guardrails_service | 8000 | `${DOCKERHUB_USER}/realestate-guardrails:${IMAGE_TAG}` |
| inference_service | 8001 | `${DOCKERHUB_USER}/realestate-inference:${IMAGE_TAG}` |
| rag_service | 8002 | `${DOCKERHUB_USER}/realestate-rag:${IMAGE_TAG}` |

---

## Phase A — Build and push (local machine)

### 1. Configure Docker Hub

Set in `.env`:

```bash
DOCKERHUB_USER=your_dockerhub_username
IMAGE_TAG=latest
```

### 2. Login and build

```bash
docker login

docker compose build
docker compose push
```

### Alternative: explicit build/tag/push commands

```bash
export DOCKERHUB_USER=your_dockerhub_username
export IMAGE_TAG=latest

docker build -f Dockerfile.streamlit -t ${DOCKERHUB_USER}/realestate-streamlit:${IMAGE_TAG} .
docker build -t ${DOCKERHUB_USER}/realestate-guardrails:${IMAGE_TAG} ./guardrails_service
docker build -f inference_service/Dockerfile -t ${DOCKERHUB_USER}/realestate-inference:${IMAGE_TAG} .
docker build -t ${DOCKERHUB_USER}/realestate-rag:${IMAGE_TAG} ./rag_service

docker push ${DOCKERHUB_USER}/realestate-streamlit:${IMAGE_TAG}
docker push ${DOCKERHUB_USER}/realestate-guardrails:${IMAGE_TAG}
docker push ${DOCKERHUB_USER}/realestate-inference:${IMAGE_TAG}
docker push ${DOCKERHUB_USER}/realestate-rag:${IMAGE_TAG}
```

---

## Phase B — Deploy on EC2

### Prerequisites

- Ubuntu 22.04 EC2 instance (≥16 GB RAM recommended for 7B CPU inference)
- Docker Engine + Compose plugin installed
- Security group ports open: **8501**, **8000**, **8001**, **8002**

### 1. Install Docker (Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo usermod -aG docker $USER
# Log out and back in so group membership applies
```

### 2. Clone the repo

```bash
git clone <your-repo-url> RealEstate_project
cd RealEstate_project
```

EC2 does **not** need to build images — only `docker-compose.prod.yml`, `.env`, and artifact paths for volume mounts.

### 3. Upload artifacts (not in Git or Docker Hub)

#### GGUF model (EC2 host path)

The RAG model is mounted from the EC2 filesystem at runtime:

```bash
sudo mkdir -p /opt/models
sudo chown $USER:$USER /opt/models
scp your-7b-model.gguf ubuntu@<EC2_IP>:/opt/models/model.gguf
```

Pre-flight check:

```bash
ls -lh /opt/models/model.gguf
```

How the mount works:

1. **Host file:** `/opt/models/model.gguf` on EC2
2. **Compose volume:** `${RAG_MODELS_HOST_PATH:-/opt/models}:/models:ro` maps the host directory into the container at `/models`
3. **Env var:** `RAG_MODEL_PATH=/models/model.gguf` tells `rag_service` where to load the GGUF inside the container

The model is never copied into the Docker image or pushed to Docker Hub.

#### Other required files (in repo paths on EC2)

| Artifact | Path on EC2 |
|----------|-------------|
| CNN checkpoint | `training/checkpoints/best.pt` |
| Class maps | `training/class_maps.json` (in Git) |
| Chroma DB | `rag_service/chroma_db/` |
| Test images | `data/test/` only (do **not** deploy `data/train/`) |

### 4. Configure environment

```bash
cp .env.example .env
```

Required EC2 `.env` variables:

| Variable | Example | Purpose |
|----------|---------|---------|
| `DOCKERHUB_USER` | `your_dockerhub_username` | Image namespace for prod compose |
| `IMAGE_TAG` | `latest` | Tag to pull |
| `GOOGLE_API_KEY` | `...` | guardrails_service |
| `GROQ_API_KEY` | `...` | streamlit_app chat |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | streamlit_app chat model |
| `LLM_PROVIDER` | `groq` | streamlit_app routing |
| `PERPLEXITY_API_KEY` | `...` | streamlit_app realtime (optional) |
| `PERPLEXITY_MODEL` | `sonar` | streamlit_app realtime |
| `N8N_WEBHOOK_URL` | `...` | streamlit_app listing webhook (optional) |
| `RAG_MODELS_HOST_PATH` | `/opt/models` | Host GGUF directory |
| `RAG_MODEL_PATH` | `/models/model.gguf` | Container path after mount |
| `RAG_N_CTX` | `8192` | RAG context window |
| `RAG_N_THREADS` | `4` | RAG CPU threads |
| `INFERENCE_DEVICE` | `cpu` | inference_service |

### 5. Pull and run (production compose)

```bash
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps
docker compose -f docker-compose.prod.yml logs -f rag_service
```

### 6. Health checks

| Service | Port | Command |
|---------|------|---------|
| streamlit_app | 8501 | `curl -f http://localhost:8501/_stcore/health` |
| guardrails_service | 8000 | `curl http://localhost:8000/health` |
| inference_service | 8001 | `curl http://localhost:8001/health` |
| rag_service | 8002 | `curl http://localhost:8002/health` |

Streamlit UI: open `http://<EC2_IP>:8501` in a browser.

### 7. POST smoke tests

```bash
curl -X POST http://localhost:8000/check/input \
  -H "Content-Type: application/json" \
  -d '{"text":"3 bedroom apartment for sale in Tel Aviv"}'

curl -X POST http://localhost:8001/analyse \
  -H "Content-Type: application/json" \
  -d '{"image_url":"data/test/balcony/101875683484689_2895189700819926__002_906537565757628.jpg"}'

curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{"description":"3 bedroom apartment in Tel Aviv with balcony and parking"}'
```

The first RAG `/query` after loading a 7B model on CPU may take 1–2 minutes.

Replace `localhost` with the EC2 public IP when testing from your machine.

---

## Local dev vs EC2

| | Local dev (`run.ps1`) | EC2 Docker |
|---|---|---|
| Images | N/A (native Python) | Pulled from Docker Hub |
| RAG model | `rag_service/models/model.gguf` (optional 1B) | `/opt/models/model.gguf` on host |
| `RAG_MODEL_PATH` | `models/model.gguf` (default) | `/models/model.gguf` |
| Compose mount | N/A | `${RAG_MODELS_HOST_PATH:-/opt/models}:/models:ro` |

### Optional: local Docker test (not production)

Use `docker-compose.yml` (build + run) on your dev machine. Override RAG mount in `.env`:

```bash
RAG_MODELS_HOST_PATH=./rag_service/models
RAG_MODEL_PATH=/models/model.gguf
```

---

## Troubleshooting

- **RAG `/query` fails with model not found** — verify `ls -lh /opt/models/model.gguf` and that `RAG_MODEL_PATH=/models/model.gguf` matches the filename inside the mount.
- **Inference `/analyse` fails on local paths** — ensure `data/test/` exists on the EC2 host and the path in the request is relative to the project root (e.g. `data/test/balcony/...jpg`).
- **Guardrails blocks everything** — check `GOOGLE_API_KEY` is set in `.env`.
- **Image pull fails** — verify `DOCKERHUB_USER` and `IMAGE_TAG` match what you pushed, and that images are public or EC2 is logged in with `docker login`.
