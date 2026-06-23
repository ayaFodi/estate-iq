# Estate IQ — Real Estate AI Platform

Streamlit UI and FastAPI microservices for property listing triage, conversational assistance, image analysis, RAG insights, and LLM guardrails. Production workflows are orchestrated with **n8n** and deployed on **AWS EC2** via Docker.

![Listing analysis](demo_images/listing_output_1.png)

## Features

- **Chat assistant** — LLM-routed Q&A (Groq/Ollama) with optional Perplexity for live market questions
- **Listing submission** — JSON intake and n8n webhook integration with structured analysis reports
- **Guardrails** — NeMo Guardrails + Gemini input/output safety checks
- **Image inference** — EfficientNet room-type and condition scoring
- **RAG** — Chroma retrieval with local GGUF generation

## Quick start

**Prerequisites:** Python 3.11+, API keys (see [.env.example](.env.example))

```powershell
git clone https://github.com/YOUR_USER/RealEstate_project.git
cd RealEstate_project

copy .env.example .env
# Edit .env with your keys — never commit .env

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

### Optional sidecars

```powershell
.\guardrails_service\run.ps1    # http://127.0.0.1:8000
.\inference_service\run.ps1     # http://127.0.0.1:8001
.\rag_service\run.ps1           # http://127.0.0.1:8002
```

| Service | Port | Role |
|---------|------|------|
| Streamlit | 8501 | Web UI |
| guardrails_service | 8000 | Safety checks |
| inference_service | 8001 | Image analysis |
| rag_service | 8002 | Similar listings + insights |

## Project structure

```
├── app.py                  # Streamlit UI
├── demo_images/            # UI & workflow screenshots (in Git)
├── guardrails_service/     # FastAPI :8000
├── inference_service/      # FastAPI :8001
├── rag_service/            # FastAPI :8002
├── labeling/               # Gemini condition-labeling pipeline
├── training/               # CNN train/evaluate scripts
├── deploy/                 # Architecture docs + EC2 runbook
├── docker-compose.yml      # Build & push images
└── docker-compose.prod.yml # EC2 pull-only
```

## Artifacts not in Git

Download, train, or mount these locally / on EC2:

| Artifact | Location | Purpose |
|----------|----------|---------|
| `best.pt` | `training/checkpoints/` | CNN weights for inference |
| `model.gguf` | `rag_service/models/` or `/opt/models/` on EC2 | Local LLM for RAG |
| Training images | `data/train/`, `data/test/` | Full datasets |
| Chroma index | `rag_service/chroma_db/` | Rebuild with `rag_service/scripts/populate_chroma.py` |

Sample screenshots for demos live in **`demo_images/`** and are included in the repository.

## Environment variables

Copy [.env.example](.env.example) to `.env`. Key variables:

| Variable | Description |
|----------|-------------|
| `LLM_PROVIDER` | `groq` or `ollama` |
| `GROQ_API_KEY` | Groq API key (chat + routing) |
| `PERPLEXITY_API_KEY` | Optional live web answers |
| `N8N_WEBHOOK_URL` | Listing submission webhook |
| `GOOGLE_API_KEY` | Gemini (guardrails + labeling) |
| `DOCKERHUB_USER` / `IMAGE_TAG` | Docker Hub image names |

Service-specific details: [guardrails_service/README.md](guardrails_service/README.md), [inference_service/README.md](inference_service/README.md), [rag_service/README.md](rag_service/README.md), [labeling/README.md](labeling/README.md), [training/README.md](training/README.md).

## Docker / EC2

```bash
docker login
docker compose build && docker compose push

# On EC2:
cp .env.example .env
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
```

GGUF weights and `best.pt` are mounted from the host — not baked into images or Git.

- Architecture: [deploy/ARCHITECTURE.md](deploy/ARCHITECTURE.md)
- EC2 runbook: [deploy/EC2.md](deploy/EC2.md)

## Training & labeling

- **Label images:** [labeling/README.md](labeling/README.md) — Gemini + LangGraph condition labeling
- **Train CNN:** [training/README.md](training/README.md) — prepare manifests → train → evaluate → `best.pt`

## Chat routing

Messages are classified at temperature 0 into `REAL_ESTATE`, `REAL_ESTATE_REALTIME`, `OFF_TOPIC`, or `PROMPT_INJECTION` before any answer is generated. Off-topic and injection attempts receive a fixed refusal without calling the chat model.

## Demo screenshots

| File | Description |
|------|-------------|
| `general_question.png` | General real-estate chat |
| `real_time_question.png` | Perplexity-backed live question |
| `jelbreake_question.png` | Jailbreak / off-topic refusal |
| `listing_input.png` | Listing submission form |
| `listing_output_1.png`, `listing_output_2.png` | n8n analysis report |
| `n8n_1.png`, `n8n_2.png` | n8n workflow |
