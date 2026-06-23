# RAG Service

## Real Estate project (shared root venv)

This folder lives inside `RealEstate_project`. Use the **project root** `venv` and **root** `.env`:

```powershell
# From repo root (once)
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# Place GGUF model at rag_service/models/model.gguf (git-ignored)
# chroma_db/ should already be populated; if empty, run:
#   cd rag_service
#   ..\venv\Scripts\python.exe scripts\populate_chroma.py

# Start API on port 8002
.\rag_service\run.ps1
```

Health check: http://127.0.0.1:8002/health — Streamlit `app.py` is unchanged; run it separately.

On Windows, if `llama-cpp-python` fails to build:

```powershell
.\venv\Scripts\python.exe -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

---

Retrieval-Augmented Generation service for the AI Property Triage System (Service 1).
It receives a property description, retrieves the most similar past listings from a
**ChromaDB** vector store (HuggingFace sentence-transformer embeddings), and generates a
short, grounded **insight** using **Llama.cpp** with a local GGUF model.

The retrieval prompt is **Prompt Engineering Surface #3**, a graded deliverable
documented in [PROMPT_ENGINEERING_LOG.md](PROMPT_ENGINEERING_LOG.md).

## How it works

```mermaid
flowchart LR
  caller["n8n / caller"] -->|"POST /query {description}"| api["FastAPI (app/main.py)"]
  api --> rag["app/rag.py"]
  rag -->|embed query| emb["HuggingFace embeddings"]
  rag -->|"top-k search"| chroma["ChromaDB (chroma_db/)"]
  rag -->|"prompt + context"| llm["Llama.cpp (GGUF) app/llm.py"]
  llm --> api
  api -->|"{similar_listings, insight}"| caller
```

## Endpoints

See [CONTRACTS.md](CONTRACTS.md).

- `GET  /health` -> `{ "status": "ok", "service": "rag" }`
- `POST /query`  -> retrieves top-k similar listings with `summary` + `similarity_score`
  and returns a grounded insight.

### curl (Windows)

```powershell
curl -X POST http://127.0.0.1:8002/query ^
  -H "Content-Type: application/json" ^
  -d "{\"description\": \"3 bedroom apartment in Tel Aviv with a balcony and parking\"}"
```

## LLM backend

The official generator is **Llama.cpp** via `llama-cpp-python`, using a local **GGUF**
model. Default path: `models/model.gguf` (relative to this folder). Override with
`RAG_MODEL_PATH` in the root `.env`.

The model file is git-ignored (`*.gguf`) and must never be committed.

## Configuration

Defaults live in [config/settings.yml](config/settings.yml). Override via root `.env`:

| Variable | Meaning |
| --- | --- |
| `RAG_MODEL_PATH` | Path to the GGUF model file (relative to rag_service/ unless absolute). |
| `RAG_CHROMA_DIR` | Persistent ChromaDB directory. |
| `RAG_TOP_K` | Number of similar listings to retrieve. |
| `RAG_MIN_SIMILARITY_SCORE` | Minimum normalized similarity score before a match is accepted. |
| `RAG_TEMPERATURE` | Llama.cpp generation temperature. |
| `RAG_MAX_TOKENS` | Maximum generated tokens. |
| `RAG_N_CTX` | Llama.cpp context window. |
| `RAG_N_THREADS` | Optional Llama.cpp CPU thread count. |

## Test

From repo root (uses root venv):

```powershell
.\venv\Scripts\python.exe -m pytest rag_service\tests\test_rag.py -q
```

Unit tests mock retrieval and the Llama.cpp generator. Live tests:

```powershell
$env:RUN_RAG_INTEGRATION = "1"
.\venv\Scripts\python.exe -m pytest rag_service\tests\test_rag_live.py -q
```

Benchmark (optional):

```powershell
cd rag_service
..\venv\Scripts\python.exe scripts\benchmark.py
```

## Docker (optional deployment)

Local dev uses port **8002** (`run.ps1`). Docker uses `rag_service/requirements.txt` (not the root file).

```powershell
cd rag_service
docker build -t rag-service .
docker run -p 8002:8002 `
  -v ${PWD}/models:/app/models `
  -v ${PWD}/chroma_db:/app/chroma_db `
  rag-service
```

The GGUF model and Chroma store are mounted at runtime, not baked into the image.

## Project structure

```
rag_service/
├── app/
│   ├── main.py        # FastAPI app + routes
│   ├── schemas.py     # Pydantic request/response models
│   ├── config.py      # loads config/*.yml (cached)
│   ├── rag.py         # embeddings + Chroma retrieval + prompt assembly
│   └── llm.py         # Llama.cpp GGUF wrapper (lazy)
├── config/
│   ├── settings.yml
│   └── prompts.yml
├── data/listings.json
├── scripts/
│   ├── populate_chroma.py
│   └── benchmark.py
├── chroma_db/         # populated vector store
├── models/model.gguf  # local only (git-ignored)
├── run.ps1            # Start locally on port 8002 (root venv)
├── CONTRACTS.md
├── Dockerfile         # Container deploy
├── requirements.txt   # Docker only — local dev uses root requirements.txt
└── README.md
```
