# Guardrails Service

Dual-endpoint FastAPI safety service built on **NeMo Guardrails**.

The rails use NeMo's `self check input` / `self check output` flows. An LLM acts as the
judge, driven by the prompts in [config/prompts.yml](config/prompts.yml) — these prompts
are **Prompt Engineering Surface #4**, a graded deliverable documented in
[PROMPT_ENGINEERING_LOG.md](PROMPT_ENGINEERING_LOG.md). The FastAPI layer
([app/guardrails.py](app/guardrails.py)) runs only the relevant rail category per endpoint
and maps NeMo's activated-rails result onto the HTTP contract.

## How it works

```mermaid
flowchart LR
  caller["n8n / caller"] -->|"POST /check/input"| api["FastAPI (app/main.py)"]
  api --> wrap["app/guardrails.py"]
  wrap -->|"generate(rails=['input'])"| nemo["NeMo LLMRails"]
  nemo -->|"self_check prompt"| llm["LLM judge (Gemini 2.5 Flash)"]
  llm -->|"Yes = block / No = allow"| nemo
  nemo -->|"activated_rails[].stop"| wrap
  wrap -->|"pass / reason / safe_text"| api
```

## Endpoints

See [CONTRACTS.md](CONTRACTS.md).

- `GET  /health` -> `{ "status": "ok", "service": "guardrails" }`
- `POST /check/input` -> runs input rails; allows English property listings only and blocks non-English, spam, off-topic, abusive, or jailbreak input.
- `POST /check/output` -> runs output rails on a generated report; blocks unsafe legal/financial claims. Returns the report as `safe_text` on pass, `null` on block (flagged for human review).

## LLM backend

Uses **Google Gemini** (`engine: google_genai`, `model: gemini-2.5-flash`). The service
reads `GOOGLE_API_KEY` from a `.env` file (loaded automatically on startup). To use
OpenAI or a local Ollama model instead, edit the `models` block in
[config/config.yml](config/config.yml) and set the matching API key.

Create a local `.env` file and fill in the key:

```bash
# from code/guardrails_service/
echo GOOGLE_API_KEY=your-gemini-api-key-here > .env
```

`.env` is git-ignored. Alternatively, set the variable in your shell session:

```bash
# Windows PowerShell
$env:GOOGLE_API_KEY = "<your-key>"
```

## Run locally

Use a dedicated virtual environment or Docker for this service. Do not install the RAG
service dependencies into the same Python environment, because NeMo Guardrails and the
RAG LangChain packages require different LangChain versions.

```bash
cd code/guardrails_service
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8001
```

Quick check (requires `GOOGLE_API_KEY` set):

```bash
curl -X POST http://localhost:8001/check/input \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"3 bedroom apartment for sale, 95 sqm, renovated kitchen.\"}"
```

## Test

```bash
cd code/guardrails_service
pip install -r requirements.txt
pytest -q
```

Unit tests mock the NeMo layer, so they run fast and need neither `nemoguardrails`
installed nor an API key. Live policy tests are skipped by default because they call
Gemini. To run the live input/output policy suite (10+ cases each):

```bash
# Windows PowerShell
$env:RUN_NEMO_INTEGRATION = "1"; pytest -q tests/test_guardrails_live_policy.py
```

## Docker

```bash
docker build -t guardrails-service .
docker run -p 8001:8001 -e GOOGLE_API_KEY=$env:GOOGLE_API_KEY guardrails-service
```

Pass `GOOGLE_API_KEY` into the container (as above). Never bake the key into the image
or commit it to the repo. The Docker image exposes a `/health` healthcheck.

## Project structure

```
guardrails_service/
├── app/
│   ├── __init__.py
│   ├── main.py        # FastAPI app + routes
│   ├── schemas.py     # Pydantic request/response models
│   └── guardrails.py  # NeMo LLMRails wrapper (lazy-loaded)
├── config/
│   ├── config.yml     # models + which rails are active
│   └── prompts.yml    # self_check input/output judge prompts (graded surface)
├── tests/
│   ├── test_guardrails.py
│   └── test_guardrails_live_policy.py
├── CONTRACTS.md       # HTTP contract for this service
├── PROMPT_ENGINEERING_LOG.md
├── Dockerfile
├── requirements.txt
└── README.md
```
