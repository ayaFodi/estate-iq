# AI Property Triage System — Technical Architecture

Presentation-ready architecture for the multi-layered, n8n-orchestrated multi-agent real-estate AI platform. Infrastructure is containerized on **AWS EC2 (Ubuntu)** with Docker Compose and Docker Hub images.

---

## 1. High-Level System Overview

Left-to-right flow: **User → Streamlit UI → n8n Orchestrator → EC2 Microservices → Data & LLMs → Business Outputs**.

```mermaid
flowchart LR
    subgraph L1 ["Layer 1 — User Interface (Streamlit :8501)"]
        TabChat["Tab 1: Conversational Assistant"]
        TabList["Tab 2: Listing Submission"]
    end

    subgraph L2 ["Layer 2 — n8n Orchestration"]
        Webhook["Webhook POST/JSON"]
        InGuard["Input Guardrails"]
        Gate{"Pass / Fail?"}
        Extract["Information Extractor"]
        Agent["AI Agent"]
        Writer["LLM Chain Report Writer"]
        OutGuard["Output Guardrails"]
        Route{"Residential / Commercial Router"}
    end

    subgraph L3 ["Layer 3 — AWS EC2 Microservices (Docker)"]
        GuardSvc["Guardrails Service :8000\nNeMo Guardrails + Colang"]
        ImgSvc["Image Analyzer :8001\nPyTorch EfficientNet-B0"]
        RagSvc["RAG Service :8002\nLangChain + ChromaDB + llama.cpp"]
    end

    subgraph L4 ["Layer 4 — Data & Knowledge"]
        Chroma["ChromaDB Vector Store"]
        GGUF["GGUF Model\n/opt/models (host mount)"]
        Artifacts["Checkpoints, test images,\nclass maps"]
    end

    subgraph LLM ["Hybrid LLM Strategy"]
        Gemini["Google Gemini 1.5 Flash\nExtraction, Agent, Reports"]
        Groq["Groq Llama-3.1-8B\nGeneral RE chat"]
        Perplexity["Perplexity Sonar\nReal-time RE queries"]
        Ollama["Ollama Llama 3\nLocal chat option"]
        LlamaCpp["llama.cpp GGUF\nLocal RAG inference"]
    end

    subgraph L5 ["Layer 5 — Business Outputs"]
        Brief["Structured Listing Brief"]
        Scores["Image Condition Scores 1–5"]
        Similar["Similar Listing Insights"]
        Files["Markdown / HTML / JSON"]
        LeadRoute["Automated Lead Routing"]
    end

    TabList -->|"Listing JSON + images"| Webhook
    Webhook --> InGuard
    InGuard -->|"HTTP /check/input"| GuardSvc
    InGuard --> Gate
    Gate -->|"Fail"| Reject["Reject Response + reason"]
    Gate -->|"Pass"| Extract
    Extract --> Gemini
    Extract --> Agent
    Agent --> Gemini
    Agent -->|"Parallel HTTP"| ImgSvc
    Agent -->|"Parallel HTTP"| RagSvc
    Agent --> Writer
    Writer --> Gemini
    Writer --> OutGuard
    OutGuard -->|"HTTP /check/output"| GuardSvc
    OutGuard --> Route
    Route --> L5

    RagSvc --> Chroma
    RagSvc --> LlamaCpp
    LlamaCpp --> GGUF
    ImgSvc --> Artifacts
    RagSvc --> Similar
    ImgSvc --> Scores
    Route --> Brief
    Route --> Files
    Route --> LeadRoute

    TabChat -->|"User query"| Classify["Query Classifier"]
    Classify --> Groq
    Classify --> Perplexity
    Classify --> Ollama
    Classify --> Refusal["Safe refusal\n(off-topic / legal / injection)"]
```

---

## 2. Layer 1 — Conversational Assistant Flow

The chat tab uses a **layered classification pipeline** before any answer is generated. Guardrails concepts apply to listing workflows; chat routing uses Llama-based classification (Groq/Ollama).

```mermaid
flowchart LR
    User["User"] --> UI["Streamlit Chat UI"]
    UI --> Classifier["Llama-based Query Classifier"]

    Classifier -->|"General Real Estate"| GroqPath["Groq\nLlama-3.1-8B-Instant"]
    Classifier -->|"Real-time / market data"| PerpPath["Perplexity Sonar"]
    Classifier -->|"Off-topic / prompt injection / legal"| Refuse["Fixed refusal message\n(no LLM call)"]

    GroqPath --> Answer["Assistant reply"]
    PerpPath --> Answer
    Refuse --> Answer
    Answer --> UI
    UI --> User
```

| Route | Trigger | Backend |
|-------|---------|---------|
| General Real Estate | Domain Q&A without live web data | Groq (or Ollama locally) |
| Real-time RE | Current prices, trends, news | Perplexity Sonar |
| Refusal | Off-topic, injection, legal advice | Static safe message |

---

## 3. Layer 2 — Listing Triage Orchestration (n8n)

Stateful, asynchronous orchestration with deterministic gates and parallel microservice calls.

```mermaid
flowchart TB
    Start["POST Webhook\nagent, description, images, question"] --> IG["Input Guardrails\nGuardrails :8000"]

    IG --> IF{"Pass?"}
    IF -->|"No"| Reject["Reject + reason\n→ Streamlit UI"]
    IF -->|"Yes"| IE["Information Extractor\nGemini 1.5 Flash → JSON schema"]

    IE --> AA["AI Agent\nGemini 1.5 Flash\nTool selection + enrichment"]

    AA --> Parallel["Parallel HTTP calls"]
    Parallel --> CV["Image Analyzer :8001\nroom type + condition 1–5"]
    Parallel --> RAG["RAG Service :8002\ntop-3 similar + insight"]

    AA --> RW["Report Writer\nGemini 1.5 Flash\nListing brief synthesis"]
    CV --> RW
    RAG --> RW

    RW --> OG["Output Guardrails\nGuardrails :8000 /check/output"]
    OG --> IF2{"Pass?"}
    IF2 -->|"No"| Block["Block + flag for review"]
    IF2 -->|"Yes"| Router{"Property type?"}

    Router -->|"Residential"| ResOut["Residential workflow"]
    Router -->|"Commercial"| ComOut["Commercial workflow"]

    ResOut --> Final["JSON response\n→ Streamlit report cards"]
    ComOut --> Final
```

---

## 4. Layer 3 — EC2 Microservices Detail

| Service | Port | Stack | Responsibility |
|---------|------|-------|----------------|
| **Guardrails Service** | 8000 | FastAPI, NeMo Guardrails, Colang | `/check/input`, `/check/output` — safety & topical boundaries |
| **Image Analyzer** | 8001 | FastAPI, PyTorch, EfficientNet-B0 | Room-type labels + condition score (1–5) from property photos |
| **RAG Service** | 8002 | FastAPI, LangChain, Sentence Transformers, ChromaDB, llama.cpp | Semantic search + localized GGUF inference; top-3 similar listings |
| **Streamlit App** | 8501 | Streamlit | Dual-tab UI — chat + listing submission |

```mermaid
flowchart LR
    subgraph EC2 ["AWS EC2 — Docker Compose"]
        ST["streamlit_app :8501"]
        G["guardrails_service :8000"]
        I["inference_service :8001"]
        R["rag_service :8002"]
    end

    Hub["Docker Hub\nrealestate-* images"] -->|"pull"| EC2

    VolModels["Host: /opt/models/model.gguf"] -->|"volume ro"| R
    VolChroma["Host: rag_service/chroma_db"] --> R
    VolCkpt["Host: training/checkpoints/best.pt"] --> I
    VolTest["Host: data/test"] --> I

    ST -->|"Webhook POST"| N8N["n8n Orchestrator"]
    N8N --> G
    N8N --> I
    N8N --> R
```

---

## 5. Hybrid LLM Integration Strategy

| Category | Model | Type | Primary roles |
|----------|-------|------|----------------|
| External | Google Gemini 1.5 Flash | Multimodal LLM | Extraction, agentic logic, tool selection, report writing |
| External | Groq Llama-3.1-8B-Instant | LLM | General real-estate conversational answers |
| External | Perplexity Sonar | Search LLM | Real-time market / trend queries |
| Local | Ollama (Llama 3) | LLM | Optional local conversational assistant |
| Local | llama.cpp (GGUF on EC2) | Inference engine | RAG generation — **not in Git or Docker image** |

```mermaid
flowchart TB
    subgraph External ["External Providers — API"]
        G["Gemini 1.5 Flash\nn8n extraction + agent + reports"]
        GQ["Groq Llama-3.1\nStreamlit chat"]
        P["Perplexity Sonar\nStreamlit realtime chat"]
    end

    subgraph Local ["Local / EC2-hosted"]
        O["Ollama Llama 3\nDev / optional chat"]
        L["llama.cpp GGUF\nRAG on EC2 /opt/models"]
    end

    N8N["n8n"] --> G
    UI["Streamlit"] --> GQ
    UI --> P
    UI --> O
    RAG["RAG Service"] --> L
```

---

## 6. Layer 5 — Final System Outputs

Delivered to users via Streamlit report cards and downstream workflows:

| Output | Source |
|--------|--------|
| Structured listing brief | Gemini report writer + n8n |
| Property metrics (type, location, price, rooms) | Information extractor |
| Key features & certifications | Extracted schema |
| Image condition summary | Image Analyzer (EfficientNet) |
| Similar listing summary | RAG Service (ChromaDB + GGUF) |
| Listing question answer | RAG + agent synthesis |
| Automated routing | Residential / Commercial router |
| Multi-format exports | Markdown, HTML, JSON (downstream) |

---

## 7. Security & Infrastructure Checklist

| Control | Implementation |
|---------|----------------|
| Containerization | Docker on AWS EC2 (Ubuntu); images via Docker Hub |
| Network | Security groups — restrict ports to n8n IP + developer IP |
| Transport | HTTPS (TLS) on public API endpoints |
| Secrets | Environment variables / AWS Secrets Manager — **never in Git** |
| Rate limiting | Public-facing endpoints |
| Validation | NeMo Guardrails on all listing inputs and outputs |
| Model artifacts | GGUF mounted from `/opt/models` — not baked into images |
| Repository hygiene | No secrets or large models in version control |

---

## 8. End-to-End Data Flow Summary

1. **Listing path:** Streamlit form → n8n webhook → guardrails → Gemini extraction/agent → **parallel** calls to Image Analyzer + RAG → report writer → output guardrails → router → JSON → Streamlit analysis cards.

2. **Chat path:** Streamlit chat → query classifier → Groq / Perplexity / refusal → inline assistant bubbles.

3. **Intelligence mix:** High-reasoning tasks use **external Gemini**; cost-sensitive RAG uses **local GGUF**; vision uses **local PyTorch**; safety uses **NeMo Guardrails** throughout the listing pipeline.

4. **Deployment:** Build images locally → push to Docker Hub → EC2 pulls `docker-compose.prod.yml` → mount ChromaDB, checkpoints, test images, and GGUF from host paths.

---

*Diagrams render in GitHub, VS Code, and most Markdown viewers with Mermaid support. For slides, export from [Mermaid Live Editor](https://mermaid.live) or paste into draw.io.*
