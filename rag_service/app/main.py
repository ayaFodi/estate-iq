from pathlib import Path
import logging

from dotenv import load_dotenv
from fastapi import FastAPI

# Load secrets from the project root .env (shared with other services).
_service_dir = Path(__file__).resolve().parents[1]
_project_root = _service_dir.parent
load_dotenv(_project_root / ".env")
# Legacy fallback if a local rag_service/.env still exists.
load_dotenv(_service_dir / ".env", override=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

from . import rag
from .schemas import HealthResponse, QueryRequest, QueryResponse

app = FastAPI(title="RAG Service", version="1.0.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    similar_listings, insight = rag.query(req.description)
    return QueryResponse(similar_listings=similar_listings, insight=insight)
