from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI

# Load secrets from the project root .env (shared with Streamlit, labeling, etc.).
_service_dir = Path(__file__).resolve().parents[1]
_project_root = _service_dir.parent
load_dotenv(_project_root / ".env")
# Legacy fallback if a local guardrails_service/.env still exists.
load_dotenv(_service_dir / ".env", override=False)

from . import guardrails
from .schemas import CheckRequest, CheckResponse, HealthResponse

app = FastAPI(title="Guardrails Service", version="1.0.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/check/input", response_model=CheckResponse)
def check_input(req: CheckRequest) -> CheckResponse:
    passed, reason, safe_text = guardrails.check_input(req.text)
    return CheckResponse(passed=passed, reason=reason, safe_text=safe_text)


@app.post("/check/output", response_model=CheckResponse)
def check_output(req: CheckRequest) -> CheckResponse:
    passed, reason, safe_text = guardrails.check_output(req.text, req.source_context)
    return CheckResponse(passed=passed, reason=reason, safe_text=safe_text)
