from typing import Optional

from pydantic import BaseModel, Field


class CheckRequest(BaseModel):
    text: str = Field(..., description="Text to validate (input listing or generated output).")
    source_context: Optional[str] = Field(
        None,
        description=(
            "Output rail only: the source facts the report must be grounded in "
            "(e.g. JSON of extracted fields). Used to detect fabricated claims. "
            "Ignored by the input rail."
        ),
    )


class CheckResponse(BaseModel):
    passed: bool = Field(..., serialization_alias="pass", description="Whether the text passes the rail.")
    reason: str = Field("", description="Empty when passed; otherwise 'code: detail'.")
    safe_text: Optional[str] = Field(
        None, description="Sanitized text for the output rail; null for the input rail."
    )

    model_config = {"populate_by_name": True}


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "guardrails"
