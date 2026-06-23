from pydantic import BaseModel, Field


class AnalyseRequest(BaseModel):
    image_url: str = Field(
        ...,
        description=(
            "HTTP(S) URL or project-relative path "
            "(e.g. data/train/balcony/photo.jpg)."
        ),
    )


class AnalyseResponse(BaseModel):
    room_type: str
    condition_score: int | None


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "inference"
