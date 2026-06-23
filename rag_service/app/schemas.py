from typing import List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    description: str = Field(
        ...,
        description="Free-text property listing description to find similar past listings for.",
    )


class SimilarListing(BaseModel):
    id: str = Field(..., description="Identifier of the retrieved past listing.")
    summary: str = Field(..., description="Compact summary of the retrieved listing.")
    property_type: Optional[str] = Field(None, description="e.g. apartment, house, office.")
    location: Optional[str] = Field(None, description="City or area of the listing.")
    price: Optional[str] = Field(None, description="Listed price as stored (string for flexibility).")
    rooms: Optional[int] = Field(None, description="Number of rooms when applicable.")
    size_sqm: Optional[int] = Field(None, description="Listing size in square meters when available.")
    features: Optional[str] = Field(None, description="Comma-separated key listing features.")
    similarity_score: Optional[float] = Field(
        None, description="Normalized similarity score from 0 to 1 (higher = more similar)."
    )


class QueryResponse(BaseModel):
    similar_listings: List[SimilarListing] = Field(
        default_factory=list, description="Top-k most similar past listings from the vector store."
    )
    insight: str = Field("", description="Short generated insight grounded in the retrieved listings.")


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "rag"
