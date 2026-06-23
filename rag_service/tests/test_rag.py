"""Unit tests for the RAG FastAPI layer.

These mock retrieval and the Llama.cpp generator so they are deterministic and require
neither chromadb / sentence-transformers / llama-cpp-python to be installed nor a GGUF
model or a populated vector store. They verify the HTTP contract and the prompt wiring.

A real end-to-end test against the actual pipeline lives in test_rag_live.py and is
skipped unless RUN_RAG_INTEGRATION=1.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import SimilarListing

client = TestClient(app)


SAMPLE = [
    SimilarListing(
        id="L001",
        summary="3 room apartment in Tel Aviv with balcony and parking.",
        property_type="apartment",
        location="Tel Aviv",
        price="2,150,000",
        rooms=3,
        size_sqm=78,
        features="balcony, parking",
        similarity_score=0.89,
    ),
    SimilarListing(
        id="L020",
        summary="4 room apartment in Givatayim with balcony and parking.",
        property_type="apartment",
        location="Givatayim",
        price="2,380,000",
        rooms=4,
        size_sqm=105,
        features="balcony, parking",
        similarity_score=0.83,
    ),
]


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "service": "rag"}


def test_missing_description_is_validation_error():
    res = client.post("/query", json={})
    assert res.status_code == 422


def test_query_returns_similar_listings_and_insight():
    with patch("app.rag.retrieve", return_value=SAMPLE), patch(
        "app.llm.complete", return_value="Comparable to [L001]; priced in line with the area."
    ):
        res = client.post("/query", json={"description": "3 room apartment in Tel Aviv with balcony"})
    body = res.json()
    assert res.status_code == 200
    assert [l["id"] for l in body["similar_listings"]] == ["L001", "L020"]
    assert body["similar_listings"][0]["location"] == "Tel Aviv"
    assert body["similar_listings"][0]["summary"] == "3 room apartment in Tel Aviv with balcony and parking."
    assert body["similar_listings"][0]["similarity_score"] == 0.89
    assert "[L001]" in body["insight"]


def test_insight_prompt_includes_retrieved_context():
    captured = {}

    def fake_complete(prompt: str) -> str:
        captured["prompt"] = prompt
        return "ok"

    with patch("app.rag.retrieve", return_value=SAMPLE), patch(
        "app.llm.complete", side_effect=fake_complete
    ):
        client.post("/query", json={"description": "apartment in Tel Aviv"})

    # The retrieved listing ids and the incoming description must reach the LLM prompt.
    assert "[L001]" in captured["prompt"]
    assert "[L020]" in captured["prompt"]
    assert "Summary: 3 room apartment in Tel Aviv with balcony and parking." in captured["prompt"]
    assert "Similarity: 0.89" in captured["prompt"]
    assert "apartment in Tel Aviv" in captured["prompt"]


def test_query_handles_no_matches():
    with patch("app.rag.retrieve", return_value=[]), patch(
        "app.llm.complete", return_value="No close comparable was found."
    ):
        res = client.post("/query", json={"description": "underwater cave for sale"})
    body = res.json()
    assert res.status_code == 200
    assert body["similar_listings"] == []
    assert body["insight"] == "No sufficiently similar listings were found."


def test_generated_insight_rejects_fabricated_citation():
    with patch("app.rag.retrieve", return_value=SAMPLE), patch(
        "app.llm.complete", return_value="This property is most similar to [L999]."
    ):
        res = client.post("/query", json={"description": "apartment in Tel Aviv"})
    body = res.json()
    assert res.status_code == 200
    assert "[L999]" not in body["insight"]
    assert "[L001]" in body["insight"]
