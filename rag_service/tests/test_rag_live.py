"""Live end-to-end test for the RAG pipeline.

Skipped by default. It requires the real dependencies installed, a populated Chroma
store (run scripts/populate_chroma.py first), and a GGUF model configured in
config/settings.yml. Enable it with:

    # Windows PowerShell
    $env:RUN_RAG_INTEGRATION = "1"; pytest -q tests/test_rag_live.py
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_RAG_INTEGRATION") != "1",
    reason="requires populated Chroma store + GGUF model; set RUN_RAG_INTEGRATION=1",
)


def test_retrieval_finds_relevant_apartment():
    from app import rag

    results = rag.retrieve("3 bedroom apartment in Tel Aviv with a balcony and parking")
    assert results, "expected at least one similar listing"
    assert all(r.id for r in results)
    # The most relevant comparable should be an apartment.
    assert results[0].property_type == "apartment"


def test_query_generates_grounded_insight():
    from app import rag

    listings, insight = rag.query("Office space for lease in Tel Aviv, open plan, 120 sqm")
    assert listings
    assert isinstance(insight, str) and insight.strip()
    # The insight should reference at least one retrieved listing id (citation rule).
    assert any(item.id in insight for item in listings)
