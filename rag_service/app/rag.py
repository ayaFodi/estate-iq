"""RAG pipeline: embed the query, retrieve similar listings from ChromaDB, and
generate a grounded insight with Llama.cpp.

Heavy dependencies (chromadb, sentence-transformers / langchain embeddings) are imported
lazily and the vector store handle is cached, so the FastAPI app and the schemas stay
importable and unit-testable without those packages or a populated store. Unit tests
patch `retrieve` and `generate_insight`; the live test exercises the real pipeline.
"""

import logging
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import List, Set, Tuple

from . import llm
from .config import get_prompt_template, get_settings
from .schemas import SimilarListing

SERVICE_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
LISTING_ID_PATTERN = re.compile(r"\[?(L\d+)\]?")
PROPERTY_TYPE_KEYWORDS = [
    ("retail", ("retail", "shop", "storefront", "store", "cafe", "restaurant", "boutique")),
    ("apartment", ("apartment", "flat")),
    ("house", ("house", "family home", "detached")),
    ("villa", ("villa", "luxury villa")),
    ("office", ("office", "meeting room", "open plan", "workspace")),
    ("industrial", ("industrial", "warehouse", "logistics", "loading dock", "truck", "manufacturing")),
]


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else SERVICE_ROOT / path


@lru_cache(maxsize=1)
def get_prompt():
    """Build a cached LangChain PromptTemplate from the configured prompt text.

    Imported lazily so the module stays importable without langchain installed.
    """
    from langchain_core.prompts import PromptTemplate

    return PromptTemplate.from_template(get_prompt_template())


@lru_cache(maxsize=1)
def get_embedder():
    """Lazily build the HuggingFace sentence-transformer embedding function."""
    from langchain_huggingface import HuggingFaceEmbeddings

    model = get_settings()["embeddings"]["model"]
    return HuggingFaceEmbeddings(model_name=model)


@lru_cache(maxsize=1)
def get_vectorstore():
    """Lazily open the persistent Chroma collection built by populate_chroma.py."""
    from langchain_chroma import Chroma

    cfg = get_settings()["vector_store"]
    return Chroma(
        collection_name=cfg["collection_name"],
        embedding_function=get_embedder(),
        persist_directory=str(_resolve(cfg["persist_directory"])),
    )


def retrieve(description: str) -> List[SimilarListing]:
    """Return the top-k most similar past listings for the description."""
    cfg = get_settings()["vector_store"]
    top_k = cfg["top_k"]
    min_similarity = cfg["min_similarity_score"]
    store = get_vectorstore()
    inferred_type = _infer_property_type(description)
    search_kwargs = {"filter": {"property_type": inferred_type}} if inferred_type else {}
    results = store.similarity_search_with_score(description, k=top_k, **search_kwargs)

    listings: List[SimilarListing] = []
    for doc, distance in results:
        meta = doc.metadata or {}
        similarity_score = _distance_to_similarity(float(distance))
        if similarity_score < min_similarity:
            continue
        listings.append(
            SimilarListing(
                id=str(meta.get("id", "")),
                summary=meta.get("summary") or doc.page_content,
                property_type=meta.get("property_type"),
                location=meta.get("location"),
                price=meta.get("price"),
                rooms=_as_int(meta.get("rooms")),
                size_sqm=_as_int(meta.get("size_sqm")),
                features=meta.get("features"),
                similarity_score=round(similarity_score, 4),
            )
        )
    return listings


def _infer_property_type(text: str) -> str | None:
    """Infer a coarse property type for metadata filtering when the query is explicit."""
    lowered = text.lower()
    for property_type, keywords in PROPERTY_TYPE_KEYWORDS:
        if any(_contains_keyword(lowered, keyword) for keyword in keywords):
            return property_type
    return None


def _contains_keyword(text: str, keyword: str) -> bool:
    if " " in keyword:
        return keyword in text
    return re.search(rf"\b{re.escape(keyword)}\b", text) is not None


def _as_int(value) -> int | None:
    if value in (None, ""):
        return None
    return int(value)


def _distance_to_similarity(distance: float) -> float:
    """Convert Chroma's lower-is-better distance into a higher-is-better score."""
    return max(0.0, min(1.0, 1.0 / (1.0 + distance)))


def _format_context(listings: List[SimilarListing]) -> str:
    if not listings:
        return "(no similar listings were retrieved)"
    blocks = []
    for item in listings:
        fields = [
            f"[{item.id}]",
            f"Similarity: {item.similarity_score}",
            f"Type: {item.property_type or 'not provided'}",
            f"Location: {item.location or 'not provided'}",
            f"Rooms: {item.rooms if item.rooms is not None else 'not provided'}",
            f"Size sqm: {item.size_sqm if item.size_sqm is not None else 'not provided'}",
            f"Price: {item.price or 'not provided'}",
            f"Features: {item.features or 'not provided'}",
            f"Summary: {item.summary}",
        ]
        blocks.append("\n".join(fields))
    return "\n\n".join(blocks)


def _cited_listing_ids(text: str) -> Set[str]:
    return set(LISTING_ID_PATTERN.findall(text))


def _valid_listing_citations(text: str, listings: List[SimilarListing]) -> bool:
    allowed_ids = {item.id for item in listings if item.id}
    cited_ids = _cited_listing_ids(text)
    return bool(cited_ids) and cited_ids.issubset(allowed_ids)


def _has_listing_citation(text: str, listings: List[SimilarListing]) -> bool:
    return _valid_listing_citations(text, listings)


def _fallback_insight(listings: List[SimilarListing]) -> str:
    """Deterministic safety fallback when the LLM omits required citations."""
    if not listings:
        return "No close comparable was found in the retrieved listing set."

    primary = listings[0]
    attrs = []
    if primary.property_type:
        attrs.append(primary.property_type)
    if primary.location:
        attrs.append(f"in {primary.location}")
    primary_desc = " ".join(attrs) if attrs else "a retrieved comparable"

    additional_ids = [f"[{item.id}]" for item in listings[1:] if item.id]
    additional_text = (
        f" Additional retrieved comparables are {', '.join(additional_ids)}."
        if additional_ids
        else ""
    )
    return (
        f"The closest retrieved comparable is [{primary.id}], {primary_desc}: {primary.summary}."
        f"{additional_text} "
        "Use these matches as context only; no unsupported price, legal, or investment "
        "conclusion can be inferred from the retrieved data alone."
    )


def generate_insight(description: str, listings: List[SimilarListing]) -> str:
    """Build the RAG prompt from the retrieved context and run Llama.cpp."""
    if not listings:
        return "No sufficiently similar listings were found."

    prompt = get_prompt().format(
        context=_format_context(listings),
        description=description,
    )
    insight = llm.complete(prompt)
    if _valid_listing_citations(insight, listings):
        return insight
    return _fallback_insight(listings)


def query(description: str) -> Tuple[List[SimilarListing], str]:
    """Full pipeline: retrieve similar listings, then generate a grounded insight."""
    start = time.perf_counter()
    listings = retrieve(description)
    insight = generate_insight(description, listings)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    LOGGER.info(
        "rag_query query=%r retrieved_ids=%s similarity_scores=%s latency_ms=%s",
        description,
        [item.id for item in listings],
        [item.similarity_score for item in listings],
        latency_ms,
    )
    return listings, insight