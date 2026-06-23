"""Populate the ChromaDB vector store from data/listings.json.

Run once before starting the service (or whenever the dataset changes):

    cd rag_service
    python scripts/populate_chroma.py

The listing `description` is embedded; the remaining fields are stored as metadata so
the /query endpoint can return them alongside each match. The persist directory and
collection name come from config/settings.yml.
"""

import json
from pathlib import Path

import yaml

SERVICE_ROOT = Path(__file__).resolve().parents[1]


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else SERVICE_ROOT / path


def _load_settings() -> dict:
    with open(SERVICE_ROOT / "config" / "settings.yml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _to_metadata(listing: dict) -> dict:
    """Chroma metadata must be scalar; flatten the feature list and drop nulls."""
    meta = {
        "id": listing.get("id"),
        "summary": listing.get("summary"),
        "property_type": listing.get("property_type"),
        "location": listing.get("location"),
        "price": listing.get("price"),
        "rooms": listing.get("rooms"),
        "size_sqm": listing.get("size_sqm"),
        "features": ", ".join(listing.get("features", []) or []),
    }
    return {k: v for k, v in meta.items() if v is not None}


def main() -> None:
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    settings = _load_settings()
    vs_cfg = settings["vector_store"]
    persist_dir = _resolve(vs_cfg["persist_directory"])

    with open(SERVICE_ROOT / "data" / "listings.json", "r", encoding="utf-8") as f:
        listings = json.load(f)

    texts = [item["description"] for item in listings]
    metadatas = [_to_metadata(item) for item in listings]
    ids = [item["id"] for item in listings]

    embeddings = HuggingFaceEmbeddings(model_name=settings["embeddings"]["model"])

    # Recreate the collection from scratch so re-running is idempotent.
    store = Chroma(
        collection_name=vs_cfg["collection_name"],
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    try:
        store.delete_collection()
    except Exception:
        pass

    store = Chroma(
        collection_name=vs_cfg["collection_name"],
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    store.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    print(f"Populated '{vs_cfg['collection_name']}' with {len(ids)} listings at {persist_dir}")


if __name__ == "__main__":
    main()
