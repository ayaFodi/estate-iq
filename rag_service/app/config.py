"""Centralised loading of the YAML config files in config/.

Both files are read once and cached. Keeping this separate lets the LLM and RAG
modules share settings without re-reading the disk and keeps tests easy to patch.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _env_int(name: str):
    value = os.getenv(name)
    return int(value) if value not in (None, "") else None


def _env_float(name: str):
    value = os.getenv(name)
    return float(value) if value not in (None, "") else None


def _apply_env_overrides(settings: Dict[str, Any]) -> Dict[str, Any]:
    vector_store = settings["vector_store"]
    llm = settings["llm"]

    vector_store["persist_directory"] = os.getenv("RAG_CHROMA_DIR", vector_store["persist_directory"])
    top_k = _env_int("RAG_TOP_K")
    min_similarity = _env_float("RAG_MIN_SIMILARITY_SCORE")
    vector_store["top_k"] = top_k if top_k is not None else vector_store["top_k"]
    vector_store["min_similarity_score"] = (
        min_similarity if min_similarity is not None else vector_store["min_similarity_score"]
    )

    llm["model_path"] = os.getenv("RAG_MODEL_PATH", llm["model_path"])
    n_ctx = _env_int("RAG_N_CTX")
    max_tokens = _env_int("RAG_MAX_TOKENS")
    temperature = _env_float("RAG_TEMPERATURE")
    n_threads = _env_int("RAG_N_THREADS")
    llm["n_ctx"] = n_ctx if n_ctx is not None else llm["n_ctx"]
    llm["max_tokens"] = max_tokens if max_tokens is not None else llm["max_tokens"]
    llm["temperature"] = temperature if temperature is not None else llm["temperature"]
    llm["n_threads"] = n_threads if n_threads is not None else llm.get("n_threads")

    return settings


@lru_cache(maxsize=1)
def get_settings() -> Dict[str, Any]:
    with open(CONFIG_DIR / "settings.yml", "r", encoding="utf-8") as f:
        return _apply_env_overrides(yaml.safe_load(f))


@lru_cache(maxsize=1)
def get_prompt_template() -> str:
    with open(CONFIG_DIR / "prompts.yml", "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)
    return prompts["rag_insight"]["template"]
