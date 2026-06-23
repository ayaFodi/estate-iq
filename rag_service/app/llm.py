"""Llama.cpp (GGUF) text generator for the RAG insight.

Llama.cpp is the official generator for this service (per the project spec). The heavy
`llama-cpp-python` import and the model load happen lazily and are cached, so the FastAPI
app stays importable and unit-testable without the GGUF file present or the dependency
installed. The model path and parameters come from config/settings.yml.
"""

from functools import lru_cache
from pathlib import Path

from .config import get_settings

SERVICE_ROOT = Path(__file__).resolve().parents[1]


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else SERVICE_ROOT / path


@lru_cache(maxsize=1)
def get_llm():
    """Lazily build and cache the Llama.cpp model from settings."""
    from langchain_community.llms import LlamaCpp

    cfg = get_settings()["llm"]
    model_path = _resolve(cfg["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(
            f"GGUF model not found at {model_path}. Download a GGUF model and set "
            f"llm.model_path in config/settings.yml (the file is git-ignored)."
        )

    kwargs = dict(
        model_path=str(model_path),
        n_ctx=cfg.get("n_ctx", 4096),
        max_tokens=cfg.get("max_tokens", 512),
        temperature=cfg.get("temperature", 0.2),
        verbose=False,
    )
    if cfg.get("n_threads"):
        kwargs["n_threads"] = cfg["n_threads"]
    return LlamaCpp(**kwargs)


@lru_cache(maxsize=1)
def get_chain():
    """Build a cached LCEL chain: the Llama.cpp model piped into a string parser.

    Keeping the parser in the chain makes the text-only contract explicit; the
    citation validation and grounded fallback stay in app/rag.py by design.
    """
    from langchain_core.output_parsers import StrOutputParser

    return get_llm() | StrOutputParser()


def complete(prompt: str) -> str:
    """Generate a completion for the prompt via the Llama.cpp LCEL chain."""
    return get_chain().invoke(prompt).strip()