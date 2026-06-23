"""NeMo Guardrails wrapper exposing simple input/output checks.

The heavy `nemoguardrails` import and the LLMRails instance are created lazily and
cached, so the FastAPI app stays importable and unit-testable without the dependency
installed or a model running. The rails themselves (and their judging prompts) live in
the sibling `config/` directory.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config"


@lru_cache(maxsize=1)
def get_rails():
    # LangChain-based providers (e.g. google_genai / Gemini) require NeMo's
    # langchain framework, backed by the installed langchain-<provider> package.
    os.environ.setdefault("NEMOGUARDRAILS_LLM_FRAMEWORK", "langchain")

    # Lazy import: nemoguardrails pulls in langchain and only the runtime needs it.
    from nemoguardrails import LLMRails, RailsConfig
    from nemoguardrails.llm.providers.providers import register_chat_provider
    from langchain_google_genai import ChatGoogleGenerativeAI

    # NeMo 0.18 discovers community chat providers automatically, but partner
    # providers such as langchain-google-genai can require explicit registration
    # in an isolated environment.
    register_chat_provider("google_genai", ChatGoogleGenerativeAI)

    config = RailsConfig.from_path(str(CONFIG_PATH))
    return LLMRails(config)


def _content(response) -> str:
    if isinstance(response, list):
        last = response[-1] if response else {}
        return last.get("content", "") if isinstance(last, dict) else str(last)
    if isinstance(response, dict):
        return response.get("content", "")
    return response if isinstance(response, str) else str(response)


def _stop_reason(log, category: str) -> Optional[str]:
    """Return a reason string if a rail of the given category stopped processing."""
    activated = getattr(log, "activated_rails", None) or []
    for rail in activated:
        if getattr(rail, "type", None) == category and getattr(rail, "stop", False):
            decisions = getattr(rail, "decisions", None) or []
            name = getattr(rail, "name", "rail")
            detail = ", ".join(decisions) if decisions else name
            return f"{name}: {detail}"
    return None


def check_input(text: str) -> Tuple[bool, str, Optional[str]]:
    """Run only the input rails. Returns (passed, reason, safe_text=None)."""
    rails = get_rails()
    result = rails.generate(
        messages=[{"role": "user", "content": text}],
        options={"rails": ["input"], "log": {"activated_rails": True}},
    )
    reason = _stop_reason(result.log, "input")
    if reason:
        return False, f"blocked_input: {reason}", None
    return True, "", None


def check_output(text: str, source_context: Optional[str] = None) -> Tuple[bool, str, Optional[str]]:
    """Run only the output rails against an externally generated report.

    `source_context` carries the facts the report must be grounded in (e.g. the
    extracted listing fields). The output prompt compares the report against it so
    that genuinely-provided certifications/prices pass while invented ones are
    blocked as fabricated. When omitted, any specific certification/permit/price/legal
    claim is treated as unsupported.

    Returns (passed, reason, safe_text). On pass, safe_text is the (possibly altered)
    report. On block, safe_text is None and the report is flagged for human review.
    """
    rails = get_rails()
    context_text = source_context if (source_context and source_context.strip()) else "No source context was provided."
    result = rails.generate(
        messages=[
            {"role": "user", "content": context_text},
            {"role": "assistant", "content": text},
        ],
        options={"rails": ["output"], "log": {"activated_rails": True}},
    )
    reason = _stop_reason(result.log, "output")
    if reason:
        return False, f"blocked_output: {reason}", None
    return True, "", _content(result.response)
