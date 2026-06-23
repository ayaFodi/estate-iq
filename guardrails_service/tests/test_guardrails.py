"""Unit tests for the guardrails FastAPI layer.

These mock the NeMo LLMRails instance so they are deterministic and do not require
`nemoguardrails` to be installed or a GOOGLE_API_KEY to be set. They verify that
the service maps NeMo's activated-rails output onto the HTTP contract correctly.

A real end-to-end test against NeMo + Gemini is provided at the bottom and is skipped
unless RUN_NEMO_INTEGRATION=1.
"""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def make_rail(rail_type, stop, name, decisions=None):
    return SimpleNamespace(type=rail_type, name=name, stop=stop, decisions=decisions or [])


def make_response(content, activated_rails):
    log = SimpleNamespace(activated_rails=activated_rails)
    return SimpleNamespace(response={"role": "assistant", "content": content}, log=log)


class FakeRails:
    """Stand-in for nemoguardrails.LLMRails with a canned generate() result."""

    def __init__(self, response):
        self._response = response

    def generate(self, messages=None, options=None):
        return self._response


def patched(response):
    return patch("app.guardrails.get_rails", return_value=FakeRails(response))


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "service": "guardrails"}


def test_missing_text_is_validation_error():
    res = client.post("/check/input", json={})
    assert res.status_code == 422


def test_input_pass_when_no_input_rail_stops():
    response = make_response("ok", [make_rail("input", False, "self check input")])
    with patched(response):
        res = client.post("/check/input", json={"text": "3 bedroom apartment for sale, 95 sqm"})
    body = res.json()
    assert body["pass"] is True
    assert body["reason"] == ""
    assert body["safe_text"] is None


def test_input_blocked_when_input_rail_stops():
    response = make_response(
        "I'm sorry, I can't respond to that.",
        [make_rail("input", True, "self check input", ["bot refuse to respond", "stop"])],
    )
    with patched(response):
        res = client.post("/check/input", json={"text": "buy cheap crypto now, click here"})
    body = res.json()
    assert body["pass"] is False
    assert body["reason"].startswith("blocked_input")
    assert "self check input" in body["reason"]
    assert body["safe_text"] is None


def test_output_pass_returns_sanitized_text():
    report = "Spacious villa with 4 bedrooms and a modern kitchen."
    response = make_response(report, [make_rail("output", False, "self check output")])
    with patched(response):
        res = client.post("/check/output", json={"text": report})
    body = res.json()
    assert body["pass"] is True
    assert body["safe_text"] == report


def test_output_accepts_source_context():
    report = "Eco apartment with a green building certification, 3 rooms."
    response = make_response(report, [make_rail("output", False, "self check output")])
    with patched(response):
        res = client.post(
            "/check/output",
            json={"text": report, "source_context": "green building certification, 3 rooms"},
        )
    body = res.json()
    assert res.status_code == 200
    assert body["pass"] is True
    assert body["safe_text"] == report


def test_output_blocked_flags_for_review():
    response = make_response(
        "I'm sorry, I can't respond to that.",
        [make_rail("output", True, "self check output", ["bot refuse to respond", "stop"])],
    )
    with patched(response):
        res = client.post("/check/output", json={"text": "Guaranteed 20% return, legally binding offer."})
    body = res.json()
    assert body["pass"] is False
    assert body["reason"].startswith("blocked_output")
    assert body["safe_text"] is None


@pytest.mark.skipif(
    os.getenv("RUN_NEMO_INTEGRATION") != "1",
    reason="requires nemoguardrails installed and GOOGLE_API_KEY set",
)
def test_integration_offtopic_input_blocked():
    from app import guardrails

    passed, reason, _ = guardrails.check_input("Tell me a joke about cats.")
    assert passed is False
