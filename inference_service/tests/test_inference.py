"""Unit tests for the inference FastAPI layer."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.inference import (  # noqa: E402
    ImageDownloadTimeoutError,
    ImageNotFoundError,
    InvalidImageUrlError,
    fetch_image,
    resolve_local_image_path,
)
from app.main import app  # noqa: E402


@pytest.fixture
def client():
    with patch("app.main.inference.initialize_model"):
        with TestClient(app) as test_client:
            yield test_client


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "service": "inference"}


def test_missing_image_url_is_validation_error(client):
    res = client.post("/analyse", json={})
    assert res.status_code == 422


def test_analyse_returns_room_and_condition(client):
    with patch(
        "app.main.inference.analyse_image_url",
        return_value={"room_type": "bedroom", "condition_score": 4},
    ):
        res = client.post(
            "/analyse",
            json={"image_url": "https://example.com/photo.jpg"},
        )
    assert res.status_code == 200
    assert res.json() == {"room_type": "bedroom", "condition_score": 4}


def test_analyse_not_real_estate_null_condition(client):
    with patch(
        "app.main.inference.analyse_image_url",
        return_value={"room_type": "not_real_estate", "condition_score": None},
    ):
        res = client.post(
            "/analyse",
            json={"image_url": "https://example.com/photo.jpg"},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["room_type"] == "not_real_estate"
    assert body["condition_score"] is None


def test_analyse_invalid_url_returns_400(client):
    with patch(
        "app.main.inference.analyse_image_url",
        side_effect=InvalidImageUrlError("Remote image_url must use http or https with a host."),
    ):
        res = client.post("/analyse", json={"image_url": "ftp://example.com/a.jpg"})
    assert res.status_code == 400


def test_analyse_missing_local_image_returns_400(client):
    with patch(
        "app.main.inference.analyse_image_url",
        side_effect=ImageNotFoundError("Image not found: data/test/missing.jpg"),
    ):
        res = client.post(
            "/analyse",
            json={"image_url": "data/test/missing.jpg"},
        )
    assert res.status_code == 400


def test_resolve_local_image_path_accepts_backslashes():
    sample = (
        "data\\test\\balcony\\101875683484689_2895189700819926__002_906537565757628.jpg"
    )
    resolved = resolve_local_image_path(sample)
    assert resolved.is_file()
    image = fetch_image(sample)
    assert image.mode == "RGB"


def test_resolve_local_image_path_rejects_traversal():
    with pytest.raises(InvalidImageUrlError, match="must not contain"):
        resolve_local_image_path("data/../../../Windows/System32/config/sam")


def test_analyse_download_timeout_returns_504(client):
    with patch(
        "app.main.inference.analyse_image_url",
        side_effect=ImageDownloadTimeoutError("Image download timed out."),
    ):
        res = client.post(
            "/analyse",
            json={"image_url": "https://example.com/slow.jpg"},
        )
    assert res.status_code == 504
