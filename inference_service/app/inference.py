"""
Image URL download, preprocessing, and CNN inference using training/checkpoints/best.pt.
"""

from __future__ import annotations

import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
import torch
from PIL import Image, UnidentifiedImageError

MAX_IMAGE_BYTES = 10 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 30

_service_dir = Path(__file__).resolve().parents[1]
_project_root = _service_dir.parent
_training_dir = _project_root / "training"

if str(_training_dir) not in sys.path:
    sys.path.insert(0, str(_training_dir))

from dataset import build_transforms  # noqa: E402
from evaluate import load_model_from_checkpoint  # noqa: E402
from model import MultiTaskEfficientNet, predict  # noqa: E402
from train_multitask import resolve_device  # noqa: E402


class InferenceConfigError(Exception):
    """Missing checkpoint or class maps on disk."""


class InvalidImageUrlError(Exception):
    """image_url is missing, invalid, or outside allowed locations."""


class ImageNotFoundError(Exception):
    """Local image path does not exist under the project root."""


class ImageDownloadError(Exception):
    """Could not download the image from the URL."""


class ImageDownloadTimeoutError(ImageDownloadError):
    """Image download timed out."""


class InvalidImageContentError(Exception):
    """Downloaded bytes are not a readable image."""


_model: MultiTaskEfficientNet | None = None
_class_maps: dict[str, Any] | None = None
_device: torch.device | None = None
_transform = build_transforms(train=False)


def _default_checkpoint() -> Path:
    return _project_root / "training" / "checkpoints" / "best.pt"


def _default_class_maps() -> Path:
    return _project_root / "training" / "class_maps.json"


def _is_remote_url(image_ref: str) -> bool:
    return urlparse(image_ref).scheme in ("http", "https")


def resolve_local_image_path(rel_path: str) -> Path:
    normalized = rel_path.strip().replace("\\", "/")
    if not normalized:
        raise InvalidImageUrlError("image_url must not be empty.")

    path = Path(normalized)
    if path.is_absolute():
        raise InvalidImageUrlError("Local image paths must be relative to the project root.")
    if ".." in path.parts:
        raise InvalidImageUrlError("Local image path must not contain '..'.")

    resolved = (_project_root / path).resolve()
    project_root = _project_root.resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise InvalidImageUrlError("Local image path must stay within the project root.") from exc

    if not resolved.is_file():
        raise ImageNotFoundError(f"Image not found: {rel_path.strip()}")
    return resolved


def fetch_remote_image(image_url: str) -> Image.Image:
    parsed = urlparse(image_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise InvalidImageUrlError("Remote image_url must use http or https with a host.")

    try:
        response = requests.get(image_url.strip(), timeout=DOWNLOAD_TIMEOUT_SECONDS, stream=True)
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise ImageDownloadTimeoutError("Image download timed out.") from exc
    except requests.exceptions.RequestException as exc:
        raise ImageDownloadError(f"Failed to download image: {exc}") from exc

    content = bytearray()
    for chunk in response.iter_content(chunk_size=65536):
        if not chunk:
            continue
        content.extend(chunk)
        if len(content) > MAX_IMAGE_BYTES:
            raise InvalidImageContentError("Image exceeds the 10 MB size limit.")

    try:
        return Image.open(BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageContentError("Downloaded content is not a valid image.") from exc


def fetch_local_image(rel_path: str) -> Image.Image:
    image_path = resolve_local_image_path(rel_path)
    try:
        with Image.open(image_path) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageContentError(f"File is not a valid image: {rel_path.strip()}") from exc


def fetch_image(image_ref: str) -> Image.Image:
    ref = image_ref.strip()
    if not ref:
        raise InvalidImageUrlError("image_url must not be empty.")
    if _is_remote_url(ref):
        return fetch_remote_image(ref)
    return fetch_local_image(ref)


def fetch_image_from_url(image_url: str) -> Image.Image:
    """Backward-compatible alias for fetch_image."""
    return fetch_image(image_url)


def load_inference_model(
    checkpoint_path: Path | None = None,
    class_maps_path: Path | None = None,
    device_arg: str | None = None,
) -> tuple[MultiTaskEfficientNet, dict[str, Any], torch.device]:
    checkpoint = (checkpoint_path or Path(os.getenv("INFERENCE_CHECKPOINT", _default_checkpoint()))).resolve()
    class_maps_file = (class_maps_path or Path(os.getenv("INFERENCE_CLASS_MAPS", _default_class_maps()))).resolve()
    device_name = (device_arg or os.getenv("INFERENCE_DEVICE", "auto")).strip()

    if not checkpoint.is_file():
        raise InferenceConfigError(f"Checkpoint not found: {checkpoint}")
    if not class_maps_file.is_file():
        raise InferenceConfigError(f"Class maps not found: {class_maps_file}")

    device = resolve_device(device_name)
    model, class_maps = load_model_from_checkpoint(checkpoint, class_maps_file, device)
    return model, class_maps, device


def initialize_model(
    checkpoint_path: Path | None = None,
    class_maps_path: Path | None = None,
    device_arg: str | None = None,
) -> None:
    global _model, _class_maps, _device
    _model, _class_maps, _device = load_inference_model(
        checkpoint_path=checkpoint_path,
        class_maps_path=class_maps_path,
        device_arg=device_arg,
    )


def analyse_image_url(image_url: str) -> dict[str, Any]:
    if _model is None or _class_maps is None or _device is None:
        raise RuntimeError("Inference model is not loaded.")

    image = fetch_image(image_url)
    tensor = _transform(image).to(_device)
    return predict(tensor, _model, _class_maps)
