"""
PyTorch Dataset for Option B multi-task training from manifest CSVs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_class_maps(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def parse_has_condition(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def build_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class ManifestDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        project_root: Path,
        transform: transforms.Compose,
        return_metadata: bool = False,
    ) -> None:
        self.project_root = project_root.resolve()
        self.transform = transform
        self.return_metadata = return_metadata
        self.df = pd.read_csv(manifest_path)

        required = {
            "image_path",
            "room_type_id",
            "condition_score_id",
            "has_condition",
        }
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | bool]:
        row = self.df.iloc[index]
        rel_path = str(row["image_path"]).replace("\\", "/")
        image_path = self.project_root / rel_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        room_type_id = int(row["room_type_id"])
        has_condition = parse_has_condition(row["has_condition"])
        if has_condition:
            condition_score_id = int(row["condition_score_id"])
        else:
            condition_score_id = -1

        tensor_image = self.transform(image)
        item: dict = {
            "image": tensor_image,
            "room_type_id": torch.tensor(room_type_id, dtype=torch.long),
            "condition_score_id": torch.tensor(condition_score_id, dtype=torch.long),
            "has_condition": has_condition,
        }
        if self.return_metadata:
            cond_raw = row.get("condition_score", "")
            cond_text = "" if pd.isna(cond_raw) else str(cond_raw).strip()
            item["image_path"] = rel_path
            item["room_type"] = str(row.get("room_type", "")).strip()
            item["condition_score"] = cond_text
        return item


def collate_batch(batch: list[dict]) -> dict[str, torch.Tensor]:
    images = torch.stack([item["image"] for item in batch])
    room_type_id = torch.stack([item["room_type_id"] for item in batch])
    condition_score_id = torch.stack([item["condition_score_id"] for item in batch])
    has_condition = torch.tensor([item["has_condition"] for item in batch], dtype=torch.bool)
    return {
        "image": images,
        "room_type_id": room_type_id,
        "condition_score_id": condition_score_id,
        "has_condition": has_condition,
    }


def create_dataloaders(
    train_manifest: Path,
    val_manifest: Path,
    project_root: Path,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader]:
    train_ds = ManifestDataset(
        train_manifest, project_root, build_transforms(train=True)
    )
    val_ds = ManifestDataset(val_manifest, project_root, build_transforms(train=False))

    loader_kwargs: dict = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_batch,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def collate_eval_batch(batch: list[dict]) -> dict:
    base = collate_batch(batch)
    base["image_path"] = [item["image_path"] for item in batch]
    base["room_type"] = [item["room_type"] for item in batch]
    base["condition_score"] = [item["condition_score"] for item in batch]
    return base


def create_test_dataloader(
    test_manifest: Path,
    project_root: Path,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    test_ds = ManifestDataset(
        test_manifest,
        project_root,
        build_transforms(train=False),
        return_metadata=True,
    )
    loader_kwargs: dict = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_eval_batch,
        "pin_memory": pin_memory,
        "shuffle": False,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    return DataLoader(test_ds, **loader_kwargs)
