"""
Train Option B multi-task model: room_type (8) + masked condition_score (5).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import create_dataloaders, load_class_maps
from model import MultiTaskEfficientNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def compute_loss(
    room_logits: torch.Tensor,
    condition_logits: torch.Tensor,
    room_target: torch.Tensor,
    condition_target: torch.Tensor,
    has_condition: torch.Tensor,
    cond_weight: float,
    room_criterion: nn.Module,
    cond_criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    loss_room = room_criterion(room_logits, room_target)
    if has_condition.any():
        loss_cond = cond_criterion(
            condition_logits[has_condition],
            condition_target[has_condition],
        )
    else:
        loss_cond = torch.tensor(0.0, device=room_logits.device)
    total = loss_room + cond_weight * loss_cond
    return total, loss_room, loss_cond


@torch.no_grad()
def evaluate(
    model: MultiTaskEfficientNet,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    cond_weight: float,
    room_criterion: nn.Module,
    cond_criterion: nn.Module,
) -> dict[str, float]:
    model.eval()
    room_preds: list[int] = []
    room_labels: list[int] = []
    cond_preds: list[int] = []
    cond_labels: list[int] = []
    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        images = batch["image"].to(device)
        room_target = batch["room_type_id"].to(device)
        condition_target = batch["condition_score_id"].to(device)
        has_condition = batch["has_condition"].to(device)

        room_logits, condition_logits = model(images)
        loss, _, _ = compute_loss(
            room_logits,
            condition_logits,
            room_target,
            condition_target,
            has_condition,
            cond_weight,
            room_criterion,
            cond_criterion,
        )
        total_loss += loss.item()
        num_batches += 1

        room_preds.extend(room_logits.argmax(dim=1).cpu().tolist())
        room_labels.extend(room_target.cpu().tolist())

        mask = has_condition.cpu().numpy()
        if mask.any():
            cond_preds.extend(condition_logits[has_condition].argmax(dim=1).cpu().tolist())
            cond_labels.extend(condition_target[has_condition].cpu().tolist())

    metrics: dict[str, float] = {
        "loss": total_loss / max(num_batches, 1),
        "room_accuracy": accuracy_score(room_labels, room_preds),
        "room_macro_f1": f1_score(room_labels, room_preds, average="macro"),
    }
    if cond_labels:
        metrics["condition_accuracy"] = accuracy_score(cond_labels, cond_preds)
        metrics["condition_macro_f1"] = f1_score(cond_labels, cond_preds, average="macro")
    else:
        metrics["condition_accuracy"] = float("nan")
        metrics["condition_macro_f1"] = float("nan")
    return metrics


def train_one_epoch(
    model: MultiTaskEfficientNet,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    cond_weight: float,
    room_criterion: nn.Module,
    cond_criterion: nn.Module,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_room = 0.0
    total_cond = 0.0
    num_batches = 0

    for batch in loader:
        images = batch["image"].to(device)
        room_target = batch["room_type_id"].to(device)
        condition_target = batch["condition_score_id"].to(device)
        has_condition = batch["has_condition"].to(device)

        optimizer.zero_grad()
        room_logits, condition_logits = model(images)
        loss, loss_room, loss_cond = compute_loss(
            room_logits,
            condition_logits,
            room_target,
            condition_target,
            has_condition,
            cond_weight,
            room_criterion,
            cond_criterion,
        )
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_room += loss_room.item()
        total_cond += loss_cond.item() if isinstance(loss_cond, torch.Tensor) else float(loss_cond)
        num_batches += 1

    n = max(num_batches, 1)
    return {
        "loss": total_loss / n,
        "room_loss": total_room / n,
        "condition_loss": total_cond / n,
    }


def save_checkpoint(
    path: Path,
    model: MultiTaskEfficientNet,
    class_maps: dict,
    epoch: int,
    metrics: dict[str, float],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "class_maps": class_maps,
            "metrics": metrics,
            "args": vars(args),
        },
        path,
    )


def write_report(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train(args: argparse.Namespace) -> None:
    project_root = args.project_root.resolve()
    train_manifest = args.train_manifest.resolve()
    val_manifest = args.val_manifest.resolve()
    class_maps_path = args.class_maps.resolve()
    output_dir = args.output_dir.resolve()
    checkpoints_dir = output_dir / "checkpoints"
    reports_dir = output_dir / "reports"

    class_maps = load_class_maps(class_maps_path)
    device = resolve_device(args.device)
    pin_memory = device.type == "cuda"
    set_seed(args.seed)

    train_loader, val_loader = create_dataloaders(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        project_root=project_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = MultiTaskEfficientNet(pretrained=True).to(device)
    if args.freeze_backbone_epochs > 0:
        model.freeze_backbone()

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    room_criterion = nn.CrossEntropyLoss()
    cond_criterion = nn.CrossEntropyLoss()

    best_val_room_acc = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    epoch_summaries: list[str] = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_backbone_epochs + 1 and args.freeze_backbone_epochs > 0:
            model.unfreeze_backbone()
            optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        train_metrics = train_one_epoch(
            model,
            train_loader,
            device,
            optimizer,
            args.cond_weight,
            room_criterion,
            cond_criterion,
        )
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            args.cond_weight,
            room_criterion,
            cond_criterion,
        )

        scheduler.step(val_metrics["room_accuracy"])

        summary = (
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_room_acc={val_metrics['room_accuracy']:.4f} | "
            f"val_room_f1={val_metrics['room_macro_f1']:.4f} | "
            f"val_cond_acc={val_metrics.get('condition_accuracy', float('nan')):.4f}"
        )
        print(summary, flush=True)
        epoch_summaries.append(summary)

        save_checkpoint(
            checkpoints_dir / "last.pt",
            model,
            class_maps,
            epoch,
            val_metrics,
            args,
        )

        if val_metrics["room_accuracy"] > best_val_room_acc:
            best_val_room_acc = val_metrics["room_accuracy"]
            best_epoch = epoch
            best_metrics = val_metrics.copy()
            save_checkpoint(
                checkpoints_dir / "best.pt",
                model,
                class_maps,
                epoch,
                val_metrics,
                args,
            )

    elapsed = time.time() - started
    report_lines = [
        "Train multitask report",
        f"project_root: {project_root.as_posix()}",
        f"train_manifest: {train_manifest.as_posix()}",
        f"val_manifest: {val_manifest.as_posix()}",
        f"class_maps: {class_maps_path.as_posix()}",
        f"device: {device}",
        f"epochs: {args.epochs}",
        f"batch_size: {args.batch_size}",
        f"lr: {args.lr}",
        f"cond_weight: {args.cond_weight}",
        f"seed: {args.seed}",
        f"freeze_backbone_epochs: {args.freeze_backbone_epochs}",
        f"elapsed_seconds: {elapsed:.1f}",
        "",
        f"best_epoch: {best_epoch}",
        f"best_val_room_accuracy: {best_val_room_acc:.4f}",
        f"best_val_room_macro_f1: {best_metrics.get('room_macro_f1', float('nan')):.4f}",
        f"best_val_condition_accuracy: {best_metrics.get('condition_accuracy', float('nan')):.4f}",
        f"best_val_condition_macro_f1: {best_metrics.get('condition_macro_f1', float('nan')):.4f}",
        f"best_val_loss: {best_metrics.get('loss', float('nan')):.4f}",
        "",
        "epoch_log:",
        *epoch_summaries,
    ]
    write_report(reports_dir / "train_report.txt", report_lines)

    print("Training completed.")
    print(f"Best epoch: {best_epoch} (val room acc: {best_val_room_acc:.4f})")
    print(f"Checkpoints: {(checkpoints_dir / 'best.pt').as_posix()}")
    print(f"Report: {(reports_dir / 'train_report.txt').as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Option B multi-task EfficientNet-B0.")
    default_root = Path(__file__).resolve().parents[1]
    default_training = default_root / "training"

    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=default_training / "manifests" / "train.csv",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        default=default_training / "manifests" / "val.csv",
    )
    parser.add_argument(
        "--class-maps",
        type=Path,
        default=default_training / "class_maps.json",
    )
    parser.add_argument("--output-dir", type=Path, default=default_training)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cond-weight", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
