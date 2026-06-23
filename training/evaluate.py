"""
Evaluate Option B multi-task model on test.csv manifest.
"""

from __future__ import annotations

import argparse
import pathlib

from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score

from dataset import create_test_dataloader, load_class_maps
from model import MultiTaskEfficientNet
from train_multitask import compute_loss, resolve_device


def load_model_from_checkpoint(
    checkpoint_path: Path,
    class_maps_path: Path,
    device: torch.device,
) -> tuple[MultiTaskEfficientNet, dict]:
    pathlib.WindowsPath = pathlib.PosixPath
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_maps = checkpoint.get("class_maps") or load_class_maps(class_maps_path)

    model = MultiTaskEfficientNet(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_maps


def condition_score_from_id(class_maps: dict, cond_id: int) -> int:
    scores = class_maps["condition_scores"]
    return int(scores[cond_id])


@torch.no_grad()
def run_evaluation(
    model: MultiTaskEfficientNet,
    loader: torch.utils.data.DataLoader,
    class_maps: dict,
    device: torch.device,
    cond_weight: float,
) -> tuple[dict[str, float], list[dict[str, str]], str]:
    not_real_estate_id = int(class_maps["not_real_estate_room_type_id"])
    room_types = class_maps["room_types"]
    room_criterion = nn.CrossEntropyLoss()
    cond_criterion = nn.CrossEntropyLoss()

    room_preds: list[int] = []
    room_labels: list[int] = []
    cond_preds: list[int] = []
    cond_labels: list[int] = []
    prediction_rows: list[dict[str, str]] = []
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

        pred_room_ids = room_logits.argmax(dim=1).cpu()
        pred_cond_ids = condition_logits.argmax(dim=1).cpu()
        room_target_cpu = room_target.cpu()
        has_condition_cpu = has_condition.cpu()

        for i in range(len(pred_room_ids)):
            room_id = int(pred_room_ids[i].item())
            true_room_id = int(room_target_cpu[i].item())
            room_preds.append(room_id)
            room_labels.append(true_room_id)

            true_room_type = batch["room_type"][i]
            true_cond_text = batch["condition_score"][i]
            pred_room_type = room_types[room_id]

            if room_id == not_real_estate_id:
                pred_cond_text = ""
            else:
                pred_cond_id = int(pred_cond_ids[i].item())
                pred_cond_text = str(condition_score_from_id(class_maps, pred_cond_id))

            prediction_rows.append(
                {
                    "image_path": batch["image_path"][i],
                    "true_room_type": true_room_type,
                    "pred_room_type": pred_room_type,
                    "true_condition_score": true_cond_text,
                    "pred_condition_score": pred_cond_text,
                }
            )

            if bool(has_condition_cpu[i]):
                if room_id == not_real_estate_id:
                    continue
                true_cond_id = int(condition_target[i].cpu().item())
                cond_labels.append(true_cond_id)
                cond_preds.append(int(pred_cond_ids[i].item()))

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

    room_report = classification_report(
        room_labels,
        room_preds,
        target_names=room_types,
        digits=4,
        zero_division=0,
    )
    return metrics, prediction_rows, room_report


def write_report(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multi-task model on test manifest.")
    default_root = Path(__file__).resolve().parents[1]
    default_training = default_root / "training"

    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_training / "checkpoints" / "best.pt",
    )
    parser.add_argument(
        "--test-manifest",
        type=Path,
        default=default_training / "manifests" / "test.csv",
    )
    parser.add_argument(
        "--class-maps",
        type=Path,
        default=default_training / "class_maps.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_training,
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cond-weight", type=float, default=1.0)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Write per-image predictions to reports/test_predictions.csv",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    checkpoint_path = args.checkpoint.resolve()
    test_manifest = args.test_manifest.resolve()
    class_maps_path = args.class_maps.resolve()
    output_dir = args.output_dir.resolve()
    reports_dir = output_dir / "reports"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not test_manifest.is_file():
        raise FileNotFoundError(f"Test manifest not found: {test_manifest}")

    device = resolve_device(args.device)
    pin_memory = device.type == "cuda"

    model, class_maps = load_model_from_checkpoint(checkpoint_path, class_maps_path, device)
    loader = create_test_dataloader(
        test_manifest=test_manifest,
        project_root=project_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    metrics, prediction_rows, room_report = run_evaluation(
        model, loader, class_maps, device, args.cond_weight
    )

    report_lines = [
        "Evaluate test report",
        f"project_root: {project_root.as_posix()}",
        f"checkpoint: {checkpoint_path.as_posix()}",
        f"test_manifest: {test_manifest.as_posix()}",
        f"device: {device}",
        f"num_samples: {len(prediction_rows)}",
        f"cond_weight: {args.cond_weight}",
        "",
        f"loss: {metrics['loss']:.4f}",
        f"room_accuracy: {metrics['room_accuracy']:.4f}",
        f"room_macro_f1: {metrics['room_macro_f1']:.4f}",
        f"condition_accuracy: {metrics['condition_accuracy']:.4f}",
        f"condition_macro_f1: {metrics['condition_macro_f1']:.4f}",
        "",
        "room_classification_report:",
        room_report.rstrip(),
    ]
    report_path = reports_dir / "evaluate_test_report.txt"
    write_report(report_path, report_lines)

    if args.save_predictions:
        pred_path = reports_dir / "test_predictions.csv"
        pd.DataFrame(prediction_rows).to_csv(pred_path, index=False)
        print(f"Predictions: {pred_path.as_posix()}")

    print("Test evaluation completed.")
    print(f"Samples: {len(prediction_rows)}")
    print(f"Room accuracy: {metrics['room_accuracy']:.4f}")
    print(f"Room macro F1: {metrics['room_macro_f1']:.4f}")
    print(f"Condition accuracy: {metrics['condition_accuracy']:.4f}")
    print(f"Condition macro F1: {metrics['condition_macro_f1']:.4f}")
    print(f"Report: {report_path.as_posix()}")


if __name__ == "__main__":
    main()
