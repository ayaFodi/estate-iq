# Training Pipeline

Multi-task **EfficientNet-B0** training for property image analysis: **room type** (8 classes) and **condition score** (1–5, masked for `not_real_estate`). Checkpoints power the [inference_service](../inference_service/README.md) (`POST /analyse`).

## How it works

```mermaid
flowchart LR
  labels["labeling/*.csv\n(master labels)"] --> prep["prepare_dataset.py"]
  prep --> manifests["manifests/\ntrain.csv, val.csv, test.csv"]
  manifests --> train["train_multitask.py"]
  train --> ckpt["checkpoints/best.pt"]
  ckpt --> eval["evaluate.py"]
  eval --> report["reports/\nevaluate_test_report.txt"]
```

**Option B** multitask setup:

- Shared EfficientNet backbone with separate heads for room type and condition.
- Condition loss is masked when `has_condition` is false (`not_real_estate`).
- Best checkpoint is selected by validation room-type accuracy.

## Prerequisites

- Labeled data from [labeling/README.md](../labeling/README.md) (`condition_labels_master.csv` + test master).
- Images under `data/train/` and `data/test/` (git-ignored; add locally).
- Root venv with PyTorch:

```powershell
# From repo root
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Workflow

### 1. Prepare manifests

Builds `train.csv`, `val.csv`, and `test.csv` from labeling master CSVs. By default only `auto_approved` rows are included.

```powershell
# Train + val + test manifests
python training\prepare_dataset.py --data-split both

# Train/val only
python training\prepare_dataset.py --data-split train --val-ratio 0.1

# Include rows still pending human review
python training\prepare_dataset.py --data-split both --include-pending-review
```

Writes:

- `training/manifests/train.csv`, `val.csv`, `test.csv`
- `training/class_maps.json` (room types, score IDs — tracked in Git)

### 2. Train

```powershell
python training\train_multitask.py --epochs 15 --batch-size 32 --device auto
```

Writes:

- `training/checkpoints/best.pt` (used by inference service)
- `training/checkpoints/last.pt`
- `training/reports/train_report.txt`

Common flags: `--lr`, `--cond-weight`, `--freeze-backbone-epochs`, `--seed`.

### 3. Evaluate

```powershell
python training\evaluate.py --checkpoint training\checkpoints\best.pt

# Save per-image predictions
python training\evaluate.py --save-predictions
```

Writes `training/reports/evaluate_test_report.txt` (and optional `test_predictions.csv`).

## Class maps

[class_maps.json](class_maps.json) defines the label space:

| Room types (8) | Condition scores |
|----------------|------------------|
| balcony, bathroom, bedroom, building_exterior, garden, kitchen_dining, living_room, not_real_estate | 1–5 |

`not_real_estate` images have `condition_score: null` at inference time.

## Inference integration

Point the inference service at the trained checkpoint (default paths):

```powershell
# .env (repo root)
# INFERENCE_CHECKPOINT=training/checkpoints/best.pt
# INFERENCE_CLASS_MAPS=training/class_maps.json

.\inference_service\run.ps1
```

On EC2 Docker, `best.pt` is mounted read-only into the container — it is not in Git.

## Smoke manifests

Small manifests for quick local checks (tracked in Git):

- `manifests/train_smoke.csv`
- `manifests/val_smoke.csv`

```powershell
python training\train_multitask.py `
  --train-manifest training\manifests\train_smoke.csv `
  --val-manifest training\manifests\val_smoke.csv `
  --epochs 1 --batch-size 4
```

## Git: tracked vs ignored

| Tracked | Ignored (generated / large) |
|---------|----------------------------|
| `*.py`, `class_maps.json`, `*_smoke.csv` | `manifests/train.csv`, `val.csv`, `test.csv` |
| | `checkpoints/*.pt` |
| | `reports/` |

## Project structure

```
training/
├── prepare_dataset.py      # Master CSV → manifests
├── train_multitask.py      # Train EfficientNet-B0
├── evaluate.py             # Test-set metrics
├── dataset.py              # PyTorch datasets / loaders
├── model.py                # MultiTaskEfficientNet
├── class_maps.json         # Label index map
├── manifests/              # train.csv, val.csv, test.csv (generated)
├── checkpoints/            # best.pt, last.pt (generated)
├── reports/                # train + eval reports (generated)
└── README.md
```
