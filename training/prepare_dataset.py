"""
Build train/val/test manifests for Option B multi-task training from label master CSVs.

Manifests contain only model-relevant columns (no confidence or status).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd
from sklearn.model_selection import train_test_split

ROOM_TYPES = (
    "balcony",
    "bathroom",
    "bedroom",
    "building_exterior",
    "garden",
    "kitchen_dining",
    "living_room",
    "not_real_estate",
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

MANIFEST_COLUMNS = [
    "image_path",
    "room_type",
    "room_type_id",
    "condition_score",
    "condition_score_id",
    "has_condition",
    "split",
]

DATA_SPLITS = ("train", "test")
DATA_SPLIT_MODES = ("train", "test", "both")

ROOM_TYPE_TO_ID = {name: idx for idx, name in enumerate(ROOM_TYPES)}
NOT_REAL_ESTATE_ID = ROOM_TYPE_TO_ID["not_real_estate"]


def to_relative_path(image_path: str, project_root: Path) -> str:
    """Normalize absolute or mixed paths to project-relative posix path."""
    raw = image_path.strip().replace("\\", "/")
    root_posix = project_root.as_posix().rstrip("/")
    if raw.lower().startswith(root_posix.lower() + "/"):
        return raw[len(root_posix) + 1 :]
    if raw.lower().startswith(root_posix.lower()):
        return raw[len(root_posix) :].lstrip("/")
    return raw.lstrip("/")


def is_split_path(rel_path: str, data_split: Literal["train", "test"]) -> bool:
    normalized = rel_path.replace("\\", "/").lower()
    prefix = f"data/{data_split}/"
    return f"/{prefix}" in f"/{normalized}/" or normalized.startswith(prefix)


def get_master_path(
    project_root: Path,
    data_split: Literal["train", "test"],
    train_master: Path | None,
    test_master: Path | None,
) -> Path:
    if data_split == "train":
        return (train_master or project_root / "labeling" / "condition_labels_master.csv").resolve()
    return (test_master or project_root / "labeling" / "condition_labels_test_master.csv").resolve()


def parse_condition_score(value: object) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        score = int(float(text))
    except ValueError:
        return None
    if 1 <= score <= 5:
        return score
    return None


def dedupe_master(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep one row per image_path; prefer highest confidence, then last row."""
    work = df.copy()
    work["_confidence_num"] = pd.to_numeric(work.get("confidence"), errors="coerce").fillna(0.0)
    work["_row_order"] = range(len(work))
    work = work.sort_values(["image_path", "_confidence_num", "_row_order"], ascending=[True, False, False])
    before = len(work)
    deduped = work.drop_duplicates(subset=["image_path"], keep="first").drop(
        columns=["_confidence_num", "_row_order"]
    )
    removed = before - len(deduped)
    return deduped.reset_index(drop=True), removed


def should_include_row(
    row: pd.Series,
    project_root: Path,
    data_split: Literal["train", "test"],
    include_pending_review: bool,
) -> tuple[bool, str]:
    rel_path = to_relative_path(str(row["image_path"]), project_root)
    if not is_split_path(rel_path, data_split):
        return False, f"not_under_data_{data_split}"

    room_type = str(row.get("room_type", "")).strip()
    if room_type not in ROOM_TYPE_TO_ID:
        return False, "invalid_room_type"

    abs_path = (project_root / rel_path).resolve()
    if not abs_path.is_file():
        return False, "file_missing"

    if room_type == "not_real_estate":
        return True, "included"

    status = str(row.get("status", "")).strip().lower()
    if status == "auto_approved":
        return True, "included"
    if include_pending_review and status == "pending_review":
        return True, "included"
    return False, "excluded_pending_or_other_status"


def build_manifest_row(rel_path: str, room_type: str, condition_score: int | None) -> dict[str, str]:
    has_condition = room_type != "not_real_estate" and condition_score is not None
    return {
        "image_path": rel_path.replace("\\", "/"),
        "room_type": room_type,
        "room_type_id": str(ROOM_TYPE_TO_ID[room_type]),
        "condition_score": str(condition_score) if has_condition else "",
        "condition_score_id": str(condition_score - 1) if has_condition else "",
        "has_condition": "true" if has_condition else "false",
        "split": "",
    }


def backfill_not_real_estate(
    existing_paths: set[str],
    project_root: Path,
    not_real_estate_dir: Path,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not not_real_estate_dir.is_dir():
        return rows

    for image_path in sorted(not_real_estate_dir.iterdir()):
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = to_relative_path(str(image_path.resolve()), project_root).replace("\\", "/")
        if rel in existing_paths:
            continue
        rows.append(build_manifest_row(rel, "not_real_estate", None))
        existing_paths.add(rel)
    return rows


def build_included_rows(
    deduped_df: pd.DataFrame,
    project_root: Path,
    data_split: Literal["train", "test"],
    include_pending_review: bool,
) -> tuple[list[dict[str, str]], Counter[str], int]:
    included_rows: list[dict[str, str]] = []
    exclude_reasons: Counter[str] = Counter()

    for _, row in deduped_df.iterrows():
        include, reason = should_include_row(row, project_root, data_split, include_pending_review)
        if not include:
            exclude_reasons[reason] += 1
            continue

        rel_path = to_relative_path(str(row["image_path"]), project_root).replace("\\", "/")
        room_type = str(row["room_type"]).strip()
        score = parse_condition_score(row.get("condition_score"))
        if room_type != "not_real_estate" and score is None:
            exclude_reasons["missing_valid_condition_score"] += 1
            continue

        included_rows.append(build_manifest_row(rel_path, room_type, score))

    existing_paths = {r["image_path"] for r in included_rows}
    nre_dir = project_root / "data" / data_split / "not_real_estate"
    backfilled = backfill_not_real_estate(existing_paths, project_root, nre_dir)
    included_rows.extend(backfilled)
    return included_rows, exclude_reasons, len(backfilled)


def append_count_sections(
    report_lines: list[str],
    manifest_df: pd.DataFrame,
    exclude_reasons: Counter[str],
) -> None:
    room_counts = Counter(manifest_df["room_type"])
    has_cond_counts = Counter(manifest_df["has_condition"])
    report_lines.append("excluded_by_reason:")
    for reason, count in sorted(exclude_reasons.items()):
        report_lines.append(f"  {reason}: {count}")
    report_lines.extend(["", "room_type_counts:"])
    for room_type in ROOM_TYPES:
        report_lines.append(f"  {room_type}: {room_counts.get(room_type, 0)}")
    report_lines.extend(["", "has_condition_counts:"])
    for key in sorted(has_cond_counts.keys()):
        report_lines.append(f"  {key}: {has_cond_counts[key]}")


def write_manifest_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(path, index=False)


def write_class_maps(path: Path) -> None:
    payload = {
        "room_types": list(ROOM_TYPES),
        "condition_scores": [1, 2, 3, 4, 5],
        "not_real_estate_room_type_id": NOT_REAL_ESTATE_ID,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_report(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_train_val_dataset(
    project_root: Path,
    master_path: Path,
    output_dir: Path,
    val_ratio: float,
    seed: int,
    include_pending_review: bool,
    write_class_maps_file: bool = True,
) -> None:
    if not master_path.is_file():
        raise FileNotFoundError(f"Master CSV not found: {master_path}")

    raw_df = pd.read_csv(master_path)
    raw_count = len(raw_df)
    deduped_df, duplicates_removed = dedupe_master(raw_df)
    included_rows, exclude_reasons, backfilled_count = build_included_rows(
        deduped_df, project_root, "train", include_pending_review
    )

    if not included_rows:
        raise RuntimeError("No rows qualified for train manifests. Check filters and master CSV.")

    manifest_df = pd.DataFrame(included_rows)
    stratify = manifest_df["room_type"] if manifest_df["room_type"].nunique() > 1 else None

    try:
        train_df, val_df = train_test_split(
            manifest_df,
            test_size=val_ratio,
            random_state=seed,
            stratify=stratify,
        )
    except ValueError:
        train_df, val_df = train_test_split(
            manifest_df,
            test_size=val_ratio,
            random_state=seed,
            shuffle=True,
        )

    train_rows = train_df.copy()
    val_rows = val_df.copy()
    train_rows["split"] = "train"
    val_rows["split"] = "val"

    manifests_dir = output_dir / "manifests"
    write_manifest_csv(manifests_dir / "train.csv", train_rows[MANIFEST_COLUMNS].to_dict("records"))
    write_manifest_csv(manifests_dir / "val.csv", val_rows[MANIFEST_COLUMNS].to_dict("records"))
    if write_class_maps_file:
        write_class_maps(output_dir / "class_maps.json")

    report_lines = [
        "Prepare dataset report (train)",
        f"data_split: train",
        f"project_root: {project_root.as_posix()}",
        f"master: {master_path.as_posix()}",
        "",
        f"raw_master_rows: {raw_count}",
        f"duplicates_removed: {duplicates_removed}",
        f"after_dedupe: {len(deduped_df)}",
        f"backfilled_not_real_estate: {backfilled_count}",
        f"included_total: {len(manifest_df)}",
        f"train_rows: {len(train_rows)}",
        f"val_rows: {len(val_rows)}",
        f"val_ratio: {val_ratio}",
        f"include_pending_review: {include_pending_review}",
        "",
    ]
    append_count_sections(report_lines, manifest_df, exclude_reasons)
    write_report(output_dir / "reports" / "prepare_report.txt", report_lines)

    print("Prepare train dataset completed.")
    print(f"Raw master rows: {raw_count}")
    print(f"Duplicates removed: {duplicates_removed}")
    print(f"Included: {len(manifest_df)} (backfilled: {backfilled_count})")
    print(f"Train: {len(train_rows)} | Val: {len(val_rows)}")
    print(f"Manifests: {(manifests_dir / 'train.csv').as_posix()}")
    if write_class_maps_file:
        print(f"Class maps: {(output_dir / 'class_maps.json').as_posix()}")


def prepare_test_dataset(
    project_root: Path,
    master_path: Path,
    output_dir: Path,
    include_pending_review: bool,
    write_class_maps_file: bool = True,
) -> None:
    if not master_path.is_file():
        raise FileNotFoundError(f"Test master CSV not found: {master_path}")

    raw_df = pd.read_csv(master_path)
    raw_count = len(raw_df)
    deduped_df, duplicates_removed = dedupe_master(raw_df)
    included_rows, exclude_reasons, backfilled_count = build_included_rows(
        deduped_df, project_root, "test", include_pending_review
    )

    if not included_rows:
        raise RuntimeError("No rows qualified for test manifest. Check filters and test master CSV.")

    for row in included_rows:
        row["split"] = "test"

    manifests_dir = output_dir / "manifests"
    write_manifest_csv(manifests_dir / "test.csv", included_rows)
    if write_class_maps_file:
        write_class_maps(output_dir / "class_maps.json")

    manifest_df = pd.DataFrame(included_rows)
    report_lines = [
        "Prepare dataset report (test)",
        f"data_split: test",
        f"project_root: {project_root.as_posix()}",
        f"master: {master_path.as_posix()}",
        "",
        f"raw_master_rows: {raw_count}",
        f"duplicates_removed: {duplicates_removed}",
        f"after_dedupe: {len(deduped_df)}",
        f"backfilled_not_real_estate: {backfilled_count}",
        f"included_total: {len(manifest_df)}",
        f"test_rows: {len(manifest_df)}",
        f"include_pending_review: {include_pending_review}",
        "",
    ]
    append_count_sections(report_lines, manifest_df, exclude_reasons)
    write_report(output_dir / "reports" / "prepare_test_report.txt", report_lines)

    print("Prepare test dataset completed.")
    print(f"Raw master rows: {raw_count}")
    print(f"Duplicates removed: {duplicates_removed}")
    print(f"Included: {len(manifest_df)} (backfilled: {backfilled_count})")
    print(f"Test manifest: {(manifests_dir / 'test.csv').as_posix()}")
    if write_class_maps_file:
        print(f"Class maps: {(output_dir / 'class_maps.json').as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Option B manifests for train/val/test (no confidence/status columns)."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root directory.",
    )
    parser.add_argument(
        "--data-split",
        choices=DATA_SPLIT_MODES,
        default="train",
        help="Which split to prepare: train (train+val CSVs), test (test.csv), or both.",
    )
    parser.add_argument(
        "--master",
        type=Path,
        default=None,
        help="Train master CSV (default: labeling/condition_labels_master.csv).",
    )
    parser.add_argument(
        "--test-master",
        type=Path,
        default=None,
        help="Test master CSV (default: labeling/condition_labels_test_master.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: training/).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation split ratio (train mode only).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val split.")
    parser.add_argument(
        "--include-pending-review",
        action="store_true",
        help="Include pending_review real-estate rows (default: only auto_approved).",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = (args.output_dir or project_root / "training").resolve()
    train_master = (args.master or project_root / "labeling" / "condition_labels_master.csv").resolve()
    test_master = (
        args.test_master or project_root / "labeling" / "condition_labels_test_master.csv"
    ).resolve()

    if args.data_split in ("train", "both") and not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio must be between 0 and 1.")

    run_train = args.data_split in ("train", "both")
    run_test = args.data_split in ("test", "both")

    if run_train:
        prepare_train_val_dataset(
            project_root=project_root,
            master_path=train_master,
            output_dir=output_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            include_pending_review=args.include_pending_review,
            write_class_maps_file=not run_test,
        )

    if run_test:
        prepare_test_dataset(
            project_root=project_root,
            master_path=test_master,
            output_dir=output_dir,
            include_pending_review=args.include_pending_review,
            write_class_maps_file=True,
        )


if __name__ == "__main__":
    main()
