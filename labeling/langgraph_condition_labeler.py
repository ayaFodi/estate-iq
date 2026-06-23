import argparse
import base64
import csv
import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any, TypedDict

from PIL import Image

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

MASTER_COLUMNS = [
    "image_id",
    "image_path",
    "room_type",
    "description",
    "condition_score",
    "confidence",
    "needs_review",
    "status",
    "reviewed_score",
    "notes",
]

ROOM_TYPES = {
    "balcony",
    "bathroom",
    "bedroom",
    "building_exterior",
    "garden",
    "kitchen_dining",
    "living_room",
    "not_real_estate",
}

VALID_DATA_SPLITS = ("train", "test")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_BATCH_SIZE = 500
RUN_UNTIL_COMPLETE_BATCH_SIZE = 500
DEFAULT_WORKERS = 1
RECOMMENDED_WORKERS = 3
MAX_IMAGE_LONG_SIDE = 1024
JPEG_QUALITY = 85

FAILED_IMAGE_COLUMNS = ["image_path", "error", "batch_number"]

_thread_local = threading.local()


class BatchRunStats(TypedDict):
    batch_number: int
    successful: int
    failed: int
    skipped_already_labeled: int
    total_labeled_in_master: int
    remaining_unlabeled: int
    batch_file: str
    workers_used: int


class LabelState(TypedDict):
    image_path: str
    room_type: str
    image_id: str
    description: str
    condition_score: int | None
    confidence: float
    needs_review: bool
    status: str
    reviewed_score: str
    notes: str
    rationale: str


def bool_to_csv(value: bool) -> str:
    return "true" if value else "false"


def parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("Could not parse JSON object from LLM output.")
    return json.loads(match.group(0))


def image_to_data_url(path: Path) -> str:
    """Encode image for the vision API. Resize/compress in memory only; never writes to disk."""
    with Image.open(path) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")

        if max(img.size) > MAX_IMAGE_LONG_SIDE:
            img.thumbnail((MAX_IMAGE_LONG_SIDE, MAX_IMAGE_LONG_SIDE), Image.Resampling.LANCZOS)

        buffer = BytesIO()
        img.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_graph(
    vision_llm: ChatGoogleGenerativeAI, scoring_llm: ChatGoogleGenerativeAI
):
    graph = StateGraph(LabelState)

    def vision_describe_node(state: LabelState) -> LabelState:
        image_path = Path(state["image_path"])
        content = [
            {
                "type": "text",
                "text": (
                    "You describe real-estate room/property condition from an image. "
                    "Write 1-2 short sentences focused on visible condition only: "
                    "wear, damage, cleanliness, renovation level, materials, fixtures, and modernity. "
                    "If this image appears unrelated to real estate, clearly say that."
                ),
            },
            {"type": "image_url", "image_url": image_to_data_url(image_path)},
        ]
        response = vision_llm.invoke([HumanMessage(content=content)])
        state["description"] = str(response.content).strip()
        return state

    def score_condition_node(state: LabelState) -> LabelState:
        if state["room_type"] == "not_real_estate":
            state["condition_score"] = None
            state["confidence"] = 1.0
            state["rationale"] = "Class is not_real_estate."
            return state

        system_prompt = (
            "You convert a room condition description into a condition_score from 1 to 5. "
            "Return JSON only with keys: condition_score, confidence, rationale.\n"
            "Rules:\n"
            "1 = very poor, damaged, dirty, major renovation needed\n"
            "2 = poor/outdated, visible wear, old tiles/cabinets/furniture\n"
            "3 = average/basic, usable, normal, not modern/renovated\n"
            "4 = good, clean, maintained, partially renovated or modern\n"
            "5 = excellent, clearly renovated/new/modern/luxury\n"
            "Never give 5 for cleanliness alone. Old but clean is usually 2 or 3.\n"
            "Confidence must be between 0 and 1."
        )
        user_prompt = (
            f"room_type: {state['room_type']}\n"
            f"description: {state['description']}\n"
            "Output JSON only."
        )
        response = scoring_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        parsed = parse_json_object(str(response.content))

        score = parsed.get("condition_score")
        if score is None:
            state["condition_score"] = None
        else:
            state["condition_score"] = int(score)

        confidence = float(parsed.get("confidence", 0.0))
        state["confidence"] = max(0.0, min(1.0, confidence))
        state["rationale"] = str(parsed.get("rationale", "")).strip()
        return state

    def apply_rules_node(state: LabelState) -> LabelState:
        description_lower = state["description"].lower()
        if state["room_type"] == "not_real_estate":
            state["condition_score"] = None
            state["needs_review"] = True
            state["status"] = "pending_review"
            state["notes"] = "Detected non-real-estate class."
            return state

        # Guardrail: score 5 needs strong modern/renovation evidence.
        if state["condition_score"] == 5:
            has_premium_signal = any(
                token in description_lower
                for token in [
                    "renovat",
                    "modern",
                    "newly",
                    "luxury",
                    "high-end",
                    "high quality",
                    "premium",
                    "upgraded",
                ]
            )
            if not has_premium_signal:
                state["condition_score"] = 4
                state["notes"] = "Score adjusted to 4: clean-only evidence without clear premium signals."
            else:
                state["notes"] = ""
        else:
            state["notes"] = ""

        if state["confidence"] < 0.8:
            state["needs_review"] = True
            state["status"] = "pending_review"
        else:
            state["needs_review"] = False
            state["status"] = "auto_approved"
        return state

    graph.add_node("vision_describe_node", vision_describe_node)
    graph.add_node("score_condition_node", score_condition_node)
    graph.add_node("apply_rules_node", apply_rules_node)

    graph.set_entry_point("vision_describe_node")
    graph.add_edge("vision_describe_node", "score_condition_node")
    graph.add_edge("score_condition_node", "apply_rules_node")
    graph.add_edge("apply_rules_node", END)

    return graph.compile()


def ensure_master_csv(master_csv_path: Path) -> None:
    if master_csv_path.exists():
        return
    master_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with master_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MASTER_COLUMNS)
        writer.writeheader()


def load_existing_image_paths(master_csv_path: Path) -> set[str]:
    if not master_csv_path.exists():
        return set()
    paths: set[str] = set()
    with master_csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            value = (row.get("image_path") or "").strip()
            if value:
                paths.add(value)
    return paths


def get_labeling_paths(labeling_dir: Path, data_split: str) -> dict[str, Path]:
    """Resolve master CSV, batches dir, and failed-images path for train or test."""
    if data_split not in VALID_DATA_SPLITS:
        raise ValueError(f"data_split must be one of {VALID_DATA_SPLITS}, got: {data_split!r}")
    if data_split == "train":
        return {
            "master": labeling_dir / "condition_labels_master.csv",
            "batches_dir": labeling_dir / "batches",
            "failed": labeling_dir / "failed_images.csv",
        }
    return {
        "master": labeling_dir / "condition_labels_test_master.csv",
        "batches_dir": labeling_dir / "batches_test",
        "failed": labeling_dir / "failed_images_test.csv",
    }


def discover_split_images(split_root: Path) -> list[tuple[str, str, str]]:
    """Discover images under data/train or data/test with room_type from folder name."""
    records: list[tuple[str, str, str]] = []
    if not split_root.exists():
        return records

    for class_dir in sorted([p for p in split_root.iterdir() if p.is_dir()]):
        room_type = class_dir.name
        if room_type not in ROOM_TYPES:
            continue
        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image_path_str = str(image_path.resolve().as_posix())
            image_id = hashlib.sha1(image_path_str.encode("utf-8")).hexdigest()[:16]
            records.append((image_id, image_path_str, room_type))
    return records


def next_batch_file_path(batches_dir: Path) -> Path:
    batches_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(batches_dir.glob("batch_*.csv"))
    max_index = 0
    for path in existing:
        match = re.match(r"batch_(\d{3})\.csv", path.name)
        if match:
            max_index = max(max_index, int(match.group(1)))
    return batches_dir / f"batch_{(max_index + 1):03d}.csv"


def is_langsmith_error(exc: BaseException) -> bool:
    current: BaseException | None = exc
    while current is not None:
        module = type(current).__module__.lower()
        if "langsmith" in module:
            return True
        message = str(current).lower()
        if "langsmith" in message or "smith.langchain" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def disable_langsmith_tracing() -> None:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"


def invoke_labeling_graph(graph: Any, state: LabelState) -> LabelState:
    try:
        return graph.invoke(state)
    except Exception as exc:
        if not is_langsmith_error(exc):
            raise
        print(f"Warning: LangSmith tracing failed ({exc}). Continuing without tracing.")
        disable_langsmith_tracing()
        return graph.invoke(state)


class IncrementalLabelWriter:
    """Append one label row at a time to master and batch CSV with immediate flush."""

    def __init__(
        self, master_path: Path, batch_path: Path, write_lock: Any | None = None
    ) -> None:
        master_path.parent.mkdir(parents=True, exist_ok=True)
        batch_path.parent.mkdir(parents=True, exist_ok=True)

        self._write_lock = write_lock or threading.Lock()
        self._master_file = master_path.open("a", newline="", encoding="utf-8")
        self._batch_file = batch_path.open("a", newline="", encoding="utf-8")
        self._master_writer = csv.DictWriter(self._master_file, fieldnames=MASTER_COLUMNS)
        self._batch_writer = csv.DictWriter(self._batch_file, fieldnames=MASTER_COLUMNS)
        self._batch_header_written = batch_path.exists() and batch_path.stat().st_size > 0

    def _flush_file(self, file_obj: Any) -> None:
        file_obj.flush()
        os.fsync(file_obj.fileno())

    def append_row(self, row: dict[str, str]) -> None:
        with self._write_lock:
            self._master_writer.writerow(row)
            self._flush_file(self._master_file)

            if not self._batch_header_written:
                self._batch_writer.writeheader()
                self._batch_header_written = True
                self._flush_file(self._batch_file)

            self._batch_writer.writerow(row)
            self._flush_file(self._batch_file)

    def close(self) -> None:
        self._master_file.close()
        self._batch_file.close()

    def __enter__(self) -> "IncrementalLabelWriter":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class FailedImageWriter:
    """Append failed image records immediately; never writes to master or batch CSV."""

    def __init__(self, failed_path: Path, write_lock: Any | None = None) -> None:
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = write_lock or threading.Lock()
        write_header = not failed_path.exists() or failed_path.stat().st_size == 0
        self._file = failed_path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=FAILED_IMAGE_COLUMNS)
        if write_header:
            self._writer.writeheader()
            self._file.flush()
            os.fsync(self._file.fileno())

    def append_failure(self, image_path: str, error: str, batch_number: int) -> None:
        with self._write_lock:
            self._writer.writerow(
                {
                    "image_path": image_path,
                    "error": error,
                    "batch_number": str(batch_number),
                }
            )
            self._file.flush()
            os.fsync(self._file.fileno())

    def close(self) -> None:
        self._file.close()


def print_batch_summary(stats: BatchRunStats, data_split: str = "train") -> None:
    print("Data split:", data_split)
    print("Batch number:", stats["batch_number"])
    print("Successful labels in this batch:", stats["successful"])
    print("Failed images in this batch:", stats["failed"])
    print("Skipped already labeled:", stats["skipped_already_labeled"])
    print("Total labeled in master:", stats["total_labeled_in_master"])
    print("Remaining unlabeled images:", stats["remaining_unlabeled"])
    print("Workers used:", stats["workers_used"])
    if stats.get("batch_file"):
        print("Batch file:", stats["batch_file"])


def get_thread_graph(
    vision_model: str, scoring_model: str
) -> Any:
    """One compiled graph per worker thread (safe for parallel API calls)."""
    graph = getattr(_thread_local, "graph", None)
    if graph is None:
        vision_llm = ChatGoogleGenerativeAI(model=vision_model, temperature=0)
        scoring_llm = ChatGoogleGenerativeAI(model=scoring_model, temperature=0)
        graph = build_graph(vision_llm=vision_llm, scoring_llm=scoring_llm)
        _thread_local.graph = graph
    return graph


def count_remaining_unlabeled(
    discovered: list[tuple[str, str, str]], labeled_paths: set[str]
) -> int:
    return sum(1 for _, image_path, _ in discovered if image_path not in labeled_paths)


def normalize_row(state: LabelState) -> dict[str, str]:
    score_value = "" if state["condition_score"] is None else str(state["condition_score"])
    return {
        "image_id": state["image_id"],
        "image_path": state["image_path"],
        "room_type": state["room_type"],
        "description": state["description"],
        "condition_score": score_value,
        "confidence": f"{state['confidence']:.3f}",
        "needs_review": bool_to_csv(state["needs_review"]),
        "status": state["status"],
        "reviewed_score": state.get("reviewed_score", ""),
        "notes": state.get("notes", ""),
    }


def not_real_estate_label_state(image_id: str, image_path: str) -> LabelState:
    """Rule-based label from folder class; no Gemini vision or scoring calls."""
    return {
        "image_path": image_path,
        "room_type": "not_real_estate",
        "image_id": image_id,
        "description": "Image classified as not_real_estate from dataset folder.",
        "condition_score": None,
        "confidence": 1.0,
        "needs_review": True,
        "status": "pending_review",
        "reviewed_score": "",
        "notes": "Detected non-real-estate class.",
        "rationale": "Class is not_real_estate.",
    }


def dry_run_state(room_type: str) -> LabelState:
    state: LabelState = {
        "image_path": "",
        "room_type": room_type,
        "image_id": "",
        "description": "",
        "condition_score": None,
        "confidence": 0.0,
        "needs_review": True,
        "status": "pending_review",
        "reviewed_score": "",
        "notes": "Dry-run placeholder output.",
        "rationale": "",
    }
    if room_type == "not_real_estate":
        state["description"] = "Image appears unrelated to real estate."
        state["confidence"] = 0.95
    else:
        state["description"] = "Usable room with no clear signs of recent renovation."
        state["condition_score"] = 3
        state["confidence"] = 0.75
        state["needs_review"] = False
        state["status"] = "auto_approved"
    return state


def run_labeling(
    project_root: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    vision_model: str = "gemini-1.5-flash",
    scoring_model: str = "gemini-1.5-flash",
    dry_run: bool = False,
    show_env_warnings: bool = True,
    workers: int = DEFAULT_WORKERS,
    data_split: str = "train",
) -> BatchRunStats:
    if show_env_warnings:
        if os.getenv("LANGSMITH_TRACING", "").strip().lower() != "true":
            print("Warning: LANGSMITH_TRACING is not set to true. Tracing may be disabled.")
        if not os.getenv("LANGSMITH_API_KEY", "").strip():
            print("Warning: LANGSMITH_API_KEY not found in environment.")
        if not os.getenv("LANGSMITH_PROJECT", "").strip():
            print("Warning: LANGSMITH_PROJECT not found in environment.")
    if not dry_run and not os.getenv("GOOGLE_API_KEY", "").strip():
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Set it in .env before running the labeling pipeline."
        )

    if data_split not in VALID_DATA_SPLITS:
        raise ValueError(f"data_split must be one of {VALID_DATA_SPLITS}, got: {data_split!r}")

    data_root = project_root / "data" / data_split
    labeling_dir = project_root / "labeling"
    paths = get_labeling_paths(labeling_dir, data_split)
    master_csv_path = paths["master"]
    batches_dir = paths["batches_dir"]
    failed_images_path = paths["failed"]

    if workers < 1:
        raise ValueError("--workers must be at least 1.")
    if workers > 1:
        print(
            f"Parallel labeling with {workers} workers. "
            "Do not start a second labeling process on the same dataset."
        )

    print(f"Labeling data split: {data_split} ({data_root.as_posix()})")
    print(f"Master CSV: {master_csv_path.as_posix()}")

    ensure_master_csv(master_csv_path)
    existing_paths = load_existing_image_paths(master_csv_path)
    discovered = discover_split_images(data_root)
    unlabeled = [record for record in discovered if record[1] not in existing_paths]
    skipped_already_labeled = len(discovered) - len(unlabeled)
    selected = unlabeled[:batch_size]

    empty_stats: BatchRunStats = {
        "batch_number": 0,
        "successful": 0,
        "failed": 0,
        "skipped_already_labeled": skipped_already_labeled,
        "total_labeled_in_master": len(existing_paths),
        "remaining_unlabeled": count_remaining_unlabeled(discovered, existing_paths),
        "batch_file": "",
        "workers_used": workers,
    }

    if not selected:
        return empty_stats

    batch_path = next_batch_file_path(batches_dir)
    batch_match = re.match(r"batch_(\d{3})\.csv", batch_path.name)
    batch_number = int(batch_match.group(1)) if batch_match else 0
    batch_file = batch_path.as_posix()

    csv_write_lock = threading.Lock()
    paths_lock = threading.Lock()
    stats_lock = threading.Lock()
    label_writer: IncrementalLabelWriter | None = None
    label_writer_lock = threading.Lock()
    failed_writer = FailedImageWriter(failed_images_path, write_lock=csv_write_lock)

    successful = 0
    failed = 0

    def process_one(record: tuple[str, str, str]) -> None:
        nonlocal label_writer, successful, failed
        image_id, image_path, room_type = record

        with paths_lock:
            if image_path in existing_paths:
                return

        state: LabelState = {
            "image_path": image_path,
            "room_type": room_type,
            "image_id": image_id,
            "description": "",
            "condition_score": None,
            "confidence": 0.0,
            "needs_review": True,
            "status": "pending_review",
            "reviewed_score": "",
            "notes": "",
            "rationale": "",
        }
        try:
            if room_type == "not_real_estate":
                result = not_real_estate_label_state(image_id, image_path)
            elif dry_run:
                result = dry_run_state(room_type)
                result["image_path"] = image_path
                result["image_id"] = image_id
            else:
                graph = get_thread_graph(vision_model, scoring_model)
                result = invoke_labeling_graph(graph, state)

            row = normalize_row(result)

            with label_writer_lock:
                if label_writer is None:
                    label_writer = IncrementalLabelWriter(
                        master_csv_path, batch_path, write_lock=csv_write_lock
                    )
                label_writer.append_row(row)

            with paths_lock:
                existing_paths.add(image_path)

            with stats_lock:
                successful += 1
        except Exception as exc:
            failed_writer.append_failure(image_path, str(exc), batch_number)
            with stats_lock:
                failed += 1
            print(f"Failed: {image_path} — {exc}")

    try:
        if workers == 1:
            for record in selected:
                process_one(record)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process_one, record) for record in selected]
                for future in as_completed(futures):
                    future.result()
    finally:
        failed_writer.close()
        if label_writer is not None:
            label_writer.close()

    labeled_paths = load_existing_image_paths(master_csv_path)
    batch_file_out = batch_file if successful > 0 else ""
    return {
        "batch_number": batch_number if successful > 0 else 0,
        "successful": successful,
        "failed": failed,
        "skipped_already_labeled": skipped_already_labeled,
        "total_labeled_in_master": len(labeled_paths),
        "remaining_unlabeled": count_remaining_unlabeled(discovered, labeled_paths),
        "batch_file": batch_file_out,
        "workers_used": workers,
    }


def run_until_complete(
    project_root: Path,
    vision_model: str,
    scoring_model: str,
    dry_run: bool,
    workers: int = DEFAULT_WORKERS,
    data_split: str = "train",
) -> None:
    total_successful = 0
    total_failed = 0
    batches_run = 0

    while True:
        stats = run_labeling(
            project_root=project_root,
            batch_size=RUN_UNTIL_COMPLETE_BATCH_SIZE,
            vision_model=vision_model,
            scoring_model=scoring_model,
            dry_run=dry_run,
            show_env_warnings=batches_run == 0,
            workers=workers,
            data_split=data_split,
        )

        if stats["batch_number"] == 0 and stats["successful"] == 0 and stats["failed"] == 0:
            print("No new unlabeled images found. Nothing to process.")
            break

        print_batch_summary(stats, data_split=data_split)
        print()

        total_successful += stats["successful"]
        total_failed += stats["failed"]
        batches_run += 1

        if stats["remaining_unlabeled"] == 0:
            break
        if stats["successful"] == 0 and stats["failed"] > 0:
            print(
                "Stopping: no successful labels in this batch. "
                "Fix errors and rerun to retry failed images."
            )
            break

    print(
        f"All batches finished. Batches run: {batches_run}, "
        f"total successful: {total_successful}, total failed: {total_failed}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LangGraph condition labeling pipeline.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Maximum number of unlabeled images to process in this run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip model calls and generate placeholder outputs to validate CSV pipeline behavior.",
    )
    parser.add_argument(
        "--run-until-complete",
        action="store_true",
        help=(
            "Process the dataset in repeated batches of 500 until all images are labeled."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=(
            f"Number of parallel worker threads (default: {DEFAULT_WORKERS}). "
            f"Safe recommendation: {RECOMMENDED_WORKERS}. "
            "Do not run multiple script processes at the same time."
        ),
    )
    parser.add_argument(
        "--data-split",
        choices=VALID_DATA_SPLITS,
        default="train",
        help=(
            "Dataset split to label: train (data/train, condition_labels_master.csv) "
            "or test (data/test, condition_labels_test_master.csv)."
        ),
    )
    args = parser.parse_args()

    load_dotenv()
    root = Path(__file__).resolve().parents[1]
    vision_model_name = os.getenv("GEMINI_VISION_MODEL", "gemini-1.5-flash")
    scoring_model_name = os.getenv("GEMINI_SCORING_MODEL", "gemini-1.5-flash")
    try:
        if args.run_until_complete:
            run_until_complete(
                project_root=root,
                vision_model=vision_model_name,
                scoring_model=scoring_model_name,
                dry_run=args.dry_run,
                workers=args.workers,
                data_split=args.data_split,
            )
        else:
            stats = run_labeling(
                project_root=root,
                batch_size=args.batch_size,
                vision_model=vision_model_name,
                scoring_model=scoring_model_name,
                dry_run=args.dry_run,
                workers=args.workers,
                data_split=args.data_split,
            )
            if stats["batch_number"] == 0 and stats["successful"] == 0 and stats["failed"] == 0:
                print("No new unlabeled images found. Nothing to process.")
            else:
                print_batch_summary(stats, data_split=args.data_split)
    except Exception as exc:
        print(f"Pipeline failed: {exc}")
        sys.exit(1)
