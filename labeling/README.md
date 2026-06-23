# Labeling Pipeline

LangGraph workflow that labels property images with **room type**, a **condition description**, and a **condition score (1–5)** using two Gemini models. Output is written to master CSV files and per-batch CSVs for downstream training manifest generation.

## How it works

```mermaid
flowchart LR
  images["data/train or data/test"] --> scan["Scan unlabeled images"]
  scan --> graph["LangGraph StateGraph"]
  graph --> vision["Vision node\n(Gemini vision model)"]
  vision --> score["Score node\n(Gemini scoring model)"]
  score --> rules["Rules node\nconfidence + review flags"]
  rules --> csv["Master CSV +\nbatch CSV"]
```

For each image the pipeline:

1. **Describes** visible condition with the vision model (`GEMINI_VISION_MODEL`).
2. **Scores** condition 1–5 from that description with the scoring model (`GEMINI_SCORING_MODEL`).
3. **Applies rules** — e.g. `not_real_estate` skips scoring; score `5` requires renovation/modern signals; low confidence → `needs_review`.

Images are discovered under `data/train/<room_type>/` or `data/test/<room_type>/`. Already-labeled paths (by `image_id` hash) are skipped.

## Environment variables

Read from the project root `.env` (see [.env.example](../.env.example)):

| Variable | Description |
|----------|-------------|
| `GOOGLE_API_KEY` | Gemini API key (required) |
| `GEMINI_VISION_MODEL` | Vision/description model (default: `gemini-1.5-flash`) |
| `GEMINI_SCORING_MODEL` | Condition scoring model (default: `gemini-1.5-flash`) |
| `LANGSMITH_TRACING` | Optional LangSmith tracing (`true` / `false`) |
| `LANGSMITH_API_KEY` | LangSmith API key (when tracing enabled) |
| `LANGSMITH_PROJECT` | LangSmith project name |

```powershell
# From repo root
copy .env.example .env
# Edit GOOGLE_API_KEY and model names
```

`.env` is git-ignored. Never commit API keys.

## Run locally

Use the root virtual environment (includes `langgraph`, `langchain-google-genai`, etc.):

```powershell
# From repo root
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Label one batch (default: 500 images from data/train)
python labeling\langgraph_condition_labeler.py

# Label entire train split in repeated batches of 500
python labeling\langgraph_condition_labeler.py --run-until-complete

# Label test split
python labeling\langgraph_condition_labeler.py --data-split test --run-until-complete

# Validate CSV pipeline without API calls
python labeling\langgraph_condition_labeler.py --dry-run --batch-size 10
```

### CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--batch-size` | `500` | Max unlabeled images per run |
| `--run-until-complete` | off | Repeat batches until dataset is labeled |
| `--workers` | `1` | Parallel threads (recommended: `3`; do not run multiple processes) |
| `--data-split` | `train` | `train` or `test` |
| `--dry-run` | off | Skip Gemini calls; write placeholder rows |

## Outputs

| Path | Description |
|------|-------------|
| `labeling/condition_labels_master.csv` | Train split master labels |
| `labeling/condition_labels_test_master.csv` | Test split master labels |
| `labeling/batches/batch_NNN.csv` | Per-batch train outputs |
| `labeling/batches_test/batch_NNN.csv` | Per-batch test outputs |
| `labeling/failed_images.csv` | Train images that failed processing |
| `labeling/failed_images_test.csv` | Test images that failed processing |

Master CSV columns: `image_id`, `image_path`, `room_type`, `description`, `condition_score`, `confidence`, `needs_review`, `status`, `reviewed_score`, `notes`.

**Git:** only `langgraph_condition_labeler.py` is tracked. CSV outputs and `batches/` folders are git-ignored (regenerate locally or store externally).

## Room types

`balcony`, `bathroom`, `bedroom`, `building_exterior`, `garden`, `kitchen_dining`, `living_room`, `not_real_estate`

## Next step

After labeling, build training manifests:

```powershell
python training\prepare_dataset.py --data-split both
```

See [training/README.md](../training/README.md).

## Project structure

```
labeling/
├── langgraph_condition_labeler.py   # LangGraph pipeline + CLI
├── condition_labels_master.csv      # Generated (git-ignored)
├── condition_labels_test_master.csv   # Generated (git-ignored)
├── batches/                         # Generated (git-ignored)
├── batches_test/                    # Generated (git-ignored)
├── failed_images.csv                # Generated (git-ignored)
└── README.md
```
