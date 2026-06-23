# Inference Service

FastAPI sidecar for CNN image analysis using `training/checkpoints/best.pt`.

## Local development (shared root venv)

```powershell
# From repo root (once)
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# Start API on port 8001
.\inference_service\run.ps1
```

Health check: http://127.0.0.1:8001/health

## POST /analyse

Request (remote URL or project-relative path):

```json
{ "image_url": "https://example.com/listing-photo.jpg" }
```

```json
{ "image_url": "data/train/balcony/101875683484689_2899475187058044__004_26729426433385462.jpg" }
```

Paths are resolved from the **project root** (`RealEstate_project/`). Backslashes are accepted on Windows. Paths with `..` or absolute paths are rejected.

Response (real-estate room):

```json
{ "room_type": "kitchen_dining", "condition_score": 4 }
```

Response (`not_real_estate` — Option B gating):

```json
{ "room_type": "not_real_estate", "condition_score": null }
```

### curl (Windows)

```powershell
curl -X POST http://127.0.0.1:8001/analyse ^
  -H "Content-Type: application/json" ^
  -d "{\"image_url\": \"data/test/balcony/101875683484689_2895189700819926__002_906537565757628.jpg\"}"
```

### PowerShell

```powershell
Invoke-RestMethod -Method POST -Uri http://127.0.0.1:8001/analyse `
  -ContentType "application/json" `
  -Body '{"image_url":"data/test/balcony/101875683484689_2895189700819926__002_906537565757628.jpg"}'
```

## Environment variables

Loaded from the project root `.env`:

| Variable | Default | Purpose |
|----------|---------|---------|
| `INFERENCE_CHECKPOINT` | `training/checkpoints/best.pt` | Model weights |
| `INFERENCE_CLASS_MAPS` | `training/class_maps.json` | Label maps |
| `INFERENCE_DEVICE` | `auto` | `cpu`, `cuda`, or `auto` |

## Tests

From repo root:

```powershell
.\venv\Scripts\python.exe -m pytest inference_service\tests\test_inference.py -q
```

## n8n

After the listing webhook receives `image_urls`, loop each URL and POST to `http://127.0.0.1:8001/analyse` to attach `room_type` and `condition_score`.
