from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

_service_dir = Path(__file__).resolve().parents[1]
_project_root = _service_dir.parent
load_dotenv(_project_root / ".env")
load_dotenv(_service_dir / ".env", override=False)

from . import inference  # noqa: E402
from .schemas import AnalyseRequest, AnalyseResponse, HealthResponse  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    inference.initialize_model()
    yield


app = FastAPI(title="Inference Service", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/analyse", response_model=AnalyseResponse)
def analyse(req: AnalyseRequest) -> AnalyseResponse:
    try:
        result = inference.analyse_image_url(req.image_url)
    except inference.InvalidImageUrlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except inference.ImageNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except inference.ImageDownloadTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except inference.ImageDownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except inference.InvalidImageContentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return AnalyseResponse(
        room_type=str(result["room_type"]),
        condition_score=result["condition_score"],
    )
