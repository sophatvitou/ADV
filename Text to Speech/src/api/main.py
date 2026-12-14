"""FastAPI application and Web UI server for Khmer Spark-TTS-0.5B."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from src.tts_engine import SparkTTSEngine, TTSResult

STATIC_DIR = Path(__file__).resolve().parent / "static"

engine = SparkTTSEngine()
inference_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Graceful startup: stay running in `waiting_for_model` state if weights are not copied in yet
    await run_in_threadpool(engine.load, False)
    yield


app = FastAPI(
    title="Khmer Spark-TTS API",
    description=(
        "Fine-tuned Spark-TTS-0.5B text-to-speech service for Khmer "
        "(trained on djsamseng/openslr-khmer-tts-asr)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class TTSRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Khmer text to synthesize into speech.",
        examples=["ស្ពាន កំពង់ ចម្លង អ្នកលឿង នៅ ព្រៃវែង"],
    )
    temperature: float = Field(default=0.8, ge=0.1, le=1.5)
    top_k: int = Field(default=50, ge=1, le=200)
    top_p: float = Field(default=0.95, ge=0.1, le=1.0)
    max_new_audio_tokens: int = Field(default=1536, ge=64, le=2048)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


class TTSJsonResponse(BaseModel):
    text: str
    sample_rate: int
    duration_sec: float
    generation_time_sec: float
    real_time_factor: float
    num_semantic_tokens: int
    num_global_tokens: int
    attempts: int
    audio_wav_base64: str


async def _run_tts(req: TTSRequest) -> TTSResult:
    if not engine.is_loaded:
        missing = "; ".join(engine.missing_requirements) or "Model weights are not loaded."
        raise HTTPException(
            status_code=503,
            detail=f"Model not ready yet. {missing} Once files are in place, call POST /api/reload.",
        )
    try:
        async with inference_lock:
            return await run_in_threadpool(
                engine.synthesize,
                text=req.text,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                max_new_audio_tokens=req.max_new_audio_tokens,
                seed=req.seed,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    info = engine.info()
    return {
        "status": info["status"],
        "model_loaded": info["loaded"],
        "model_source": info["model_source"],
        "device": info["device"],
        "gpu_name": info["gpu_name"],
        "missing_requirements": info["missing_requirements"],
    }


@app.get("/api/info")
async def api_info() -> JSONResponse:
    return JSONResponse(content=engine.info())


@app.post("/api/reload")
async def reload_model() -> JSONResponse:
    """Reload weights from mounted ./models directory without restarting the container."""
    async with inference_lock:
        info = await run_in_threadpool(engine.reload)
    return JSONResponse(content=info)


@app.post(
    "/api/tts",
    responses={
        200: {
            "content": {"audio/wav": {}},
            "description": "Synthesized PCM-16 WAV audio.",
        }
    },
)
async def synthesize_wav(req: TTSRequest) -> Response:
    result = await _run_tts(req)
    rtf = round(result.generation_time_sec / max(result.duration_sec, 1e-3), 3)
    return Response(
        content=result.wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="khmer_tts.wav"',
            "X-Sample-Rate": str(result.sample_rate),
            "X-Duration-Seconds": str(result.duration_sec),
            "X-Generation-Time-Seconds": str(result.generation_time_sec),
            "X-Real-Time-Factor": str(rtf),
            "X-Semantic-Tokens": str(result.num_semantic_tokens),
            "X-Global-Tokens": str(result.num_global_tokens),
            "X-Attempts": str(result.attempts),
        },
    )


@app.post("/api/tts/json", response_model=TTSJsonResponse)
async def synthesize_json(req: TTSRequest) -> TTSJsonResponse:
    result = await _run_tts(req)
    rtf = round(result.generation_time_sec / max(result.duration_sec, 1e-3), 3)
    return TTSJsonResponse(
        text=result.text,
        sample_rate=result.sample_rate,
        duration_sec=result.duration_sec,
        generation_time_sec=result.generation_time_sec,
        real_time_factor=rtf,
        num_semantic_tokens=result.num_semantic_tokens,
        num_global_tokens=result.num_global_tokens,
        attempts=result.attempts,
        audio_wav_base64=base64.b64encode(result.wav_bytes).decode("ascii"),
    )
