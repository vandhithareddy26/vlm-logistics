"""
api/main.py
────────────
FastAPI inference service for VLM temporal operation prediction.

Endpoints:
  POST /predict       — Upload video, get structured JSON prediction
  GET  /health        — Liveness probe
  GET  /ready         — Readiness probe (model loaded check)
  GET  /metrics       — Basic inference counters

Production design:
  - Singleton model load at startup via lifespan context
  - Request-level error handling with structured error responses
  - Tempfile cleanup guaranteed via try/finally
  - Concurrent request limit via asyncio semaphore
"""

import asyncio
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from PIL import Image
from pydantic import BaseModel, Field

# Import from sibling packages (adjust path if needed)
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.vlm import VLMEngine
from data_pipeline import EntropyFrameSampler, OPERATION_CLASSES


# ── Config ────────────────────────────────────────────────────────────────────

CONFIG_PATH   = os.getenv("CONFIG_PATH", "configs/training_config.yaml")
ADAPTER_PATH  = os.getenv("ADAPTER_PATH", None)   # Set to checkpoint dir for fine-tuned
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT_REQUESTS", "4"))

with open(CONFIG_PATH) as f:
    CONFIG = yaml.safe_load(f)


# ── Global State ──────────────────────────────────────────────────────────────

_engine:  Optional[VLMEngine]       = None
_sampler: Optional[EntropyFrameSampler] = None
_semaphore: Optional[asyncio.Semaphore] = None
_stats = {
    "requests_total": 0,
    "requests_success": 0,
    "requests_error": 0,
    "avg_latency_ms": 0.0,
}


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine, _sampler, _semaphore
    logger.info("Starting VLM service — loading model...")

    _sampler   = EntropyFrameSampler(n_frames=CONFIG["data"]["frames_per_clip"])
    _semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    model_path   = CONFIG["model"]["base_id"]
    adapter_path = ADAPTER_PATH or os.getenv("ADAPTER_PATH")
    quantize     = True

    _engine = VLMEngine(
        model_path=model_path,
        adapter_path=adapter_path,
        quantize=quantize,
    )
    logger.info("Model ready — service accepting requests")
    yield
    logger.info("Shutting down VLM service")
    del _engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="VLM Temporal Operation Intelligence API",
    description=(
        "Vision-Language Model for temporal understanding of warehouse "
        "packaging operations. Classifies operations, detects temporal "
        "boundaries, and predicts next operations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class TemporalSegment(BaseModel):
    start_frame: int = Field(..., ge=1, le=200, description="Start frame (1-indexed)")
    end_frame:   int = Field(..., ge=1, le=200, description="End frame (inclusive)")


class PredictionResponse(BaseModel):
    clip_id:                   str
    dominant_operation:        str = Field(..., description=f"One of: {OPERATION_CLASSES}")
    temporal_segment:          TemporalSegment
    anticipated_next_operation: str
    confidence:                float = Field(..., ge=0.0, le=1.0)
    latency_ms:                int
    model_version:             str


class ErrorResponse(BaseModel):
    error:   str
    detail:  str
    clip_id: Optional[str] = None


# ── Video Frame Extractor ─────────────────────────────────────────────────────

def extract_frames_from_video(
    video_path: str,
    n_frames: int = 8,
    frame_size: int = 336,
) -> list[Image.Image]:
    """
    Load video, extract entropy-sampled frames, return PIL images.
    Raises ValueError if video cannot be decoded.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        raise ValueError("Video contains no frames")

    # Decode all frames (or cap at 250 for memory safety)
    raw_frames = []
    max_decode = min(total_frames, 250)
    for _ in range(max_decode):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (frame_size, frame_size), interpolation=cv2.INTER_LINEAR)
        raw_frames.append(frame)
    cap.release()

    if len(raw_frames) == 0:
        raise ValueError("No frames decoded from video")

    # Entropy-based sampling
    indices = _sampler.sample(raw_frames)

    return [
        Image.fromarray(cv2.cvtColor(raw_frames[i], cv2.COLOR_BGR2RGB))
        for i in indices
    ]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"])
async def health():
    return {"status": "ok", "timestamp": time.time()}


@app.get("/ready", tags=["ops"])
async def ready():
    if _engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    return {
        "status":  "ready",
        "model":   CONFIG["model"]["base_id"],
        "adapter": ADAPTER_PATH or "none (base model)",
        "device":  str(next(_engine.model.parameters()).device)
                   if _engine.model else "unknown",
    }


@app.get("/metrics", tags=["ops"])
async def metrics():
    return _stats


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    tags=["inference"],
)
async def predict(
    file: UploadFile = File(..., description="Video file (.mp4, .avi, .mov)"),
    clip_id: Optional[str] = Form(None, description="Optional clip identifier"),
):
    """
    Analyze a 5-second warehouse packaging video clip.

    Returns operation classification, temporal boundaries, and next-operation prediction.
    """
    if _engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not yet loaded"
        )

    # Validate file type
    allowed_types = {
        "video/mp4", "video/x-msvideo", "video/quicktime",
        "video/x-matroska", "application/octet-stream"
    }
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported content type: {file.content_type}. "
                   f"Allowed: mp4, avi, mov, mkv"
        )

    # Generate clip_id if not provided
    req_clip_id = clip_id or f"req_{uuid.uuid4().hex[:8]}"
    _stats["requests_total"] += 1

    async with _semaphore:
        tmp_path = None
        try:
            t_start = time.time()

            # Write upload to temp file
            suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
            tmp = tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix, dir="/tmp"
            )
            content = await file.read()
            tmp.write(content)
            tmp.close()
            tmp_path = tmp.name

            # Extract frames
            frames = extract_frames_from_video(
                tmp_path,
                n_frames=CONFIG["data"]["frames_per_clip"],
                frame_size=CONFIG["data"]["frame_size"],
            )

            # Run inference
            result = _engine.predict(frames, clip_id=req_clip_id)

            # Update stats
            latency = int((time.time() - t_start) * 1000)
            _stats["requests_success"] += 1
            n = _stats["requests_success"]
            _stats["avg_latency_ms"] = (
                (_stats["avg_latency_ms"] * (n - 1) + latency) / n
            )

            return PredictionResponse(
                clip_id                   = req_clip_id,
                dominant_operation        = result["dominant_operation"],
                temporal_segment          = TemporalSegment(
                    start_frame = result["temporal_segment"]["start_frame"],
                    end_frame   = result["temporal_segment"]["end_frame"],
                ),
                anticipated_next_operation = result["anticipated_next_operation"],
                confidence                = result["confidence"],
                latency_ms                = latency,
                model_version             = ADAPTER_PATH or CONFIG["model"]["base_id"],
            )

        except ValueError as e:
            _stats["requests_error"] += 1
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(e)
            )
        except Exception as e:
            _stats["requests_error"] += 1
            logger.exception(f"Prediction failed for {req_clip_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Internal prediction error: {type(e).__name__}"
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)


# ── Dev runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,   # Single worker — model is not fork-safe with GPU
    )
