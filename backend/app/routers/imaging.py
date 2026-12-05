import json
from typing import Literal

from anyio import CapacityLimiter, WouldBlock, to_thread
from fastapi import APIRouter, HTTPException, Request

from ..ml.imaging import ARTIFACT, LIMITATION, MAX_IMAGE_BYTES, MAX_VOLUME_BYTES, artifact, is_raster, predict_scan

router = APIRouter(prefix="/imaging", tags=["Research imaging"])
_upload_slots = CapacityLimiter(2)
EXTERNAL_REPORT = ARTIFACT.with_name("imaging_external_validation.json")
GRMPY_REPORT = ARTIFACT.with_name("imaging_grmpy_validation.json")


def matched_report(path, model_hash):
    try:
        report = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    return report if report["model_sha256"] == model_hash else None


@router.get("/benchmark")
def benchmark():
    model = artifact()
    return {"default_operating_point": "standard", "operating_points": ["standard", "high_sensitivity"],
            "reported_operating_point": "high_sensitivity", "modalities": model["modalities"],
            "external_validation": matched_report(EXTERNAL_REPORT, model["artifact_sha256"]),
            "grmpy_validation": matched_report(GRMPY_REPORT, model["artifact_sha256"]),
            "limitation": LIMITATION}


@router.post("/predict")
async def predict(request: Request, operating_point: Literal["high_sensitivity", "standard"] = "standard"):
    """Accept raw PNG/JPEG or NIfTI-1 bytes. Uploads stay in process memory."""
    try:
        _upload_slots.acquire_nowait()
    except WouldBlock:
        raise HTTPException(429, "Two scans are already processing. Please retry shortly.")
    try:
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_VOLUME_BYTES:
                raise HTTPException(413, "Files must be at most 64 MiB.")
            data.extend(chunk)
            if is_raster(data) and len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "PNG and JPEG inputs must be at most 8 MiB.")
        try:
            return await to_thread.run_sync(predict_scan, bytes(data), operating_point)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    finally:
        _upload_slots.release()
