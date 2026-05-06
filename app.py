"""FastAPI service for ID + selfie/video verification.

Endpoints
---------
GET  /            — minimal HTML test form
GET  /health      — Ollama reachability + models present + insightface ready
GET  /models      — available Ollama model names + default model
POST /verify      — multipart: id_image (image), capture (image or video)
                    optional fields: model, require_liveness ("true"/"false")

Privacy
-------
Uploads are streamed to a tempdir, processed, then deleted before responding.
Logs do not include image bytes, names, DOBs, or document numbers.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from pipeline import (
    OLLAMA_URL, VLM_MODEL, face_app, result_to_dict, verify,
)


MAX_IMAGE_BYTES = 25 * 1024 * 1024     # 25 MB
MAX_VIDEO_BYTES = 100 * 1024 * 1024    # 100 MB
ALLOWED_IMAGE_CT = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}
ALLOWED_VIDEO_CT = {"video/mp4", "video/quicktime", "video/webm", "video/x-matroska"}

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("verify.api")

app = FastAPI(title="Face/ID Verification", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- helpers ---------------------------------------------------------------

def _ext_from_ct(ct: str) -> str:
    return {
        "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
        "image/heic": ".heic", "image/heif": ".heif",
        "video/mp4": ".mp4", "video/quicktime": ".mov",
        "video/webm": ".webm", "video/x-matroska": ".mkv",
    }.get(ct, "")


async def _save_upload(file: UploadFile, dest_dir: Path,
                       allowed_cts: set[str], max_bytes: int) -> Path:
    if file.content_type not in allowed_cts:
        raise HTTPException(415, f"unsupported content_type: {file.content_type}")
    ext = _ext_from_ct(file.content_type) or Path(file.filename or "").suffix or ".bin"
    out = dest_dir / f"{uuid.uuid4().hex}{ext}"
    size = 0
    with out.open("wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(413, f"file too large (>{max_bytes} bytes)")
            f.write(chunk)
    return out


# ---- routes ----------------------------------------------------------------

_STATIC_DIR = Path(__file__).parent / "static"
_INDEX_HTML = (_STATIC_DIR / "index.html").read_text()
_KIOSK_HTML = (_STATIC_DIR / "kiosk.html").read_text()


@app.get("/", response_class=HTMLResponse)
def index():
    return _INDEX_HTML


@app.get("/kiosk", response_class=HTMLResponse)
def kiosk():
    return _KIOSK_HTML


@app.get("/health")
def health():
    out: dict = {"ollama_url": OLLAMA_URL, "default_model": VLM_MODEL}
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        out["ollama_reachable"] = True
        out["models_present"] = names
        out["default_model_present"] = VLM_MODEL in names
    except Exception as e:
        out["ollama_reachable"] = False
        out["error"] = str(e)
    try:
        face_app()
        out["insightface_ready"] = True
    except Exception as e:
        out["insightface_ready"] = False
        out["insightface_error"] = str(e)
    return out


_capability_cache: dict[str, list[str]] = {}  # digest -> capabilities


def _model_capabilities(name: str, digest: str) -> list[str]:
    cached = _capability_cache.get(digest)
    if cached is not None:
        return cached
    try:
        r = requests.post(f"{OLLAMA_URL}/api/show", json={"model": name}, timeout=5)
        r.raise_for_status()
        caps = r.json().get("capabilities") or []
    except Exception:
        caps = []
    _capability_cache[digest] = caps
    return caps


@app.get("/models")
def models():
    out: dict = {
        "ollama_url": OLLAMA_URL,
        "default_model": VLM_MODEL,
        "models": [],
        "ollama_reachable": False,
    }
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        raw = r.json().get("models", [])
        out["ollama_reachable"] = True

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            caps_list = list(ex.map(
                lambda m: _model_capabilities(m["name"], m.get("digest", m["name"])),
                raw,
            ))

        models_info = []
        for m, caps in zip(raw, caps_list):
            models_info.append({
                "name": m["name"],
                "size": m.get("size"),
                "family": (m.get("details") or {}).get("family"),
                "capabilities": caps,
                "vision": "vision" in caps,
            })
        out["models"] = models_info
        out["default_model_present"] = any(m["name"] == VLM_MODEL for m in models_info)
    except Exception as e:
        out["error"] = str(e)
    return out


@app.post("/verify")
async def verify_endpoint(
    id_image: UploadFile = File(...),
    capture: UploadFile = File(...),
    model: str | None = Form(default=None),
    require_liveness: str | None = Form(default=None),
):
    req_id = uuid.uuid4().hex[:12]
    started = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="verify_"))
    try:
        id_path = await _save_upload(id_image, tmp, ALLOWED_IMAGE_CT, MAX_IMAGE_BYTES)
        is_video_ct = (capture.content_type or "").startswith("video/")
        cap_path = await _save_upload(
            capture, tmp,
            ALLOWED_VIDEO_CT if is_video_ct else ALLOWED_IMAGE_CT,
            MAX_VIDEO_BYTES if is_video_ct else MAX_IMAGE_BYTES,
        )

        rl: bool | None = None
        if require_liveness is not None:
            rl = require_liveness.lower() in {"1", "true", "yes"}

        log.info("req=%s start kind=%s model=%s",
                 req_id, "video" if is_video_ct else "image", model or VLM_MODEL)

        result = verify(id_path, cap_path, model=model, require_liveness=rl)
        elapsed = int((time.time() - started) * 1000)
        log.info("req=%s done decision=%s sim=%s live=%s ms=%d",
                 req_id, result.decision, result.similarity,
                 result.liveness_score, elapsed)
        return JSONResponse({
            "request_id": req_id,
            "elapsed_ms": elapsed,
            **result_to_dict(result),
        })
    except HTTPException:
        raise
    except Exception as e:
        log.exception("req=%s failed: %s", req_id, e)
        raise HTTPException(500, f"verification failed: {e.__class__.__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
