"""Verification pipeline. Reusable from CLI or FastAPI."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import logging
import os
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import requests
from insightface.app import FaceAnalysis

from liveness import analyze as analyze_liveness, sample_video_frames, to_dict as liveness_dict


log = logging.getLogger("verify.pipeline")

# ---- config ----------------------------------------------------------------


def _load_local_env() -> None:
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"\"", "'"}:
            value = value[1:-1]
        os.environ[key] = value


_load_local_env()

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://165.245.132.151:11434")
VLM_MODEL = os.environ.get("VLM_MODEL", "qwen3-vl:32b")
HTTP_TIMEOUT = int(os.environ.get("VLM_TIMEOUT", "180"))

MATCH_HIGH = float(os.environ.get("MATCH_HIGH", "0.50"))
MATCH_LOW = float(os.environ.get("MATCH_LOW", "0.30"))
LIVENESS_MIN = float(os.environ.get("LIVENESS_MIN", "0.55"))


# ---- VLM -------------------------------------------------------------------

ID_QUALITY_PROMPT = """You are a strict KYC quality gate inspecting a photo of an ID document.
Return JSON only:
{
 "id_card_visible": bool,
 "photo_on_id_visible": bool,
 "blur": "none|mild|severe",
 "glare": "none|mild|severe",
 "occlusion": "none|partial|heavy",
 "looks_like_screen_replay": bool,
 "looks_like_photocopy": bool,
 "fully_in_frame": bool,
 "notes": "short string"
}
Return ONLY the JSON, no prose."""

FACE_QUALITY_PROMPT = """You are a strict KYC quality gate inspecting a live face capture
(a selfie or a single frame from a selfie video). Return JSON only:
{
 "person_visible": bool,
 "face_centered": bool,
 "blur": "none|mild|severe",
 "occlusion": "none|partial|heavy",
 "wearing_sunglasses_or_mask": bool,
 "looks_like_screen_replay": bool,
 "looks_like_printed_photo": bool,
 "lighting_adequate": bool,
 "notes": "short string"
}
Return ONLY the JSON, no prose."""

LIVENESS_PROMPT = """You are an anti-spoofing reviewer. You will see several frames
sampled in time order from a short selfie video taken at a retail kiosk.
Decide whether the frames show a real, live person — not a photo on a phone screen,
a printed photo, a paper cutout, or a mask.

Look for:
- Screen artifacts: moiré, glare patterns, visible bezels, aliasing.
- Print artifacts: paper edges, flat shading, ink dots, glossy reflection.
- Mask/cutout: rigid features, skin/eye texture inconsistent, mouth/eyes not moving naturally.
- Natural cues that suggest a real person: micro-movement, blinking, subtle expression
  change, head pose change, consistent lighting on a 3D face.

Return JSON only:
{
 "is_live": bool,
 "confidence": "low|medium|high",
 "spoof_type": "none|screen_replay|printed_photo|cutout|mask|other",
 "evidence": ["short", "phrases"],
 "notes": "short string"
}
Return ONLY the JSON, no prose."""

MATCH_PROMPT = """You are comparing two images for a KYC identity check.
The FIRST image is a photo of an ID document. The SECOND image is a live selfie
frame of a person standing at a retail kiosk.

Decide whether the person on the ID and the person in the selfie are the same
individual. Be strict but tolerant of normal differences (age, hair, lighting,
angle, makeup, glasses on/off). Reject only if facial structure clearly differs.

Return JSON only:
{
 "same_person": bool,
 "confidence": "low|medium|high",
 "matching_features": ["short", "phrases"],
 "mismatched_features": ["short", "phrases"],
 "notes": "short string"
}
Return ONLY the JSON, no prose."""

OCR_PROMPT = """Extract data from this ID document. Return JSON only:
{
 "document_type": "passport|drivers_license|national_id|other|unknown",
 "full_name": string|null,
 "date_of_birth": "YYYY-MM-DD"|null,
 "document_number": string|null,
 "expiry_date": "YYYY-MM-DD"|null,
 "issuing_country": string|null,
 "readable": bool,
 "confidence": "low|medium|high"
}
Return ONLY the JSON."""


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def vlm(prompt: str, image_path: Path, model: Optional[str] = None) -> dict:
    return vlm_multi(prompt, [image_path], model=model)


def vlm_multi(prompt: str, image_paths: list[Path],
              model: Optional[str] = None) -> dict:
    payload = {
        "model": model or VLM_MODEL,
        "prompt": prompt,
        "images": [_b64(p) for p in image_paths],
        "stream": False,
        "format": "json",
    }
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    body = r.json()
    text = (body.get("response") or body.get("thinking") or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"_raw": text, "_parse_error": True}


# ---- Face ------------------------------------------------------------------

_face_app: FaceAnalysis | None = None
_face_app_lock = threading.Lock()


def face_app() -> FaceAnalysis:
    global _face_app
    if _face_app is not None:
        return _face_app
    with _face_app_lock:
        if _face_app is None:
            a = FaceAnalysis(name="buffalo_l")
            a.prepare(ctx_id=0, det_size=(640, 640))
            _face_app = a
        return _face_app


def largest_face(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) \
        if faces else None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---- Result types ----------------------------------------------------------

@dataclass
class VerificationResult:
    decision: str
    similarity: Optional[float]
    liveness_score: Optional[float]
    id_quality: dict = field(default_factory=dict)
    face_quality: dict = field(default_factory=dict)
    ocr: dict = field(default_factory=dict)
    liveness: Optional[dict] = None
    vlm_liveness: Optional[dict] = None
    vlm_match: Optional[dict] = None
    reasons: list[str] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    frames_analyzed: int = 0


# ---- Pipeline --------------------------------------------------------------

def _decide(id_quality: dict, face_quality: dict, similarity: Optional[float],
            liveness_score: Optional[float], vlm_liveness: Optional[dict],
            vlm_match: Optional[dict],
            require_liveness: bool) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if similarity is None:
        return "REJECT", ["face_match_unavailable"]

    # ID image checks
    if id_quality.get("id_card_visible") is False:
        reasons.append("no_id_card_visible")
    if id_quality.get("photo_on_id_visible") is False:
        reasons.append("id_photo_not_visible")
    if id_quality.get("looks_like_screen_replay"):
        reasons.append("id_possible_screen_replay")
    if id_quality.get("looks_like_photocopy"):
        reasons.append("id_possible_photocopy")
    if id_quality.get("blur") == "severe":
        reasons.append("id_severe_blur")
    if id_quality.get("glare") == "severe":
        reasons.append("id_severe_glare")
    if id_quality.get("occlusion") == "heavy":
        reasons.append("id_heavy_occlusion")
    if id_quality.get("fully_in_frame") is False:
        reasons.append("id_not_fully_in_frame")

    # Face capture checks
    if face_quality.get("person_visible") is False:
        reasons.append("no_person_visible")
    if face_quality.get("looks_like_screen_replay"):
        reasons.append("face_possible_screen_replay")
    if face_quality.get("looks_like_printed_photo"):
        reasons.append("face_possible_printed_photo")
    if face_quality.get("blur") == "severe":
        reasons.append("face_severe_blur")
    if face_quality.get("occlusion") == "heavy":
        reasons.append("face_heavy_occlusion")
    if face_quality.get("wearing_sunglasses_or_mask"):
        reasons.append("face_obscured_by_sunglasses_or_mask")

    if require_liveness:
        # VLM is the source of truth for liveness. Heuristic score is kept in
        # the response for diagnostics only.
        if vlm_liveness is None or "is_live" not in vlm_liveness:
            reasons.append("vlm_liveness_unavailable")
        elif vlm_liveness.get("is_live") is False:
            spoof = vlm_liveness.get("spoof_type") or "unknown"
            conf = vlm_liveness.get("confidence") or "unknown"
            reasons.append(f"vlm_detected_spoof:{spoof}:{conf}")

    if reasons:
        return "REJECT", reasons + [f"similarity={similarity:.3f}"]

    # Cross-check: InsightFace numeric match vs VLM visual match.
    insight_says_match = similarity >= MATCH_HIGH
    insight_says_mismatch = similarity < MATCH_LOW
    vlm_says_match = bool(vlm_match and vlm_match.get("same_person") is True)
    vlm_says_mismatch = bool(vlm_match and vlm_match.get("same_person") is False)
    vlm_conf = (vlm_match or {}).get("confidence")

    base_reasons = [f"similarity={similarity:.3f}"]
    if vlm_match and "same_person" in vlm_match:
        base_reasons.append(f"vlm_match={vlm_match.get('same_person')}:{vlm_conf}")

    # Hard reject when both matchers agree it's not the same person.
    if insight_says_mismatch and vlm_says_mismatch:
        return "REJECT", ["both_matchers_say_mismatch"] + base_reasons

    # Strong APPROVE only when both agree.
    if insight_says_match and vlm_says_match:
        return "APPROVE", base_reasons

    # Disagreement → REVIEW even if numeric match is strong.
    if insight_says_match and vlm_says_mismatch:
        return "REVIEW", ["matcher_disagreement:insight_match_vlm_mismatch"] + base_reasons
    if insight_says_mismatch and vlm_says_match:
        return "REVIEW", ["matcher_disagreement:insight_mismatch_vlm_match"] + base_reasons

    # Numeric match strong, VLM unavailable/low-confidence → keep APPROVE
    # but record that the cross-check was missing.
    if insight_says_match:
        if vlm_match is None or "same_person" not in vlm_match:
            return "APPROVE", ["vlm_match_unavailable"] + base_reasons
        return "APPROVE", base_reasons

    if insight_says_mismatch:
        return "REJECT", [f"similarity_below_low_threshold:{similarity:.3f}"] + base_reasons

    return "REVIEW", [f"similarity_in_review_band:{similarity:.3f}"] + base_reasons


def _read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"could not read image: {path}")
    return img


def _is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


def verify(id_path: Path, capture_path: Path,
           model: Optional[str] = None,
           require_liveness: Optional[bool] = None) -> VerificationResult:
    """Top-level verification.

    capture_path may be an image OR a video. If video, frames are sampled
    and liveness signals are computed.
    """
    import time
    t = {}

    is_video = _is_video(capture_path)
    if require_liveness is None:
        require_liveness = is_video       # only enforce when we have multi-frame input

    # 1. Quality gate (single representative frame)
    rep_frame_path = capture_path
    sampled_frames: list[np.ndarray] = []
    if is_video:
        sampled_frames = sample_video_frames(capture_path, n=10)
        if not sampled_frames:
            return VerificationResult("REJECT", None, None,
                                      reasons=["video_unreadable"])
        # write middle frame to temp for VLM
        mid = sampled_frames[len(sampled_frames) // 2]
        rep_frame_path = capture_path.with_suffix(".rep.jpg")
        cv2.imwrite(str(rep_frame_path), mid)

    # Prepare liveness frames on disk before fanning out (so the VLM call
    # has its inputs ready). These frames feed both the heuristic later and
    # the VLM liveness call below.
    vlm_liveness_frame_paths: list[Path] = []
    if is_video and sampled_frames:
        n = min(5, len(sampled_frames))
        idxs = np.linspace(0, len(sampled_frames) - 1, num=n).astype(int)
        for k, i in enumerate(idxs):
            p = capture_path.with_suffix(f".live{k}.jpg")
            cv2.imwrite(str(p), sampled_frames[int(i)])
            vlm_liveness_frame_paths.append(p)

    # 1. Run all VLM calls in parallel — they're independent network-bound
    # requests to Ollama. Total wall time ≈ slowest single call instead of sum.
    def _timed(fn, *args, **kwargs):
        s = time.time()
        try:
            return fn(*args, **kwargs), int((time.time() - s) * 1000), None
        except Exception as e:
            return None, int((time.time() - s) * 1000), e

    vlm_jobs: dict[str, callable] = {
        "face_quality": lambda: vlm(FACE_QUALITY_PROMPT, rep_frame_path, model=model),
        "id_quality":   lambda: vlm(ID_QUALITY_PROMPT, id_path, model=model),
        "vlm_match":    lambda: vlm_multi(MATCH_PROMPT, [id_path, rep_frame_path], model=model),
        "ocr":          lambda: vlm(OCR_PROMPT, id_path, model=model),
    }
    if vlm_liveness_frame_paths:
        vlm_jobs["vlm_liveness"] = lambda: vlm_multi(
            LIVENESS_PROMPT, vlm_liveness_frame_paths, model=model
        )

    fan_out_t0 = time.time()
    results: dict[str, dict | None] = {k: None for k in vlm_jobs}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(vlm_jobs)) as ex:
        futures = {ex.submit(_timed, fn): name for name, fn in vlm_jobs.items()}
        for fut in concurrent.futures.as_completed(futures):
            name = futures[fut]
            res, ms, err = fut.result()
            t[f"{name}_vlm_ms"] = ms
            if err is not None:
                log.warning("vlm call %s failed after %dms: %s", name, ms, err)
            results[name] = res
    t["vlm_fanout_ms"] = int((time.time() - fan_out_t0) * 1000)

    face_quality = results["face_quality"] or {}
    id_quality = results["id_quality"] or {}
    vlm_match = results["vlm_match"]
    ocr = results["ocr"] or {}
    vlm_liveness = results.get("vlm_liveness")

    # 3. Face match
    t0 = time.time()
    app = face_app()
    id_img = _read_image(id_path)
    id_faces = app.get(id_img)
    id_face = largest_face(id_faces)

    if is_video:
        liveness = analyze_liveness(sampled_frames, app)
        # use averaged embedding from frames where a face was found
        embs = []
        for f in sampled_frames:
            faces = app.get(f)
            face = largest_face(faces)
            if face is not None:
                embs.append(face.normed_embedding)
        capture_emb = (np.mean(embs, axis=0) if embs else None)
        if capture_emb is not None:
            capture_emb = capture_emb / np.linalg.norm(capture_emb)
        liveness_score = liveness.score
        liveness_dump = liveness_dict(liveness)
        frames_analyzed = liveness.frames_total
    else:
        sel_img = _read_image(capture_path)
        sel_faces = app.get(sel_img)
        sel_face = largest_face(sel_faces)
        capture_emb = sel_face.normed_embedding if sel_face is not None else None
        liveness_score = None
        liveness_dump = None
        frames_analyzed = 1

    similarity = None
    if id_face is not None and capture_emb is not None:
        similarity = cosine(id_face.normed_embedding, capture_emb)
    t["face_ms"] = int((time.time() - t0) * 1000)

    # 4. Decide
    decision, reasons = _decide(
        id_quality if isinstance(id_quality, dict) else {},
        face_quality if isinstance(face_quality, dict) else {},
        similarity, liveness_score,
        vlm_liveness if isinstance(vlm_liveness, dict) else None,
        vlm_match if isinstance(vlm_match, dict) else None,
        require_liveness,
    )

    # cleanup temp frames written for the VLM
    if is_video and rep_frame_path != capture_path and rep_frame_path.exists():
        try:
            rep_frame_path.unlink()
        except OSError:
            pass
    for p in vlm_liveness_frame_paths:
        try:
            p.unlink()
        except OSError:
            pass

    return VerificationResult(
        decision=decision,
        similarity=similarity,
        liveness_score=liveness_score,
        id_quality=id_quality if isinstance(id_quality, dict) else {"_raw": id_quality},
        face_quality=face_quality if isinstance(face_quality, dict) else {"_raw": face_quality},
        ocr=ocr if isinstance(ocr, dict) else {"_raw": ocr},
        liveness=liveness_dump,
        vlm_liveness=vlm_liveness if isinstance(vlm_liveness, dict) else None,
        vlm_match=vlm_match if isinstance(vlm_match, dict) else None,
        reasons=reasons,
        timings_ms=t,
        frames_analyzed=frames_analyzed,
    )


def result_to_dict(r: VerificationResult) -> dict:
    return asdict(r)
