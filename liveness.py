"""Multi-frame liveness signals from a video or burst of frames.

Cheap, model-free heuristics. Returns a score in [0, 1] and a breakdown.
Not certified PAD — augments, does not replace, dedicated anti-spoof.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


@dataclass
class LivenessReport:
    score: float
    frames_total: int
    frames_with_face: int
    identity_consistency: float   # mean cosine sim between consecutive frame embeddings
    motion_mean: float            # mean inter-frame pixel diff (0..1)
    motion_variance: float        # variance of motion (rejects looped/static)
    bbox_jitter: float            # std of face center position, normalized
    flags: list[str]


def sample_video_frames(video_path: Path, n: int = 10) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frames: list[np.ndarray] = []
    if total <= 0:
        # streaming-style: just read up to n frames
        for _ in range(n):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        return frames
    idxs = np.linspace(0, max(total - 1, 0), num=min(n, total)).astype(int)
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return frames


def _normalized_motion(prev: np.ndarray, curr: np.ndarray) -> float:
    g1 = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]))
    diff = cv2.absdiff(g1, g2).astype(np.float32) / 255.0
    return float(diff.mean())


def analyze(frames: Sequence[np.ndarray], face_app) -> LivenessReport:
    """Run face detection + embedding on each frame and compute signals."""
    flags: list[str] = []
    if len(frames) < 2:
        return LivenessReport(0.0, len(frames), 0, 0.0, 0.0, 0.0, 0.0,
                              ["insufficient_frames"])

    embeddings: list[np.ndarray] = []
    centers: list[tuple[float, float]] = []
    frames_with_face = 0
    for f in frames:
        faces = face_app.get(f)
        if not faces:
            continue
        face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        frames_with_face += 1
        embeddings.append(face.normed_embedding)
        cx = (face.bbox[0] + face.bbox[2]) / 2 / f.shape[1]
        cy = (face.bbox[1] + face.bbox[3]) / 2 / f.shape[0]
        centers.append((cx, cy))

    face_ratio = frames_with_face / len(frames)
    if face_ratio < 0.8:
        flags.append("face_missing_in_many_frames")

    # identity consistency
    if len(embeddings) >= 2:
        sims = [
            float(np.dot(embeddings[i], embeddings[i + 1]))
            for i in range(len(embeddings) - 1)
        ]
        identity_consistency = float(np.mean(sims))
    else:
        identity_consistency = 0.0
    if identity_consistency < 0.7 and len(embeddings) >= 2:
        flags.append("identity_drift_between_frames")

    # motion
    motions = [_normalized_motion(frames[i], frames[i + 1])
               for i in range(len(frames) - 1)]
    motion_mean = float(np.mean(motions)) if motions else 0.0
    motion_variance = float(np.var(motions)) if motions else 0.0
    if motion_mean < 0.005:
        flags.append("near_static_video")          # photo-of-a-photo
    if motion_mean > 0.2:
        flags.append("excessive_motion")           # camera shake / not a face capture

    # bbox jitter — real humans aren't perfectly still
    if len(centers) >= 3:
        cs = np.array(centers)
        bbox_jitter = float(cs.std(axis=0).mean())
    else:
        bbox_jitter = 0.0
    if bbox_jitter < 0.001 and motion_mean < 0.01:
        flags.append("suspiciously_static")

    # combine
    score = 0.0
    score += 0.35 * min(face_ratio / 0.9, 1.0)
    score += 0.30 * min(max(identity_consistency, 0.0), 1.0)
    score += 0.20 * min(motion_mean / 0.05, 1.0)
    score += 0.15 * min(motion_variance * 100, 1.0)
    if "near_static_video" in flags or "identity_drift_between_frames" in flags:
        score *= 0.5

    return LivenessReport(
        score=round(score, 3),
        frames_total=len(frames),
        frames_with_face=frames_with_face,
        identity_consistency=round(identity_consistency, 3),
        motion_mean=round(motion_mean, 4),
        motion_variance=round(motion_variance, 6),
        bbox_jitter=round(bbox_jitter, 4),
        flags=flags,
    )


def to_dict(r: LivenessReport) -> dict:
    return asdict(r)
