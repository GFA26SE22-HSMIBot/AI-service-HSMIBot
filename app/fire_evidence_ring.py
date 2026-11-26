"""JPEG ring buffer + browser-playable MP4 encode for live fire evidence clips."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional

import cv2
import numpy as np

log = logging.getLogger("hsmibot.live_fire")

_FFMPEG_CANDIDATES = (
    os.environ.get("FIRE_EVIDENCE_FFMPEG", "").strip(),
    "/app/bin/ffmpeg",
    "/usr/bin/ffmpeg",
    "ffmpeg",
)


def _resolve_ffmpeg() -> Optional[str]:
    for candidate in _FFMPEG_CANDIDATES:
        if not candidate:
            continue
        if candidate == "ffmpeg":
            found = shutil.which("ffmpeg")
            if found:
                return found
            continue
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


@dataclass(frozen=True)
class RingFrame:
    ts: float
    jpeg: bytes
    frame_id: str = ""


class EvidenceFrameRing:
    """Keep recent JPEG frames at a fixed sample rate for short evidence clips."""

    def __init__(self, fps: float = 5.0, seconds: float = 10.0) -> None:
        self._fps = max(0.5, float(fps))
        self._seconds = max(1.0, float(seconds))
        self._capacity = max(1, int(self._fps * self._seconds) + 2)
        self._interval = 1.0 / self._fps
        self._frames: Deque[RingFrame] = deque(maxlen=self._capacity)
        self._last_offer = 0.0
        self._lock = threading.Lock()

    def offer(self, jpeg: bytes, now: Optional[float] = None, frame_id: str = "") -> None:
        if not jpeg:
            return
        ts = time.monotonic() if now is None else now
        with self._lock:
            if ts - self._last_offer < self._interval * 0.85:
                return
            self._last_offer = ts
            self._frames.append(RingFrame(ts=ts, jpeg=jpeg, frame_id=frame_id or ""))

    def snapshot(self, window_sec: Optional[float] = None) -> list[bytes]:
        """Return JPEG frames within the trailing window (oldest → newest)."""
        return [item.jpeg for item in self.snapshot_meta(window_sec)]

    def snapshot_meta(self, window_sec: Optional[float] = None) -> list[RingFrame]:
        win = self._seconds if window_sec is None else max(1.0, float(window_sec))
        with self._lock:
            if not self._frames:
                return []
            newest = self._frames[-1].ts
            cutoff = newest - win
            return [item for item in self._frames if item.ts >= cutoff]

    def snapshot_around(
        self,
        center_ts: float,
        pre_sec: float,
        post_sec: float,
    ) -> list[bytes]:
        """Frames in [center_ts - pre, center_ts + post] (oldest → newest)."""
        lo = center_ts - max(0.0, float(pre_sec))
        hi = center_ts + max(0.0, float(post_sec))
        with self._lock:
            return [item.jpeg for item in self._frames if lo <= item.ts <= hi]


def encode_mp4_from_jpegs(
    jpegs: list[bytes],
    fps: float = 5.0,
    max_edge: int = 0,
) -> Optional[bytes]:
    """Encode JPEG frames to H.264 MP4 (yuv420p, faststart) for browser playback.

    ``max_edge<=0`` keeps source resolution (even dimensions for libx264).
    """
    if not jpegs:
        return None
    decoded: list[np.ndarray] = []
    target_w = target_h = 0
    for raw in jpegs:
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        if max_edge and max_edge > 0:
            scale = min(1.0, float(max_edge) / float(max(h, w)))
            if scale < 1.0:
                frame = cv2.resize(
                    frame,
                    (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)),
                    interpolation=cv2.INTER_AREA,
                )
        if target_w == 0:
            target_h, target_w = frame.shape[:2]
            target_w = max(2, target_w // 2 * 2)
            target_h = max(2, target_h // 2 * 2)
        if frame.shape[1] != target_w or frame.shape[0] != target_h:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        decoded.append(frame)
    if not decoded:
        return None

    rate = max(1.0, float(fps))
    ffmpeg = _resolve_ffmpeg()
    if ffmpeg:
        encoded = _encode_h264_ffmpeg(decoded, rate, ffmpeg)
        if encoded:
            return encoded
        log.warning("Fire evidence ffmpeg H.264 encode failed; refusing mp4v fallback (not browser-playable)")
        return None

    log.warning("ffmpeg not found; cannot produce browser-playable fire evidence MP4")
    return None


def _encode_h264_ffmpeg(frames: list[np.ndarray], fps: float, ffmpeg: str) -> Optional[bytes]:
    import tempfile

    work: Optional[Path] = None
    try:
        work = Path(tempfile.mkdtemp(prefix="fire-evid-"))
        for index, frame in enumerate(frames):
            path = work / f"frame_{index:05d}.jpg"
            if not cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85]):
                return None
        out = work / "evidence.mp4"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-framerate", str(fps),
            "-i", str(work / "frame_%05d.jpg"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-profile:v", "baseline",
            "-level", "3.0",
            "-movflags", "+faststart",
            "-an",
            str(out),
        ]
        completed = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
        if completed.returncode != 0 or not out.is_file() or out.stat().st_size <= 0:
            err = (completed.stderr or b"").decode("utf-8", "replace")[:300]
            log.warning("ffmpeg fire evidence encode rc=%s err=%s", completed.returncode, err)
            return None
        return out.read_bytes()
    except Exception:  # noqa: BLE001
        log.exception("Fire evidence ffmpeg encode failed")
        return None
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
