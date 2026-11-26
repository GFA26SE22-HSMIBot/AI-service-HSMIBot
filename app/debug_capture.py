"""Optional debug frame dumps for live Fire/Face workers.

Enabled only when settings opt in. Face crops go under a dedicated private
directory and are never written unless explicitly requested. No tokens/keys
are logged or embedded in filenames.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

log = logging.getLogger("hsmibot.debug_capture")


class DebugCapture:
    """Rate-limited JPEG dumps for offline diagnosis."""

    def __init__(
        self,
        root: str | Path,
        *,
        enabled: bool = False,
        allow_faces: bool = False,
        min_interval_sec: float = 2.0,
        max_files: int = 200,
    ) -> None:
        self.enabled = bool(enabled)
        self.allow_faces = bool(allow_faces)
        self.min_interval_sec = max(0.5, float(min_interval_sec))
        self.max_files = max(10, int(max_files))
        self.root = Path(root)
        self._lock = threading.Lock()
        self._last_write: dict[str, float] = {}
        if self.enabled:
            self.fire_dir = self.root / "fire"
            self.face_dir = self.root / "face_private"
            try:
                self.fire_dir.mkdir(parents=True, exist_ok=True)
                if self.allow_faces:
                    self.face_dir.mkdir(parents=True, exist_ok=True)
                log.info(
                    "debug_capture enabled root=%s faces=%s",
                    self.root, self.allow_faces,
                )
            except OSError as exc:
                log.warning("debug_capture disabled; cannot create %s (%s)", self.root, type(exc).__name__)
                self.enabled = False

    def save_fire(
        self,
        frame: np.ndarray,
        frame_id: str,
        boxes: Iterable[tuple[str, float, tuple[int, int, int, int]]] = (),
        tag: str = "frame",
    ) -> Optional[Path]:
        if not self.enabled:
            return None
        return self._save(self.fire_dir, frame, frame_id, boxes, tag=tag, channel="fire")

    def save_face(
        self,
        frame: np.ndarray,
        frame_id: str,
        boxes: Iterable[tuple[str, float, tuple[int, int, int, int]]] = (),
        tag: str = "frame",
    ) -> Optional[Path]:
        if not self.enabled or not self.allow_faces:
            return None
        return self._save(self.face_dir, frame, frame_id, boxes, tag=tag, channel="face")

    def _save(
        self,
        directory: Path,
        frame: np.ndarray,
        frame_id: str,
        boxes: Iterable[tuple[str, float, tuple[int, int, int, int]]],
        *,
        tag: str,
        channel: str,
    ) -> Optional[Path]:
        now = time.monotonic()
        key = f"{channel}:{tag}"
        with self._lock:
            last = self._last_write.get(key, 0.0)
            if now - last < self.min_interval_sec:
                return None
            self._last_write[key] = now
            self._prune(directory)
        canvas = frame.copy()
        for label, score, (x1, y1, x2, y2) in boxes:
            color = (0, 0, 255) if "fire" in label.lower() else (0, 165, 255)
            if channel == "face":
                color = (80, 220, 80)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            text = f"{label}:{score:.2f}"
            cv2.putText(canvas, text, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        safe_id = "".join(ch for ch in frame_id if ch.isalnum())[:16] or "frame"
        path = directory / f"{int(time.time())}_{tag}_{safe_id}.jpg"
        try:
            ok = cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            return path if ok else None
        except OSError:
            return None

    def _prune(self, directory: Path) -> None:
        try:
            files = sorted(directory.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        except OSError:
            return
        excess = len(files) - self.max_files
        for path in files[: max(0, excess)]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
