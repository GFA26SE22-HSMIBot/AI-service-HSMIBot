"""Live fire/smoke worker — shares LatestFrameBuffer with face recognition.

Never opens a second MJPEG stream. Inference is single-threaded and drops stale
frames while busy so face tracking is not blocked.

Evidence: a JPEG ring (~5 FPS × 10s) is filled from the same buffer; on confirmed
fire the ring is encoded to MP4 (fallback: single JPEG).
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np
import requests

from .config import Settings
from .fire import FireDetection, FireSmokeEngine
from .fire_evidence_ring import EvidenceFrameRing, encode_mp4_from_jpegs
from .live_stream import LatestFrameBuffer

log = logging.getLogger("hsmibot.live_fire")


class FireLiveWorker:
    """Background fire loop owned by the Face AI process."""

    def __init__(
        self,
        settings: Settings,
        engine: FireSmokeEngine,
        buffer: LatestFrameBuffer,
    ) -> None:
        self._settings = settings
        self._engine = engine
        self._buffer = buffer
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._busy = False
        self._hit_streak = 0
        self._last_evidence_at = 0.0
        self._last_yolo_at = 0.0
        self._outbound = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fire-outbound")
        labels = [part.strip().lower() for part in settings.live_fire_alert_labels.split(",") if part.strip()]
        self._alert_labels = frozenset(labels or ("fire",))
        self._ring = EvidenceFrameRing(
            fps=settings.live_fire_evidence_fps,
            seconds=settings.live_fire_evidence_seconds,
        )

    def start(self) -> None:
        if not self._settings.live_fire_enabled:
            log.info("Live fire off (LIVE_FIRE_ENABLED=false)")
            return
        if not self._engine.loaded:
            log.error("Live fire enabled but fire model is not loaded")
            return
        if self._settings.live_robot_id <= 0 or not self._settings.live_gateway_key:
            log.error("Live fire enabled but LIVE_ROBOT_ID / LIVE_GATEWAY_KEY missing")
            return
        if not self._settings.live_backend_url:
            log.error("Live fire enabled but LIVE_BACKEND_URL missing")
            return
        self._thread = threading.Thread(target=self._loop, name="live-fire", daemon=True)
        self._thread.start()
        log.info(
            "Live fire started robot=%s yolo_fps=%.2f evidence_fps=%.2f×%.0fs input=%d labels=%s",
            self._settings.live_robot_id,
            self._settings.live_fire_fps,
            self._settings.live_fire_evidence_fps,
            self._settings.live_fire_evidence_seconds,
            self._settings.live_fire_input_size,
            sorted(self._alert_labels),
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._outbound.shutdown(wait=False, cancel_futures=True)

    def _loop(self) -> None:
        seq = 0
        # Tick at evidence FPS so the ring fills independently of YOLO (~1 FPS).
        evidence_interval = 1.0 / max(0.5, min(10.0, float(self._settings.live_fire_evidence_fps)))
        yolo_interval = 1.0 / max(0.2, min(5.0, float(self._settings.live_fire_fps)))
        next_at = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            wait = next_at - now
            if wait > 0 and self._stop.wait(wait):
                return
            next_at = time.monotonic() + evidence_interval
            jpeg, seq = self._buffer.take_if_newer(seq)
            if jpeg is None:
                continue
            self._ring.offer(jpeg)
            if self._busy:
                continue
            if time.monotonic() - self._last_yolo_at < yolo_interval:
                continue
            self._last_yolo_at = time.monotonic()
            self._busy = True
            try:
                self._process(jpeg)
            except Exception:  # noqa: BLE001
                log.exception("Live fire frame failed")
            finally:
                self._busy = False

    def _process(self, jpeg: bytes) -> None:
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        started = time.perf_counter()
        detections, (width, height) = self._engine.detect_frame(
            frame, input_size=self._settings.live_fire_input_size,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        fire_hits = [item for item in detections if item.label.lower() in self._alert_labels]
        captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self._relay_tracks(detections, width, height, captured_at, latency_ms)

        if fire_hits:
            self._hit_streak += 1
        else:
            self._hit_streak = 0
            return

        need = max(1, int(self._settings.live_fire_confirm_hits))
        if self._hit_streak < need:
            return

        now = time.monotonic()
        if now - self._last_evidence_at < float(self._settings.live_fire_evidence_interval_sec):
            return
        self._last_evidence_at = now
        best = max(fire_hits, key=lambda item: item.confidence)
        ring_frames = self._ring.snapshot(self._settings.live_fire_evidence_seconds)
        self._outbound.submit(
            self._ingest,
            jpeg,
            ring_frames,
            best,
            fire_hits,
            width,
            height,
            captured_at,
            latency_ms,
        )

    def _relay_tracks(
        self,
        detections: list[FireDetection],
        width: int,
        height: int,
        captured_at: str,
        latency_ms: int,
    ) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-fire/tracks"
        )
        tracks = []
        for index, item in enumerate(detections):
            x1, y1, x2, y2 = item.bbox
            tracks.append({
                "trackId": f"fire-{item.label}-{index}",
                "label": item.label,
                "classId": item.class_id,
                "confidence": item.confidence,
                "bbox": [
                    max(0.0, min(1.0, x1 / width)),
                    max(0.0, min(1.0, y1 / height)),
                    max(0.0, min(1.0, x2 / width)),
                    max(0.0, min(1.0, y2 / height)),
                ],
            })
        payload = {
            "capturedAt": captured_at,
            "frameId": uuid.uuid4().hex,
            "modelVersion": self._settings.fire_model_version,
            "latencyMs": latency_ms,
            "tracks": tracks,
        }
        try:
            resp = requests.post(
                url,
                json=payload,
                headers={
                    "X-Robot-Gateway-Key": self._settings.live_gateway_key,
                    "Content-Type": "application/json",
                },
                timeout=5,
            )
            if resp.status_code >= 300:
                log.warning("Fire track relay HTTP %s", resp.status_code)
        except requests.RequestException as exc:
            log.warning("Fire track relay failed: %s", type(exc).__name__)

    def _ingest(
        self,
        jpeg: bytes,
        ring_frames: list[bytes],
        best: FireDetection,
        all_hits: list[FireDetection],
        width: int,
        height: int,
        captured_at: str,
        latency_ms: int,
    ) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-fire/events"
        )
        x1, y1, x2, y2 = best.bbox
        event_key = f"live-fire:{self._settings.live_robot_id}:{int(time.time())}:{uuid.uuid4().hex[:8]}"
        bbox_norm = [
            max(0.0, min(1.0, x1 / width)),
            max(0.0, min(1.0, y1 / height)),
            max(0.0, min(1.0, x2 / width)),
            max(0.0, min(1.0, y2 / height)),
        ]
        detections_json = str([
            {
                "label": item.label,
                "classId": item.class_id,
                "confidence": item.confidence,
                "bbox": list(item.bbox),
            }
            for item in all_hits
        ]).replace("'", '"')
        data = {
            "eventKey": event_key,
            "label": best.label,
            "confidence": str(best.confidence),
            "bboxJson": str(bbox_norm).replace("'", '"'),
            "detectionsJson": detections_json,
            "modelVersion": self._settings.fire_model_version,
            "latencyMs": str(latency_ms),
            "capturedAt": captured_at,
        }
        files = {key: (None, value) for key, value in data.items()}

        frames = ring_frames if ring_frames else ([jpeg] if jpeg else [])
        mp4 = encode_mp4_from_jpegs(
            frames,
            fps=self._settings.live_fire_evidence_fps,
            max_edge=640,
        )
        if mp4:
            files["evidence"] = ("evidence.mp4", mp4, "video/mp4")
            evidence_kind = "VIDEO"
        else:
            log.warning("Fire MP4 encode failed; falling back to JPEG evidence")
            files["evidence"] = ("evidence.jpg", jpeg, "image/jpeg")
            evidence_kind = "IMAGE"

        try:
            resp = requests.post(
                url,
                headers={"X-Robot-Gateway-Key": self._settings.live_gateway_key},
                files=files,
                timeout=40,
            )
            if resp.status_code >= 300:
                log.warning("Fire ingest HTTP %s: %s", resp.status_code, resp.text[:200])
            else:
                log.info(
                    "FIRE_DETECTED conf=%.3f latency=%dms hits=%d evidence=%s frames=%d",
                    best.confidence, latency_ms, len(all_hits), evidence_kind, len(frames),
                )
        except requests.RequestException as exc:
            log.warning("Fire ingest failed: %s", type(exc).__name__)
