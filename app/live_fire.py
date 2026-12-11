"""Live fire worker — shares LatestFrameBuffer with face recognition.

Never opens a second MJPEG stream. Inference is single-threaded and drops stale
frames while busy so face tracking is not blocked. Vision alerts are fire-only.

Native pad-only inference is gated by LIVE_FIRE_NATIVE_PIPELINE + dynamic ONNX.
Confirm uses sliding window K/N with spatial episodes (NORMAL/SUSPECTED/CONFIRMED/RESOLVED).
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
from .debug_capture import DebugCapture
from .fire import FireDetection, FireDetectStats, FireSmokeEngine
from .fire_episode import EpisodeTracker, FireEpisode, HitSample
from .fire_evidence_ring import EvidenceFrameRing, encode_mp4_from_jpegs
from .camera_stream import LatestFrameBuffer, received_at
from .resource_stats import ResourceMonitor

log = logging.getLogger("hsmibot.live_fire")


class FireLiveWorker:
    """Background fire loop owned by the Face AI process."""

    def __init__(
        self,
        settings: Settings,
        engine: FireSmokeEngine,
        buffer: LatestFrameBuffer,
        emergency_publisher=None,
        *, vision=None, dispatch=None,
    ) -> None:
        self._vision = vision
        self._dispatch = dispatch
        self._settings = settings
        self._engine = engine
        self._buffer = buffer
        self._emergency_publisher = emergency_publisher
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._busy = False
        self._last_yolo_at = 0.0
        self._frame_counter = 0
        self._fps_window_start = time.monotonic()
        self._fps_count = 0
        self._measured_fps = 0.0
        self._shape_log_counter = 0
        self._sensor_hint = False
        # Separate pools so MP4 encode never stalls the next JPEG alert POST.
        self._outbound = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fire-outbound")
        self._legacy_relay = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fire-overlay")
        self._legacy_relay_task = None
        self._alert_outbound = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fire-alert")
        self._encode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fire-encode")
        # Vision product is fire-only; ignore any legacy smoke entries in ALERT_LABELS.
        labels = [
            part.strip().lower()
            for part in settings.live_fire_alert_labels.split(",")
            if part.strip() and part.strip().lower() == "fire"
        ]
        self._alert_labels = frozenset(labels or ("fire",))
        self._ring = EvidenceFrameRing(
            fps=settings.live_fire_evidence_fps,
            seconds=max(
                settings.live_fire_evidence_seconds,
                settings.live_fire_evidence_pre_sec + settings.live_fire_evidence_post_sec + 2.0,
            ),
        )
        self._episodes = EpisodeTracker(
            confirm_hits=settings.live_fire_confirm_hits,
            fire_confirm_hits=settings.live_fire_fire_confirm_hits,
            window_frames=settings.live_fire_confirm_window_frames,
            window_sec=settings.live_fire_confirm_window_sec,
            cluster_iou=settings.live_fire_cluster_iou,
            resolve_sec=settings.live_fire_resolve_sec,
            evidence_interval_sec=settings.live_fire_evidence_interval_sec,
            sensor_confirm_hits=settings.live_fire_sensor_confirm_hits,
        )
        self._debug = DebugCapture(
            settings.debug_dump_dir,
            enabled=settings.live_debug and settings.live_debug_dump,
            allow_faces=False,
            min_interval_sec=settings.debug_dump_interval_sec,
        )
        self._resources = ResourceMonitor()
        self._input_mode = self._resolve_input_mode()

    def _resolve_input_mode(self) -> str:
        mode = (self._settings.live_fire_input_mode or "letterbox").strip().lower()
        if not self._settings.live_fire_native_pipeline:
            return "letterbox"
        if mode == "native":
            if not self._engine.supports_native:
                log.error(
                    "LIVE_FIRE_NATIVE_PIPELINE=true but model %s is not dynamic; "
                    "refusing silent 320 fallback — staying on letterbox until dyn ONNX is deployed",
                    self._engine.model_name,
                )
                return "letterbox"
            return "native"
        return "letterbox"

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
            "Live fire started robot=%s yolo_fps=%.2f evidence_fps=%.2f×%.0fs "
            "mode=%s native_flag=%s input_size=%d labels=%s "
            "fire_confirm=%d/%d window=%.1fs jpeg_first=%s async_mp4=%s debug=%s",
            self._settings.live_robot_id,
            self._settings.live_fire_fps,
            self._settings.live_fire_evidence_fps,
            self._settings.live_fire_evidence_seconds,
            self._input_mode,
            self._settings.live_fire_native_pipeline,
            self._settings.live_fire_input_size,
            sorted(self._alert_labels),
            self._settings.live_fire_fire_confirm_hits,
            self._settings.live_fire_confirm_window_frames,
            self._settings.live_fire_confirm_window_sec,
            self._settings.live_fire_jpeg_first,
            self._settings.live_fire_async_mp4,
            self._settings.live_debug,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._legacy_relay.shutdown(wait=False, cancel_futures=True)
        self._outbound.shutdown(wait=False, cancel_futures=True)
        self._alert_outbound.shutdown(wait=True)
        self._encode_pool.shutdown(wait=True)

    def set_sensor_hint(self, active: bool) -> None:
        """Soft fusion from BE/env — reduces confirm hits when True."""
        self._sensor_hint = bool(active)

    def _loop(self) -> None:
        seq = 0
        evidence_interval = 1.0 / max(0.5, min(10.0, float(self._settings.live_fire_evidence_fps)))
        yolo_interval = 1.0 / max(0.2, min(5.0, float(self._settings.live_fire_fps)))
        next_at = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            wait = next_at - now
            if wait > 0 and self._stop.wait(wait):
                return
            next_at = time.monotonic() + evidence_interval
            jpeg, current_seq, offered_at = self._buffer.take_latest()
            if jpeg is None or current_seq == seq:
                # Still resolve quiet episodes.
                for ep in self._episodes.mark_resolved_if_quiet():
                    self._outbound.submit(self._emit_lifecycle, ep, "RESOLVED")
                continue
            seq = current_seq
            frame_id_preview = f"{self._frame_counter + 1:08d}"
            self._ring.offer(jpeg, frame_id=frame_id_preview)
            if self._busy:
                continue
            if time.monotonic() - self._last_yolo_at < yolo_interval:
                continue
            self._last_yolo_at = time.monotonic()
            self._busy = True
            try:
                self._process(jpeg, buffer_seq=seq, captured_at=received_at(offered_at))
            except Exception:  # noqa: BLE001
                log.exception("Live fire frame failed")
            finally:
                self._busy = False

    def _note_fps(self) -> float:
        self._fps_count += 1
        elapsed = time.monotonic() - self._fps_window_start
        if elapsed >= 5.0:
            self._measured_fps = self._fps_count / elapsed
            self._fps_count = 0
            self._fps_window_start = time.monotonic()
        return self._measured_fps

    def _letterbox_size(self) -> int | None:
        size = int(self._settings.live_fire_input_size or 0)
        if self._input_mode == "native" or size <= 0:
            return None
        return size

    def _process(self, jpeg: bytes, buffer_seq: int = 0, captured_at: Optional[str] = None) -> None:
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        self._frame_counter += 1
        frame_id = f"{self._frame_counter:08d}"
        measured_fps = self._note_fps()
        started = time.perf_counter()
        conf = self._settings.effective_live_fire_confidence
        want_stats = self._settings.live_debug or self._settings.fire_debug
        letterbox_size = self._letterbox_size()
        try:
            if want_stats:
                detections, (width, height), stats = self._engine.detect_frame(
                    frame,
                    input_size=letterbox_size,
                    conf_threshold=conf,
                    return_stats=True,
                    input_mode=self._input_mode,
                )
            else:
                detections, (width, height) = self._engine.detect_frame(
                    frame,
                    input_size=letterbox_size,
                    conf_threshold=conf,
                    input_mode=self._input_mode,
                )
                stats = None
        except RuntimeError as exc:
            # Native/dynamic mismatch — log clearly, skip frame, never fall back to 320.
            log.error("Live fire infer skipped: %s", exc)
            return

        latency_ms = int((time.perf_counter() - started) * 1000)
        self._shape_log_counter += 1
        if stats is not None and self._shape_log_counter % 30 == 1:
            log.info(
                "fire_shape src=%dx%d tensor=%dx%d scale=%.4f pad=(%d,%d) mode=%s seq=%d",
                stats.src_width, stats.src_height, stats.tensor_width, stats.tensor_height,
                stats.scale, stats.pad_x, stats.pad_y, stats.input_mode, buffer_seq,
            )

        alert_hits = [item for item in detections if item.label.lower() in self._alert_labels]
        other_hits = [item for item in detections if item.label.lower() not in self._alert_labels]
        detected_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        captured_at = captured_at or detected_at

        lifecycle, episode, ingest_sample, drop_reason = self._episodes.update(
            alert_hits,
            frame_id=frame_id,
            jpeg=jpeg,
            captured_at=captured_at,
            sensor_hint=self._sensor_hint,
        )
        for ep in self._episodes.mark_resolved_if_quiet():
            self._outbound.submit(self._emit_lifecycle, ep, "RESOLVED")

        if ingest_sample is not None and episode is not None and drop_reason == "none" and self._emergency_publisher is not None:
            self._emergency_publisher.publish({
                "eventId": uuid.uuid4().hex,
                "eventType": "FIRE_DETECTED",
                "source": "AI_SERVICE",
                "robotId": self._settings.live_robot_id,
                "episodeId": episode.episode_id,
                "confidence": ingest_sample.detection.confidence,
                "detectedAt": detected_at,
            })

        be_status = "skipped"
        if self._vision is not None:
            overlay = []
            for index, item in enumerate(detections):
                x1, y1, x2, y2 = item.bbox
                overlay.append({
                    "type": item.label.upper(), "trackId": f"{item.label}-{index}",
                    "confidence": item.confidence, "bbox": [x1 / width, y1 / height, x2 / width, y2 / height],
                })
            self._vision.publish("FIRE", "RGB", f"rgb-{buffer_seq}", captured_at, overlay, lifecycle=lifecycle)
        if self._settings.vision_legacy_track_relay and (
                self._legacy_relay_task is None or self._legacy_relay_task.done()):
            self._legacy_relay_task = self._legacy_relay.submit(
                self._relay_tracks, detections, width, height, captured_at, latency_ms, frame_id,
                lifecycle, episode, stats,
            )

        ingest_scheduled = False
        if ingest_sample is not None and episode is not None and drop_reason == "none":
            hit_ts = ingest_sample.ts
            ring_frames = self._ring.snapshot_around(
                hit_ts,
                self._settings.live_fire_evidence_pre_sec,
                self._settings.live_fire_evidence_post_sec,
            )
            if not ring_frames:
                ring_frames = [ingest_sample.jpeg]
            self._alert_outbound.submit(
                self._ingest,
                ingest_sample,
                episode,
                ring_frames,
                alert_hits or [ingest_sample.detection],
                width,
                height,
                captured_at,
                detected_at,
                latency_ms,
                stats,
            )
            ingest_scheduled = True
            be_status = "ingest_queued"
        elif drop_reason == "no_detection" and not detections:
            drop_reason = "no_detection"
        elif alert_hits and drop_reason.startswith("confirm"):
            pass
        elif detections and not alert_hits:
            drop_reason = "no_alert_label"

        if self._settings.live_debug:
            raw_summary = []
            if stats is not None:
                raw_summary = [f"{lab}:{score:.3f}" for lab, score in stats.top_raw]
            det_summary = [
                f"{d.label}:{d.confidence:.3f}@[{d.bbox[0]},{d.bbox[1]},{d.bbox[2]},{d.bbox[3]}]"
                for d in detections[:8]
            ]
            res = self._resources.sample()
            log.info(
                "fire_debug frame_id=%s fps=%.2f size=%dx%d mode=%s conf=%.3f model=%s "
                "fire_hits=%d other_hits=%d top_raw=%s dets=%s lifecycle=%s episode=%s "
                "drop=%s be=%s cpu_pct=%.1f rss_mb=%.1f infer_ms=%d",
                frame_id, measured_fps, width, height, self._input_mode, conf,
                getattr(self._engine, "model_name", ""),
                len(alert_hits), len(other_hits), raw_summary, det_summary,
                lifecycle, episode.episode_id if episode else "-",
                drop_reason or ("ingest" if ingest_scheduled else "none"),
                be_status, res.cpu_percent, res.rss_mb, latency_ms,
            )
            boxes = [(d.label, d.confidence, d.bbox) for d in detections]
            self._debug.save_fire(frame, frame_id, boxes, tag="hit" if alert_hits else "miss")

    def _relay_tracks(
        self,
        detections: list[FireDetection],
        width: int,
        height: int,
        captured_at: str,
        latency_ms: int,
        frame_id: str,
        lifecycle: str,
        episode: Optional[FireEpisode],
        stats: Optional[FireDetectStats],
    ) -> bool:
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
            "frameId": frame_id or uuid.uuid4().hex,
            "modelVersion": self._settings.fire_model_version,
            "latencyMs": latency_ms,
            "tracks": tracks,
            "lifecycle": lifecycle,
            "episodeId": episode.episode_id if episode else None,
            "srcWidth": width,
            "srcHeight": height,
            "tensorWidth": stats.tensor_width if stats else None,
            "tensorHeight": stats.tensor_height if stats else None,
            "inputMode": self._input_mode,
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
                return False
            # Soft sensor hint from BE (optional).
            try:
                body = resp.json()
                data = body.get("data") if isinstance(body, dict) else None
                if isinstance(data, dict) and "sensorHint" in data:
                    self._sensor_hint = bool(data.get("sensorHint"))
            except Exception:  # noqa: BLE001
                pass
            return True
        except requests.RequestException as exc:
            log.warning("Fire track relay failed: %s", type(exc).__name__)
            return False

    def _emit_lifecycle(self, episode: FireEpisode, lifecycle: str) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-fire/lifecycle"
        )
        payload = {
            "episodeId": episode.episode_id,
            "lifecycle": lifecycle,
            "label": episode.label,
            "confidence": episode.best_conf,
        }
        try:
            requests.post(
                url,
                json=payload,
                headers={
                    "X-Robot-Gateway-Key": self._settings.live_gateway_key,
                    "Content-Type": "application/json",
                },
                timeout=5,
            )
        except requests.RequestException:
            pass

    def _ingest(
        self,
        sample: HitSample,
        episode: FireEpisode,
        ring_frames: list[bytes],
        all_hits: list[FireDetection],
        width: int,
        height: int,
        captured_at: str,
        detected_at: str,
        latency_ms: int,
        stats: Optional[FireDetectStats],
    ) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-fire/events"
        )
        best = sample.detection
        x1, y1, x2, y2 = best.bbox
        event_key = f"live-fire:{self._settings.live_robot_id}:{episode.episode_id}:{int(sample.ts)}"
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
            "capturedAt": sample.captured_at or captured_at,
            "detectedAt": detected_at,
            "frameId": sample.frame_id,
            "episodeId": episode.episode_id,
            "lifecycle": "CONFIRMED",
            "srcWidth": str(width),
            "srcHeight": str(height),
            "tensorWidth": str(stats.tensor_width if stats else width),
            "tensorHeight": str(stats.tensor_height if stats else height),
            "inputMode": self._input_mode,
        }
        files = {key: (None, value) for key, value in data.items()}

        if self._dispatch is None:
            # Thumbnail = hit frame (optionally annotated).
            thumb = sample.jpeg
            try:
                img = cv2.imdecode(np.frombuffer(sample.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    if ok:
                        thumb = buf.tobytes()
            except Exception:  # noqa: BLE001
                pass
            files["thumbnail"] = ("thumbnail.jpg", thumb, "image/jpeg")

        frames = ring_frames if ring_frames else ([sample.jpeg] if sample.jpeg else [])
        jpeg_first = bool(self._settings.live_fire_jpeg_first)
        async_mp4 = bool(self._settings.live_fire_async_mp4) and jpeg_first

        if jpeg_first:
            # Critical path: hit JPEG as evidence — never wait for ffmpeg.
            files["evidence"] = ("evidence.jpg", sample.jpeg, "image/jpeg")
            evidence_kind = "IMAGE"
        else:
            max_edge = int(self._settings.live_fire_evidence_max_edge or 0)
            mp4 = encode_mp4_from_jpegs(
                frames,
                fps=self._settings.live_fire_evidence_fps,
                max_edge=max_edge,
            )
            if mp4:
                files["evidence"] = ("evidence.mp4", mp4, "video/mp4")
                evidence_kind = "VIDEO"
            else:
                log.warning("Fire MP4 encode failed; falling back to JPEG evidence")
                files["evidence"] = ("evidence.jpg", sample.jpeg, "image/jpeg")
                evidence_kind = "IMAGE"

        if self._dispatch is not None:
            for field in ("bboxJson", "detectionsJson", "latencyMs", "srcWidth", "srcHeight",
                          "tensorWidth", "tensorHeight", "inputMode"):
                files.pop(field, None)
            try:
                self._dispatch.enqueue(event_key, 1, url, files, expected="eventId")
            except Exception:
                log.exception("Could not persist fire event %s", event_key)
                return
            if async_mp4 and frames:
                self._encode_pool.submit(self._attach_mp4_async, event_key, None, frames, sample.frame_id, episode.episode_id)
            return

        event_id = None
        try:
            http_started = time.monotonic()
            resp = requests.post(
                url,
                headers={"X-Robot-Gateway-Key": self._settings.live_gateway_key},
                files=files,
                timeout=20 if jpeg_first else 40,
            )
            http_ms = (time.monotonic() - http_started) * 1000
            if resp.status_code >= 300:
                log.warning(
                    "Fire ingest HTTP %s frame_id=%s episode=%s: %s",
                    resp.status_code, sample.frame_id, episode.episode_id, resp.text[:200],
                )
            else:
                alert_id = None
                try:
                    body = resp.json()
                    data = body.get("data") if isinstance(body, dict) else None
                    if isinstance(data, dict):
                        if data.get("eventId") is not None:
                            event_id = data.get("eventId")
                        alert_id = data.get("alertId")
                except Exception:  # noqa: BLE001
                    pass
                log.info(
                    "latency_probe kind=fire_ingest label=%s conf=%.3f episode=%s "
                    "frame_id=%s yolo_ms=%d http_ms=%.0f alert_id=%s evidence=%s "
                    "jpeg_first=%s event_key=%s",
                    best.label, best.confidence, episode.episode_id, sample.frame_id,
                    latency_ms, http_ms, alert_id, evidence_kind, jpeg_first, event_key,
                )
        except requests.RequestException as exc:
            log.warning("Fire ingest failed: %s", type(exc).__name__)
            return

        if async_mp4 and frames:
            self._encode_pool.submit(
                self._attach_mp4_async,
                event_key,
                event_id,
                frames,
                sample.frame_id,
                episode.episode_id,
            )

    def _attach_mp4_async(
        self,
        event_key: str,
        event_id,
        frames: list[bytes],
        frame_id: str,
        episode_id: str,
    ) -> None:
        """Encode MP4 after the alert; attach without blocking the critical path."""
        max_edge = int(self._settings.live_fire_evidence_max_edge or 0)
        mp4 = encode_mp4_from_jpegs(
            frames,
            fps=self._settings.live_fire_evidence_fps,
            max_edge=max_edge,
        )
        if not mp4:
            log.warning(
                "Fire async MP4 encode failed episode=%s frame_id=%s", episode_id, frame_id,
            )
            return
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-fire/events/video"
        )
        files = {
            "eventKey": (None, event_key),
            "evidence": ("evidence.mp4", mp4, "video/mp4"),
        }
        if self._dispatch is not None:
            self._dispatch.enqueue(event_key + ":video", 4, url, files, expected="eventId", dependency=event_key)
            return
        if event_id is not None:
            files["eventId"] = (None, str(event_id))
        try:
            resp = requests.post(
                url,
                headers={"X-Robot-Gateway-Key": self._settings.live_gateway_key},
                files=files,
                timeout=60,
            )
            if resp.status_code >= 300:
                log.warning(
                    "Fire async MP4 attach HTTP %s episode=%s: %s",
                    resp.status_code, episode_id, resp.text[:200],
                )
            else:
                log.info(
                    "FIRE_VIDEO_ATTACHED episode=%s frame_id=%s bytes=%d",
                    episode_id, frame_id, len(mp4),
                )
        except requests.RequestException as exc:
            log.warning("Fire async MP4 attach failed: %s", type(exc).__name__)
