"""Continuous MJPEG live recognition — runs inside AI-service-HSMIBot (not a separate repo).

Two threads share one tracker:

* tracking (`_loop`): latest frame → SCRFD → tracker → overlay relay + event decisions.
  It never waits for ArcFace, so boxes keep following people.
* recognition (`RecognitionWorker`): ArcFace R100 for tracks that need a name, matched
  against the backend gallery, result cached on the track.

Opt-in via LIVE_STREAM_ENABLED=true. FACE-04 Mission evidence stays on Backend.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import List, Optional

import cv2
import numpy as np
import requests

from .camera_stream import LatestFrameBuffer, MjpegClient, received_at
from .config import Settings
from .debug_capture import DebugCapture
from .engine import FaceEngine
from .fire_evidence_ring import EvidenceFrameRing
from .identity import GalleryEntry, MatchResult  # noqa: F401  (re-exported)
from .recognition_worker import RecognitionJob, RecognitionWorker
from .resource_stats import ResourceMonitor
from .tracking import FaceTracker, TrackView

log = logging.getLogger("hsmibot.live_stream")
_TOKEN_PROJECTION = np.random.default_rng(490).standard_normal((64, 512), dtype=np.float32)
# UNVERIFIED reasons that come from a real ArcFace/quality outcome. The others
# (PENDING, EXPIRED, CONFLICT, TRACK_AMBIGUOUS...) are tracker states, never reported.
_REPORTABLE_UNVERIFIED = frozenset({"AMBIGUOUS", "NO_USABLE_FACE"})


def _parse_instant(value) -> Optional[datetime]:
    if value is None or value == "":
        return None
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("gallery expiry must include timezone")
    return parsed.astimezone(timezone.utc)


def match_gallery(
    embedding: np.ndarray,
    gallery: List[GalleryEntry],
    known_min: float,
    known_margin: float,
    unknown_max: float,
    *,
    gallery_available: bool = True,
) -> MatchResult:
    if embedding is None or embedding.size != 512:
        return MatchResult("UNVERIFIED", "NO_USABLE_FACE", None, None, None)
    # Failed refresh / fingerprint mismatch → never mass-UNKNOWN.
    if not gallery_available:
        return MatchResult("UNVERIFIED", "GALLERY_UNAVAILABLE", None, None, None)
    now = datetime.now(timezone.utc)
    gallery = [entry for entry in gallery if entry.valid_until is None or entry.valid_until > now]
    # Valid empty house (synced version, zero identities) — still not UNKNOWN.
    if not gallery:
        return MatchResult("UNVERIFIED", "GALLERY_EMPTY", None, None, None)
    best_by: dict[str, tuple[float, GalleryEntry]] = {}
    for entry in gallery:
        sim = float(np.dot(embedding, entry.vector))
        key = f"{entry.subject_kind}:{entry.subject_id}"
        prev = best_by.get(key)
        if prev is None or sim > prev[0]:
            best_by[key] = (sim, entry)
    ranked = sorted(best_by.values(), key=lambda x: x[0], reverse=True)
    best, winner = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else 0.0
    margin = best - second
    if best >= known_min and margin >= known_margin:
        status = "VISITOR" if winner.subject_kind == "VISITOR" else "KNOWN"
        return MatchResult(status, "MATCH", winner, round(best, 4), round(margin, 4))
    if best <= unknown_max:
        return MatchResult("UNKNOWN", "NO_MATCH", None, round(best, 4), round(margin, 4))
    return MatchResult("UNVERIFIED", "AMBIGUOUS", None, round(best, 4), round(margin, 4))


class LiveStreamWorker:
    """Background thread owned by the Face AI process."""

    def __init__(self, settings: Settings, engine: FaceEngine, *, vision=None, dispatch=None, frame_buffer: Optional[LatestFrameBuffer] = None) -> None:
        self._vision = vision
        self._dispatch = dispatch
        self._settings = settings
        self._engine = engine
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mjpeg: Optional[MjpegClient] = None
        self._buffer = frame_buffer
        # (entries, version) is replaced as one object so ArcFace never reads a torn pair.
        self._gallery_state: tuple[List[GalleryEntry], str] = ([], "")
        self._tracked_gallery_version = ""
        self._gallery_at = 0.0
        self._tracker = FaceTracker(
            settings.live_track_iou_threshold,
            settings.live_track_ttl_sec,
            min_quality=settings.min_quality_score,
            min_recognition_size=settings.min_recognition_size,
            reverify_sec=settings.live_recognition_reverify_sec,
            retry_sec=settings.live_recognition_retry_sec,
            cache_ttl_sec=settings.live_recognition_cache_ttl_sec,
            identity_gap_sec=settings.live_identity_gap_sec,
            swap_iou=settings.live_track_swap_iou,
            match_gate=settings.live_track_match_gate,
            max_size_change=settings.live_track_max_size_change,
        )
        self._recognizer = RecognitionWorker(
            self._recognize,
            self._tracker.is_current,
            self._release,
            capacity=settings.live_recognition_queue_size,
            max_age_sec=settings.live_recognition_job_max_age_sec,
        )
        self._outbound = ThreadPoolExecutor(max_workers=2, thread_name_prefix="face-outbound")
        self._relay_task = None
        self._frame_counter = 0
        self._fps_window_start = time.monotonic()
        self._fps_count = 0
        self._measured_fps = 0.0
        self._debug = DebugCapture(
            settings.debug_dump_dir,
            enabled=settings.live_debug and settings.live_debug_dump,
            allow_faces=settings.live_debug_dump_faces,
            min_interval_sec=settings.debug_dump_interval_sec,
        )
        self._resources = ResourceMonitor()
        # P2: short pre-roll so single-frame UNKNOWN still has a JPEG if ArcFace encode races.
        self._evidence_ring = EvidenceFrameRing(fps=max(1.0, settings.live_sample_fps), seconds=3.0)

    @property
    def _gallery(self) -> List[GalleryEntry]:
        return self._gallery_state[0]

    @property
    def _gallery_version(self) -> str:
        return self._gallery_state[1]

    @property
    def frame_buffer(self) -> Optional[LatestFrameBuffer]:
        """Shared MJPEG latest-frame buffer for sibling workers (e.g. live fire)."""
        return self._buffer

    def start(self) -> None:
        if not self._settings.live_stream_enabled:
            log.info("Live stream recognition off (LIVE_STREAM_ENABLED=false)")
            return
        if not self._settings.live_stream_url or not self._settings.live_backend_url:
            log.error("Live stream enabled but LIVE_STREAM_URL / LIVE_BACKEND_URL missing")
            return
        if self._settings.live_robot_id <= 0 or not self._settings.live_gateway_key:
            log.error("Live stream enabled but LIVE_ROBOT_ID / LIVE_GATEWAY_KEY missing")
            return
        if self._buffer is None:
            self._mjpeg = MjpegClient(
                self._settings.live_stream_url, self._settings.live_stream_key, self._settings.live_reconnect_sec,
            )
            self._mjpeg.start()
            self._buffer = self._mjpeg.buffer
        self._recognizer.start()
        self._thread = threading.Thread(target=self._loop, name="live-tracking", daemon=True)
        self._thread.start()
        log.info(
            "Live recognition started robot=%s fps=%.2f stream=%s debug=%s",
            self._settings.live_robot_id,
            self._settings.live_sample_fps,
            self._settings.live_stream_url,
            self._settings.live_debug,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._recognizer.stop()
        self._outbound.shutdown(wait=False, cancel_futures=True)
        # MJPEG stop is owned by the lifespan after fire (and face) workers join,
        # so siblings can drain the shared buffer first. Call stop_stream() there.

    def stop_stream(self) -> None:
        if self._mjpeg is not None:
            self._mjpeg.stop()
            self._mjpeg = None

    def _refresh_gallery(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._gallery_at < self._settings.live_gallery_refresh_sec:
            return
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-recognition/gallery"
        )
        try:
            resp = requests.get(
                url,
                headers={"X-Robot-Gateway-Key": self._settings.live_gateway_key, "Accept": "application/json"},
                timeout=15,
            )
            if resp.status_code != 200:
                log.warning("Gallery HTTP %s", resp.status_code)
                self._gallery_state = ([], "")
                self._gallery_at = now
                return
            body = resp.json()
            data = body.get("data") or body
            if int(data.get("robotId") or 0) != self._settings.live_robot_id:
                raise ValueError("gallery robot scope mismatch")
            version = data.get("version") or ""
            if data.get("modelFingerprint") != self._engine.model_fingerprint:
                raise ValueError("gallery model fingerprint mismatch")
            parsed: List[GalleryEntry] = []
            for item in data.get("entries") or []:
                raw = base64.b64decode(item["embeddingBase64"])
                vec = np.frombuffer(raw, dtype="<f4").astype(np.float32)
                if vec.size != 512 or not np.isfinite(vec).all():
                    raise ValueError("invalid gallery embedding")
                norm = float(np.linalg.norm(vec))
                if norm <= 1e-12:
                    raise ValueError("zero gallery embedding")
                vec /= norm
                parsed.append(GalleryEntry(
                    subject_kind=item["subjectKind"],
                    subject_id=int(item["subjectId"]),
                    display_name=item.get("displayName") or "",
                    vector=vec,
                    valid_until=_parse_instant(item.get("validUntil")),
                ))
            self._gallery_state = (parsed, version)
            self._gallery_at = now
            log.info("Gallery synced version=%s entries=%d", (version or "-")[:8], len(parsed))
        except Exception as exc:  # noqa: BLE001
            log.warning("Gallery refresh failed: %s", type(exc).__name__)
            # A revoked identity must never survive indefinitely in a stale cache.
            self._gallery_state = ([], "")
            self._gallery_at = now

    def _ingest(
        self, result: MatchResult, evidence: Optional[bytes], bbox, fingerprint: str,
        track_id: Optional[str] = None, subject_token: Optional[str] = None,
        captured_at: Optional[str] = None,
    ) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-recognition/events"
        )
        subject = result.entry.subject_id if result.entry else "none"
        kind = result.entry.subject_kind if result.entry else "none"
        event_key = f"live:{result.status}:{kind}:{subject}:{int(time.time()) // 60}:{uuid.uuid4().hex[:8]}"
        data = {
            "eventKey": event_key,
            "status": result.status,
            "reason": result.reason,
            "modelFingerprint": fingerprint,
            "capturedAt": captured_at or received_at(time.monotonic()),
        }
        if track_id:
            data["trackId"] = track_id
        if subject_token:
            data["subjectToken"] = subject_token
        if result.entry is not None:
            data["subjectKind"] = result.entry.subject_kind
            data["subjectId"] = str(result.entry.subject_id)
            data["displayName"] = result.entry.display_name
        if result.similarity is not None:
            data["similarity"] = str(result.similarity)
        if result.margin is not None:
            data["margin"] = str(result.margin)
        if bbox is not None:
            data["bboxJson"] = str(list(bbox)).replace("'", '"')
        if self._dispatch is not None:
            fields = ("eventKey", "status", "trackId", "subjectToken", "modelFingerprint", "capturedAt")
            parts = {field: (None, data[field]) for field in fields if field in data}
            if evidence:
                parts["evidence"] = ("evidence.jpg", evidence, "image/jpeg")
            self._dispatch.enqueue(event_key, 2, url, parts, expected="eventId")
            return
        # Always multipart: BE /events only consumes MULTIPART_FORM_DATA. Sending
        # application/x-www-form-urlencoded (files=None) falls through Security → 401.
        files = {key: (None, value) for key, value in data.items()}
        if evidence:
            files["evidence"] = ("evidence.jpg", evidence, "image/jpeg")
        started = time.monotonic()
        resp = requests.post(
            url,
            headers={"X-Robot-Gateway-Key": self._settings.live_gateway_key},
            files=files,
            timeout=20,
        )
        http_ms = (time.monotonic() - started) * 1000
        if resp.status_code >= 300:
            log.warning("Ingest HTTP %s: %s", resp.status_code, resp.text[:200])
        else:
            alert_id = None
            try:
                body = resp.json()
                payload = body.get("data") if isinstance(body, dict) else None
                if isinstance(payload, dict):
                    alert_id = payload.get("alertId")
            except Exception:  # noqa: BLE001
                pass
            log.info(
                "latency_probe kind=face_ingest status=%s track=%s http_ms=%.0f "
                "alert_id=%s evidence=%s event_key=%s",
                result.status, track_id or "-", http_ms, alert_id,
                "yes" if evidence else "no", event_key,
            )

    def _relay_tracks(self, tracked: list[TrackView], width: int, height: int, captured_at: str,
                      gallery_version: str = "") -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-recognition/tracks"
        )
        items = []
        for item in tracked:
            result = item.result
            x1, y1, x2, y2 = item.bbox
            track = {
                "trackId": item.track_id,
                "status": result.status,
                "reason": result.reason,
                "displayName": result.entry.display_name if result.entry else "",
                "similarity": result.similarity,
                "margin": result.margin,
                "bbox": [
                    max(0.0, min(1.0, x1 / width)), max(0.0, min(1.0, y1 / height)),
                    max(0.0, min(1.0, x2 / width)), max(0.0, min(1.0, y2 / height)),
                ],
                "quality": max(0.0, min(1.0, float(item.quality))),
            }
            if result.entry is not None:
                track["subjectKind"] = result.entry.subject_kind
                track["subjectId"] = result.entry.subject_id
            items.append(track)
        payload = {
            "capturedAt": captured_at,
            "frameId": uuid.uuid4().hex,
            "galleryVersion": gallery_version or "empty",
            "modelFingerprint": self._engine.model_fingerprint,
            "tracks": items,
        }
        resp = requests.post(url, json=payload, headers={
            "X-Robot-Gateway-Key": self._settings.live_gateway_key,
            "Content-Type": "application/json",
        }, timeout=5)
        if resp.status_code >= 300:
            log.warning("Track relay HTTP %s", resp.status_code)

    def _heartbeat(self, track_id: str, observed_at: str) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-recognition/presence"
        )
        requests.post(url, json={"tracks": [{"trackId": track_id, "observedAt": observed_at}]}, headers={
            "X-Robot-Gateway-Key": self._settings.live_gateway_key,
            "Content-Type": "application/json",
        }, timeout=5).raise_for_status()

    def _loop(self) -> None:
        assert self._buffer is not None
        seq = 0
        self._refresh_gallery(force=True)
        while not self._stop.is_set():
            started = time.monotonic()
            interval = self._frame_interval()
            self._refresh_gallery()
            jpeg, current_seq, offered_at = self._buffer.take_latest()
            if jpeg is None or current_seq == seq:
                time.sleep(0.05)
                continue
            try:
                seq = current_seq
                self._track_frame(jpeg, seq, received_at(offered_at))
            except Exception as exc:  # noqa: BLE001
                log.warning("Tracking failed: %s", type(exc).__name__)
            _sleep_remaining(started, interval)

    def _frame_interval(self) -> float:
        """Seconds between processed frames: slow while nobody is in view, full rate otherwise."""
        active = max(0.2, min(self._settings.live_sample_fps, 10.0))
        idle = self._settings.live_idle_fps
        if idle <= 0 or idle >= active:
            return 1.0 / active
        if self._tracker.has_recent_face(self._settings.live_active_hold_sec):
            return 1.0 / active
        return 1.0 / max(0.1, idle)

    def _note_fps(self) -> float:
        self._fps_count += 1
        elapsed = time.monotonic() - self._fps_window_start
        if elapsed >= 5.0:
            self._measured_fps = self._fps_count / elapsed
            self._fps_count = 0
            self._fps_window_start = time.monotonic()
        return self._measured_fps

    def _track_frame(self, jpeg: bytes, sequence: int = 0, captured_at: Optional[str] = None) -> None:
        """Detect + track one frame. Never runs ArcFace, so it never waits for it."""
        _, gallery_version = self._gallery_state
        if gallery_version != self._tracked_gallery_version:
            # Revoke, new member or model change: names cached for the old gallery are stale.
            self._tracker.invalidate_identities()
            self._tracked_gallery_version = gallery_version
        self._frame_counter += 1
        frame_id = f"{self._frame_counter:08d}"
        measured_fps = self._note_fps()
        drops = []
        if self._settings.live_debug:
            frame, faces, drops = self._engine.detect(jpeg, return_drops=True)
        else:
            frame, faces = self._engine.detect(jpeg)
        captured_at = captured_at or received_at(time.monotonic())
        self._evidence_ring.offer(jpeg, frame_id=frame_id)
        views = self._tracker.update(faces, jpeg)
        height, width = frame.shape[:2]
        if self._vision is not None:
            detections = []
            for view in views:
                x1, y1, x2, y2 = view.bbox
                detections.append({
                    "type": "FACE", "trackId": view.track_id, "status": view.result.status,
                    "displayName": view.result.entry.display_name if view.result.entry else "",
                    "bbox": [x1 / width, y1 / height, x2 / width, y2 / height],
                })
            self._vision.publish("FACE", "RGB", f"rgb-{sequence}", captured_at, detections)
        if self._settings.vision_legacy_track_relay and (self._relay_task is None or self._relay_task.done()):
            self._relay_task = self._outbound.submit(self._safe_relay, views, width, height, captured_at, gallery_version)
        self._schedule_recognition(views, frame, captured_at)
        self._emit_events(views, captured_at)

        if self._settings.live_debug:
            min_q = self._settings.min_quality_score
            kept_parts = []
            for face in faces:
                x1, y1, x2, y2 = face.bbox
                size = min(x2 - x1, y2 - y1)
                _, sharpness, size_score, _ = FaceEngine.quality_components(frame, x1, y1, x2, y2)
                q_drop = face.quality < min_q
                kept_parts.append(
                    f"size={size} det={face.detection_score:.3f} q={face.quality:.3f}"
                    f"(sharp={sharpness:.3f},size_s={size_score:.3f})"
                    f"{' LOW_QUALITY' if q_drop else ''}"
                )
            drop_parts = [
                f"{d.reason} det={d.detection_score:.3f} q={d.quality:.3f}"
                for d in drops
            ]
            track_parts = []
            for view in views:
                reject = None
                if view.quality < min_q:
                    reject = "LOW_QUALITY"
                elif view.result.reason == "BELOW_RECOGNITION_SIZE":
                    reject = "BELOW_RECOGNITION_SIZE"
                elif view.result.reason == "TRACK_AMBIGUOUS":
                    reject = "TRACK_AMBIGUOUS"
                arcface = (
                    "queued"
                    if view.recognition_priority is not None
                    else (
                        f"skip_{reject}" if reject else
                        f"idle:{view.result.status}/{view.result.reason}"
                    )
                )
                sim = view.result.similarity
                margin = view.result.margin
                track_parts.append(
                    f"{view.track_id} status={view.result.status} reason={view.result.reason} "
                    f"q={view.quality:.3f} sim={sim} margin={margin} hits={view.hits} "
                    f"arcface={arcface}"
                )
            res = self._resources.sample()
            log.info(
                "face_debug frame_id=%s fps=%.2f size=%dx%d det_size=%d min_face=%d min_recog=%d "
                "min_q=%.2f raw_kept=%d dropped=%d gallery=%d tracks=%d kept=[%s] drops=[%s] "
                "tracks=[%s] cpu_pct=%.1f rss_mb=%.1f threads=%d report_unverified=%s "
                "arcface_queue=%d",
                frame_id,
                measured_fps,
                width,
                height,
                self._settings.det_size,
                self._settings.min_face_size,
                self._settings.min_recognition_size,
                min_q,
                len(faces),
                len(drops),
                len(self._gallery),
                len(views),
                "; ".join(kept_parts) or "-",
                "; ".join(drop_parts) or "-",
                "; ".join(track_parts) or "-",
                res.cpu_percent,
                res.rss_mb,
                res.num_threads,
                self._settings.live_report_unverified,
                self._recognizer.waiting(),
            )
            boxes = [("face", f.detection_score, f.bbox) for f in faces]
            boxes += [("drop", d.detection_score, d.bbox) for d in drops]
            self._debug.save_face(frame, frame_id, boxes, tag="det" if faces or drops else "empty")

    def _schedule_recognition(self, views: list[TrackView], frame, captured_at: Optional[str] = None) -> None:
        for view in views:
            if view.recognition_priority is None:
                if self._settings.live_debug and view.quality < self._settings.min_quality_score:
                    log.info(
                        "face_debug skip_arcface track=%s reason=LOW_QUALITY q=%.3f min=%.3f",
                        view.track_id, view.quality, self._settings.min_quality_score,
                    )
                continue
            if not self._tracker.begin_recognition(view.track_id, view.generation):
                continue
            job = RecognitionJob(
                view.track_id, view.generation, view.recognition_priority, frame, view.face, time.monotonic(),
                captured_at=captured_at,
            )
            if not self._recognizer.submit(job):
                self._tracker.release_recognition(view.track_id, view.generation)
                if self._settings.live_debug:
                    log.info("face_debug arcface_queue_full track=%s", view.track_id)

    def _recognize(self, job: RecognitionJob) -> None:
        """Runs on the ArcFace thread: embed, match the gallery, cache on the track."""
        started = time.monotonic()
        gallery, gallery_version = self._gallery_state
        x1, y1, x2, y2 = job.face.bbox
        face_size = min(x2 - x1, y2 - y1)
        if self._settings.live_debug:
            log.info(
                "face_debug arcface_start track=%s size=%d det=%.3f q=%.3f gallery=%d",
                job.track_id, face_size, job.face.detection_score, job.face.quality, len(gallery),
            )
        embedding = self._engine.embed(job.frame, job.face)
        # version=="" means last refresh failed; non-empty version with 0 entries is a valid empty house.
        gallery_available = bool(gallery_version)
        result = match_gallery(
            embedding, gallery,
            self._settings.live_known_min_similarity,
            self._settings.live_known_min_margin,
            self._settings.live_unknown_max_similarity,
            gallery_available=gallery_available,
        )
        if gallery_version != self._gallery_state[1]:
            self._release(job)  # gallery changed while ArcFace ran; this answer is stale
            if self._settings.live_debug:
                log.info("face_debug arcface_stale track=%s reason=gallery_changed", job.track_id)
            return
        evidence_jpeg = None
        if result.status == "UNKNOWN" or (
            result.status == "UNVERIFIED" and self._settings.live_report_unverified
        ):
            evidence_jpeg = _frame_to_jpeg(job.frame)
        applied = self._tracker.apply_recognition(
            job.track_id, job.generation, result, _subject_token(embedding),
            evidence=evidence_jpeg,
        )
        if applied:
            # Alert-first: do not wait for the next MJPEG sample / track presence.
            self._emit_events_for_track(job.track_id, job.captured_at)
        elapsed_ms = (time.monotonic() - started) * 1000
        log.info(
            "Recognized track=%s status=%s reason=%s sim=%s applied=%s in %.0fms",
            job.track_id, result.status, result.reason, result.similarity, applied,
            elapsed_ms,
        )
        if self._settings.live_debug:
            log.info(
                "face_debug arcface_done track=%s status=%s reason=%s sim=%s margin=%s "
                "known_min=%.3f margin_min=%.3f unknown_max=%.3f applied=%s ms=%.0f",
                job.track_id,
                result.status,
                result.reason,
                result.similarity,
                result.margin,
                self._settings.live_known_min_similarity,
                self._settings.live_known_min_margin,
                self._settings.live_unknown_max_similarity,
                applied,
                elapsed_ms,
            )

    def _release(self, job: RecognitionJob) -> None:
        self._tracker.release_recognition(job.track_id, job.generation)

    def _emit_events_for_track(self, track_id: str, captured_at: str | None = None) -> None:
        view = self._tracker.peek(track_id)
        if view is not None:
            self._emit_events(
                [view],
                captured_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            )

    def _emit_events(self, views: list[TrackView], captured_at: str) -> None:
        settings = self._settings
        now = self._tracker.now()
        fingerprint = self._engine.model_fingerprint
        for view in views:
            result = view.result
            # Alert on recognition votes only — do not wait for track hits/stable/TTL.
            unknown_ready = (
                result.status == "UNKNOWN"
                and view.confirmations >= settings.live_unknown_confirm_votes
            )
            unverified_ready = (
                result.status == "UNVERIFIED"
                and result.reason in _REPORTABLE_UNVERIFIED
                and settings.live_report_unverified
                and self._dispatch is None
                and view.stable_sec >= settings.live_unverified_stable_sec
            )
            if (unknown_ready or unverified_ready) and (
                now - view.last_event_at >= settings.live_evidence_interval_sec
            ):
                evidence = view.best_evidence
                if not evidence:
                    snapped = self._evidence_ring.snapshot_around(now, 2.0, 0.5)
                    evidence = snapped[-1] if snapped else None
                args = (result, evidence, list(view.face.bbox), fingerprint, view.track_id, view.subject_token)
                if self._dispatch is not None:
                    try:
                        self._ingest(*args, captured_at=captured_at)
                    except Exception:
                        log.exception("Could not persist recognition event")
                        continue
                    self._tracker.mark_event(view.track_id)
                else:
                    self._tracker.mark_event(view.track_id)
                    self._outbound.submit(self._safe_ingest, *args)
            if unknown_ready and now - view.last_presence_at >= settings.live_presence_interval_sec:
                self._tracker.mark_presence(view.track_id)
                self._outbound.submit(self._safe_heartbeat, view.track_id, captured_at)

    def _safe_ingest(
        self, result: MatchResult, evidence, bbox, fingerprint: str,
        track_id: Optional[str] = None, subject_token: Optional[str] = None,
    ) -> None:
        try:
            self._ingest(result, evidence, bbox, fingerprint, track_id, subject_token)
        except Exception as exc:  # noqa: BLE001
            log.warning("Ingest failed: %s", type(exc).__name__)

    def _safe_relay(self, tracked, width: int, height: int, captured_at: str, gallery_version: str = "") -> None:
        try:
            self._relay_tracks(tracked, width, height, captured_at, gallery_version)
        except Exception as exc:  # noqa: BLE001
            log.warning("Track relay failed: %s", type(exc).__name__)

    def _safe_heartbeat(self, track_id: str, observed_at: str) -> None:
        try:
            self._heartbeat(track_id, observed_at)
        except Exception as exc:  # noqa: BLE001
            log.warning("Episode heartbeat failed: %s", type(exc).__name__)


def _frame_to_jpeg(frame, quality: int = 90) -> Optional[bytes]:
    """Encode the BGR frame used for recognition so intrusion evidence matches inference."""
    if frame is None:
        return None
    try:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None
    except Exception:  # noqa: BLE001
        return None


def _should_emit(status: str, subject: str, last_key: str, last_at: float) -> bool:
    key = f"{status}:{subject}"
    return not (key == last_key and (time.monotonic() - last_at) < 5.0)


def _subject_token(embedding) -> Optional[str]:
    if embedding is None:
        return None
    vector = np.asarray(embedding, dtype=np.float32)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        return None
    # Stable one-way SimHash: useful for cooldown only, never identity matching.
    bits = np.packbits((_TOKEN_PROJECTION @ vector) >= 0)
    return hashlib.sha256(bits.tobytes()).hexdigest()


def _sleep_remaining(started: float, interval: float) -> None:
    left = interval - (time.monotonic() - started)
    if left > 0:
        time.sleep(left)
